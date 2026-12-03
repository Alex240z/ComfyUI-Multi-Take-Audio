"""Multi-take isolated audio generation patch for MiniMax H3.

Packs N stereo audio takes into the audio latent channel axis [1, 32, 2*N, T]
and reorders the packed transformer sequence so shared context is a contiguous
prefix with zero copies:

Without per-take unique conditioning:
    [cond / ref | video | audio_0 | audio_1 ... audio_{N-1}]
With per-take unique conditioning (`MultiTakeAudioBranchLayout`):
    [cond / base_ref | video | text_0 | audio_0 | branch_1 | ... | branch_{N-1}]
where each `branch_k` packs `(text_k, ref_audio_k..., audio_k)` (or just `audio_k`
when falling back to `text_0`).

Attention isolation without an S x S mask:
- `take_0_coupled`: `main` (`[shared, text_0, audio_0]` or `[shared, audio_0]`)
  runs through ComfyUI's normal `optimized_attention` (preserving 100% vanilla
  H3 video <-> take 0 coupling); extra takes/branches attend to their allowed
  prefix (`shared` or `shared + text_0`) + themselves via online-softmax (LSE)
  merged SDPA.
- `all_unidirectional`: `main` stops before `audio_0` (video cannot see any
  audio take), and all `0..N-1` audio branches run through the isolated LSE path.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
import comfy.nested_tensor
import comfy.quant_ops
import comfy.utils
from comfy.ldm.minimax import model as minimax_model
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

COUPLING_MODES = ("take_0_coupled", "all_unidirectional")
ASSIGNMENT_MODES = ("fallback_to_base", "cycle")

# Cached working LSE-returning SDPA op name per (device_type, dtype), or None for fallback loop.
_LSE_OP_CACHE: dict[tuple[str, torch.dtype], str | None] = {}


class MultiTakeAudioPackedLayout:
    """Packed sequence layout for N isolated target audio takes sharing one prompt."""

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, num_takes, keyframes=None, refs=None):
        frame, w_grid = minimax_model._frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]

        segments = [("text", text_len)]
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]

        img_pos, img_update = [], []
        audio_pos, audio_update = [torch.zeros(0, dtype=torch.long)], [torch.zeros(0, dtype=torch.bool)]
        row = text_len

        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))
        cursor = float(text_len)
        for blk in refs or ():
            cursor += minimax_model._ref_t_span(blk)

        if keyframes:
            for kf in keyframes:
                cond_t = cursor + minimax_model.FRAME_RESCALE * kf["resolved_frame_index"]
                video_latent = kf.get("latent")
                if video_latent is not None:
                    vt = video_latent.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n))
                    pos.append(minimax_model._video_grid(vt, frame, cond_t))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                audio_latent = kf.get("audio_latent")
                if audio_latent is not None:
                    rt = audio_latent.shape[-1]
                    segments.append(("cond_audio", rt * 2))
                    pos.append(minimax_model._audio_grid(cond_t, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = minimax_model._frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    g = torch.empty(n, 3, dtype=torch.float64)
                    g[:, 0] = cursor
                    g[:, 1:] = r_frame
                    segments.append(("ref_img", n))
                    pos.append(g)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(minimax_model._audio_grid(cursor, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = minimax_model._frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(minimax_model._audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n))
                    pos.append(minimax_model._video_grid(vt, r_frame, cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(minimax_model._video_t_spans(vt)))

        # Pack target video BEFORE target audio takes so shared = [text | cond/ref | video]
        # and extra takes form contiguous slices.
        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(minimax_model._video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.audio_start = row
        self.take_len = audio_t * 2
        self.num_takes = num_takes

        if audio_t:
            n_audio = self.take_len * num_takes
            segments.append(("audio", n_audio))
            base_audio_pos = minimax_model._audio_grid(cursor, audio_t, *target_audio_w)
            pos.append(base_audio_pos.repeat(num_takes, 1))
            audio_pos.append(torch.arange(row, row + n_audio))
            audio_update.append(torch.ones(n_audio, dtype=torch.bool))
            row += n_audio

        self.seq_len = row
        self.position_ids = torch.cat(pos)
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t, num_takes)

        seg_abs = []
        off = 0
        for kind, n in segments:
            seg_abs.append((off, off + n, kind))
            off += n
        self.segments = seg_abs

    def build_main_layout(self, coupling_mode: str):
        """Return a lightweight layout view matching the main attention slice."""
        if coupling_mode == "take_0_coupled":
            segs = []
            for a, b, kind in self.segments:
                if kind == "audio":
                    segs.append((a, a + self.take_len, "audio"))
                else:
                    segs.append((a, b, kind))
            seq_len = self.audio_start + self.take_len
        elif coupling_mode == "all_unidirectional":
            segs = [(a, b, kind) for a, b, kind in self.segments if kind != "audio"]
            seq_len = self.audio_start
        else:
            raise ValueError(f"Unsupported coupling_mode {coupling_mode!r}")
        return types.SimpleNamespace(seq_len=seq_len, segments=segs)


class MultiTakeAudioBranchLayout:
    """Packed sequence layout when takes have per-take unique conditioning.

    Sequence order:
        [cond / base_ref | video | text_0 | audio_0 | branch_1 | ... | branch_{N-1}]
    where each `branch_k` is `(text_k?, ref_audio_k*?, audio_k)`.
    """

    def __init__(
        self,
        text_len: int,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
        num_takes: int,
        take_assignments: list[dict | None],
        coupling_mode: str,
        keyframes=None,
        refs=None,
    ):
        frame, w_grid = minimax_model._frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]
        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))

        segments = []  # (kind, n_rows, meta)
        pos = []
        img_pos, img_update = [], []
        audio_pos, audio_update = [torch.zeros(0, dtype=torch.long)], [torch.zeros(0, dtype=torch.bool)]
        row = 0

        cursor = float(text_len)
        for blk in refs or ():
            cursor += minimax_model._ref_t_span(blk)

        if keyframes:
            for kf in keyframes:
                cond_t = cursor + minimax_model.FRAME_RESCALE * kf["resolved_frame_index"]
                video_latent = kf.get("latent")
                if video_latent is not None:
                    vt = video_latent.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n, None))
                    pos.append(minimax_model._video_grid(vt, frame, cond_t))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                audio_latent = kf.get("audio_latent")
                if audio_latent is not None:
                    rt = audio_latent.shape[-1]
                    segments.append(("cond_audio", rt * 2, None))
                    pos.append(minimax_model._audio_grid(cond_t, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        if refs:
            ref_cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = minimax_model._frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    g = torch.empty(n, 3, dtype=torch.float64)
                    g[:, 0] = ref_cursor
                    g[:, 1:] = r_frame
                    segments.append(("ref_img", n, None))
                    pos.append(g)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    ref_cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2, None))
                        pos.append(minimax_model._audio_grid(ref_cursor, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    ref_cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = minimax_model._frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2, None))
                        pos.append(minimax_model._audio_grid(ref_cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n, None))
                    pos.append(minimax_model._video_grid(vt, r_frame, ref_cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    ref_cursor += max(float(rt), sum(minimax_model._video_t_spans(vt)))

        # Target video ends the visual/base-cond shared prefix (`shared_end`).
        n_video = latent_t * frame_rows
        segments.append(("video", n_video, None))
        pos.append(minimax_model._video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video
        self.shared_end = row

        # Base text prompt (`text_0`).
        g_t0 = torch.zeros(text_len, 3, dtype=torch.float64)
        g_t0[:, 0] = torch.arange(text_len, dtype=torch.float64)
        segments.append(("text", text_len, None))
        pos.append(g_t0)
        row += text_len
        self.text_0_end = row

        self.take_len = audio_t * 2
        self.num_takes = num_takes
        base_audio_pos = minimax_model._audio_grid(cursor, audio_t, *target_audio_w)

        self.target_audio_spans: list[tuple[int, int]] = []
        self.branches: list[tuple[int, int, int]] = []  # (start, stop, kv_end)

        # Take 0 right after text_0
        a0_start = row
        segments.append(("audio", self.take_len, 0))
        pos.append(base_audio_pos)
        audio_pos.append(torch.arange(row, row + self.take_len))
        audio_update.append(torch.ones(self.take_len, dtype=torch.bool))
        row += self.take_len
        self.target_audio_spans.append((a0_start, row))

        if coupling_mode == "take_0_coupled":
            self.main_end = row
        elif coupling_mode == "all_unidirectional":
            self.main_end = self.text_0_end
            self.branches.append((a0_start, row, self.text_0_end))
        else:
            raise ValueError(f"Unsupported coupling_mode {coupling_mode!r}")

        # Extra takes 1..N-1
        for k in range(1, num_takes):
            entry = take_assignments[k]
            b_start = row
            if entry is not None:
                l_k = entry["text"].shape[1]
                r_k = sum(z.shape[-1] for z in entry.get("ref_audio_latents", ()))
                text_origin = cursor - float(r_k) - float(l_k)
                g_tk = torch.zeros(l_k, 3, dtype=torch.float64)
                g_tk[:, 0] = text_origin + torch.arange(l_k, dtype=torch.float64)
                segments.append(("branch_text", l_k, k))
                pos.append(g_tk)
                row += l_k

                ref_cur = cursor - float(r_k)
                for r_idx, z in enumerate(entry.get("ref_audio_latents", ())):
                    rt = z.shape[-1]
                    if rt > 0:
                        segments.append(("branch_ref_audio", rt * 2, (k, r_idx)))
                        pos.append(minimax_model._audio_grid(ref_cur, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    ref_cur += float(rt)

                ak_start = row
                segments.append(("branch_audio", self.take_len, k))
                pos.append(base_audio_pos)
                audio_pos.append(torch.arange(row, row + self.take_len))
                audio_update.append(torch.ones(self.take_len, dtype=torch.bool))
                row += self.take_len
                self.target_audio_spans.append((ak_start, row))
                self.branches.append((b_start, row, self.shared_end))
            else:
                ak_start = row
                segments.append(("branch_audio", self.take_len, k))
                pos.append(base_audio_pos)
                audio_pos.append(torch.arange(row, row + self.take_len))
                audio_update.append(torch.ones(self.take_len, dtype=torch.bool))
                row += self.take_len
                self.target_audio_spans.append((ak_start, row))
                self.branches.append((b_start, row, self.text_0_end))

        self.seq_len = row
        self.position_ids = torch.cat(pos)
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)

        seg_abs = []
        off = 0
        for kind, n, meta in segments:
            seg_abs.append((off, off + n, kind, meta))
            off += n
        self.segment_specs = seg_abs
        self.segments = [(a, b, kind) for a, b, kind, _ in seg_abs]

    def build_main_layout(self, coupling_mode: str):
        segs = []
        for a, b, kind, _ in self.segment_specs:
            if a >= self.main_end:
                break
            segs.append((a, min(b, self.main_end), kind))
        return types.SimpleNamespace(seq_len=self.main_end, segments=segs)


def _call_lse_op(op_name: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    op = getattr(torch.ops.aten, op_name)
    if op_name == "_scaled_dot_product_flash_attention":
        res = op(q, k, v, dropout_p=0.0, is_causal=False)
    else:
        res = op(q, k, v, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=False)
    out, lse = res[0], res[1]
    if lse.ndim == 4:
        lse = lse.squeeze(-1)
    # Memory-efficient attention pads LSE along Q to a multiple of 32.
    lse = lse[..., :q.shape[2]]
    return out, lse


def _sdpa_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run unmasked SDPA returning (output, logsumexp[B, H, Q]) when supported, else None."""
    if q.device.type != "cuda" or q.dtype not in (torch.bfloat16, torch.float16):
        return None

    key = (q.device.type, q.dtype)
    if key in _LSE_OP_CACHE:
        cached = _LSE_OP_CACHE[key]
        if cached is None:
            return None
        try:
            return _call_lse_op(cached, q, k, v)
        except RuntimeError:
            _LSE_OP_CACHE.pop(key, None)

    for op_name in (
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
    ):
        if not hasattr(torch.ops.aten, op_name):
            continue
        try:
            res = _call_lse_op(op_name, q, k, v)
            _LSE_OP_CACHE[key] = op_name
            return res
        except RuntimeError:
            continue

    _LSE_OP_CACHE[key] = None
    return None


def _merge_lse(out_c: torch.Tensor, lse_c: torch.Tensor, out_s: torch.Tensor, lse_s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    m = torch.maximum(lse_c, lse_s)
    w_c = torch.exp(lse_c - m).unsqueeze(-1)
    w_s = torch.exp(lse_s - m).unsqueeze(-1)
    return ((w_c * out_c.float() + w_s * out_s.float()) / (w_c + w_s)).to(dtype)


def _isolated_audio_attention(
    q_extra: torch.Tensor,
    k_shared: torch.Tensor,
    v_shared: torch.Tensor,
    k_extra: torch.Tensor,
    v_extra: torch.Tensor,
    n_extra: int,
    take_len: int,
) -> torch.Tensor:
    """Compute exact isolated attention for `n_extra` equal-length takes against shared + own take."""
    _, num_heads, _, head_dim = q_extra.shape

    cross = _sdpa_with_lse(q_extra, k_shared, v_shared)
    if cross is not None:
        out_cross, lse_cross = cross
        q_self = q_extra.reshape(1, num_heads, n_extra, take_len, head_dim).permute(0, 2, 1, 3, 4).reshape(n_extra, num_heads, take_len, head_dim)
        k_self = k_extra.reshape(1, num_heads, n_extra, take_len, head_dim).permute(0, 2, 1, 3, 4).reshape(n_extra, num_heads, take_len, head_dim)
        v_self = v_extra.reshape(1, num_heads, n_extra, take_len, head_dim).permute(0, 2, 1, 3, 4).reshape(n_extra, num_heads, take_len, head_dim)
        self_res = _sdpa_with_lse(q_self, k_self, v_self)
        if self_res is not None:
            out_self, lse_self = self_res
            out_self = out_self.permute(1, 0, 2, 3).reshape(1, num_heads, n_extra * take_len, head_dim)
            lse_self = lse_self.permute(1, 0, 2).reshape(1, num_heads, n_extra * take_len)
            return _merge_lse(out_cross, lse_cross, out_self, lse_self, q_extra.dtype)

    outs = []
    for idx in range(n_extra):
        sl = slice(idx * take_len, (idx + 1) * take_len)
        qi = q_extra[:, :, sl, :]
        ki = torch.cat((k_shared, k_extra[:, :, sl, :]), dim=2)
        vi = torch.cat((v_shared, v_extra[:, :, sl, :]), dim=2)
        outs.append(F.scaled_dot_product_attention(qi, ki, vi, dropout_p=0.0, is_causal=False))
    return torch.cat(outs, dim=2)


def _isolated_branch_attention(
    q_bh: torch.Tensor,
    k_bh: torch.Tensor,
    v_bh: torch.Tensor,
    branches: list[tuple[int, int, int]],
) -> torch.Tensor:
    """Compute exact isolated attention for variable-length branches [(a, b, kv_end), ...]."""
    _, num_heads, _, head_dim = q_bh.shape
    out_slots: list[torch.Tensor | None] = [None] * len(branches)

    groups: dict[int, list[tuple[int, int, int]]] = {}
    for orig_idx, (a, b, kv_end) in enumerate(branches):
        groups.setdefault(kv_end, []).append((orig_idx, a, b))

    for kv_end, grp in groups.items():
        k_shared = k_bh[:, :, :kv_end, :]
        v_shared = v_bh[:, :, :kv_end, :]
        q_grp = torch.cat([q_bh[:, :, a:b, :] for _, a, b in grp], dim=2)
        cross = _sdpa_with_lse(q_grp, k_shared, v_shared)
        lengths = [b - a for _, a, b in grp]

        if cross is not None:
            out_cross, lse_cross = cross
            if len(set(lengths)) == 1:
                blen = lengths[0]
                n_grp = len(grp)
                q_self = q_grp.reshape(1, num_heads, n_grp, blen, head_dim).permute(0, 2, 1, 3, 4).reshape(n_grp, num_heads, blen, head_dim)
                k_grp = torch.cat([k_bh[:, :, a:b, :] for _, a, b in grp], dim=2)
                v_grp = torch.cat([v_bh[:, :, a:b, :] for _, a, b in grp], dim=2)
                k_self = k_grp.reshape(1, num_heads, n_grp, blen, head_dim).permute(0, 2, 1, 3, 4).reshape(n_grp, num_heads, blen, head_dim)
                v_self = v_grp.reshape(1, num_heads, n_grp, blen, head_dim).permute(0, 2, 1, 3, 4).reshape(n_grp, num_heads, blen, head_dim)
                self_res = _sdpa_with_lse(q_self, k_self, v_self)
                if self_res is not None:
                    out_self, lse_self = self_res
                    out_self = out_self.permute(1, 0, 2, 3).reshape(1, num_heads, n_grp * blen, head_dim)
                    lse_self = lse_self.permute(1, 0, 2).reshape(1, num_heads, n_grp * blen)
                    merged = _merge_lse(out_cross, lse_cross, out_self, lse_self, q_bh.dtype)
                    off = 0
                    for orig_idx, a, b in grp:
                        bl = b - a
                        out_slots[orig_idx] = merged[:, :, off:off + bl, :]
                        off += bl
                    continue

            off = 0
            all_ok = True
            for orig_idx, a, b in grp:
                bl = b - a
                self_res = _sdpa_with_lse(q_bh[:, :, a:b, :], k_bh[:, :, a:b, :], v_bh[:, :, a:b, :])
                if self_res is None:
                    all_ok = False
                    break
                out_s, lse_s = self_res
                out_slots[orig_idx] = _merge_lse(
                    out_cross[:, :, off:off + bl, :],
                    lse_cross[:, :, off:off + bl],
                    out_s,
                    lse_s,
                    q_bh.dtype,
                )
                off += bl
            if all_ok:
                continue

        # Portable fallback
        for orig_idx, a, b in grp:
            qi = q_bh[:, :, a:b, :]
            ki = torch.cat((k_shared, k_bh[:, :, a:b, :]), dim=2)
            vi = torch.cat((v_shared, v_bh[:, :, a:b, :]), dim=2)
            out_slots[orig_idx] = F.scaled_dot_product_attention(qi, ki, vi, dropout_p=0.0, is_causal=False)

    return torch.cat(out_slots, dim=2)


class MultiTakeAudioAttention:
    """Drop-in replacement for MiniMaxH3 Attention.forward isolating extra audio takes/branches."""

    def __init__(self, attn: minimax_model.Attention, layout, main_layout, coupling_mode: str):
        self.attn = attn
        self.layout = layout
        self.main_layout = main_layout
        self.coupling_mode = coupling_mode

    def __call__(self, x: torch.Tensor, rope_freqs=None, transformer_options={}) -> torch.Tensor:
        attn = self.attn
        s = x.shape[0]
        q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
        v = v.view(s, attn.heads, attn.head_dim)
        if rope_freqs is not None:
            q = q.view(1, s, attn.heads, attn.head_dim)
            k = k.view(1, s, attn.heads, attn.head_dim)
            qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            if comfy.model_management.in_training:
                q, k = comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
            else:
                comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            q = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
            k = attn.k_norm(k.view(s, attn.heads, attn.head_dim))

        q_bh = q.transpose(0, 1).unsqueeze(0)
        k_bh = k.transpose(0, 1).unsqueeze(0)
        v_bh = v.transpose(0, 1).unsqueeze(0)

        if isinstance(self.layout, MultiTakeAudioBranchLayout):
            main_end = self.layout.main_end
            main_opts = transformer_options.copy()
            main_opts["minimax_h3_layout"] = self.main_layout
            out_main = optimized_attention(
                AttentionTensorContainer(q_bh[:, :, :main_end, :]),
                AttentionTensorContainer(k_bh[:, :, :main_end, :]),
                AttentionTensorContainer(v_bh[:, :, :main_end, :]),
                attn.heads,
                preferred_attention=attn.comfy_attention,
                mask=None,
                skip_reshape=True,
                transformer_options=main_opts,
            )
            if not self.layout.branches:
                return attn.out_proj(out_main.squeeze(0))
            out_extra = _isolated_branch_attention(q_bh, k_bh, v_bh, self.layout.branches)
            extra_len = s - main_end
            out_extra = out_extra.transpose(1, 2).reshape(1, extra_len, attn.heads * attn.head_dim)
            out = torch.cat((out_main, out_extra), dim=1).squeeze(0)
            return attn.out_proj(out)

        audio_start = self.layout.audio_start
        take_len = self.layout.take_len
        if self.coupling_mode == "take_0_coupled":
            main_end = audio_start + take_len
            n_extra = self.layout.num_takes - 1
        else:
            main_end = audio_start
            n_extra = self.layout.num_takes

        main_opts = transformer_options.copy()
        main_opts["minimax_h3_layout"] = self.main_layout
        out_main = optimized_attention(
            AttentionTensorContainer(q_bh[:, :, :main_end, :]),
            AttentionTensorContainer(k_bh[:, :, :main_end, :]),
            AttentionTensorContainer(v_bh[:, :, :main_end, :]),
            attn.heads,
            preferred_attention=attn.comfy_attention,
            mask=None,
            skip_reshape=True,
            transformer_options=main_opts,
        )

        if n_extra <= 0 or take_len <= 0:
            return attn.out_proj(out_main.squeeze(0))

        out_extra = _isolated_audio_attention(
            q_bh[:, :, main_end:, :],
            k_bh[:, :, :audio_start, :],
            v_bh[:, :, :audio_start, :],
            k_bh[:, :, main_end:, :],
            v_bh[:, :, main_end:, :],
            n_extra,
            take_len,
        )
        out_extra = out_extra.transpose(1, 2).reshape(1, n_extra * take_len, attn.heads * attn.head_dim)
        out = torch.cat((out_main, out_extra), dim=1).squeeze(0)
        return attn.out_proj(out)


def _resolve_take_assignments(take_conds_cfg: dict | None, num_takes: int) -> list[dict | None]:
    entries = (take_conds_cfg or {}).get("entries") or []
    mode = (take_conds_cfg or {}).get("assignment_mode", "fallback_to_base")
    out: list[dict | None] = [None] * num_takes
    if not entries or num_takes <= 1:
        return out
    for k in range(1, num_takes):
        if mode == "cycle":
            out[k] = entries[(k - 1) % len(entries)]
        else:
            if k - 1 < len(entries):
                out[k] = entries[k - 1]
    return out


def _embed_branch_pack(
    dit: minimax_model.MiniMaxH3Model,
    video_x: torch.Tensor,
    audio_x: torch.Tensor,
    context: torch.Tensor,
    layout: MultiTakeAudioBranchLayout,
    take_assignments: list[dict | None],
    payload: dict,
    transformer_options: dict,
) -> torch.Tensor:
    device = video_x.device
    dtype = context.dtype
    img_update = layout.img_update.to(device)

    video_rows = minimax_model.patchify_video(video_x.to(torch.float32), dit.patch_size)
    cond_video_rows = dit._cond_video_rows(payload, device)
    all_video_rows = video_rows
    if cond_video_rows is not None:
        all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
        all_video_rows[~img_update] = cond_video_rows
        all_video_rows[img_update] = video_rows
    video_embed = dit.video_patch_proj(all_video_rows).to(dtype)

    # Assemble all audio rows (base cond/ref + per-branch ref_audio + target takes) for one audio_patch_proj call.
    target_audio_rows = minimax_model.pack_audio(audio_x.to(torch.float32))
    cond_audio_rows = dit._cond_audio_rows(payload, device)
    branch_ref_map: dict[tuple[int, int], torch.Tensor] = {}
    aud_aug = float(payload.get("audio_cond_noise_aug", minimax_model.AUDIO_COND_TIMESTEP))
    seed = int(payload.get("seed", 0)) + 1

    audio_chunks = []
    if cond_audio_rows is not None:
        audio_chunks.append(cond_audio_rows)
    for k, entry in enumerate(take_assignments):
        if entry is None:
            continue
        for r_idx, z in enumerate(entry.get("ref_audio_latents", ())):
            r = minimax_model.pack_audio(z.to(torch.float32))
            if aud_aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aud_aug * r + (1.0 - aud_aug) * noise.to(r.device)
            r = r.to(device)
            branch_ref_map[(k, r_idx)] = r
            audio_chunks.append(r)
    audio_chunks.append(target_audio_rows)
    all_audio_rows = torch.cat(audio_chunks, dim=0)
    audio_embed = dit.audio_patch_proj(all_audio_rows).to(dtype)

    base_cond_len = 0 if cond_audio_rows is None else cond_audio_rows.shape[0]
    branch_ref_offsets: dict[tuple[int, int], tuple[int, int]] = {}
    cur_off = base_cond_len
    for k, entry in enumerate(take_assignments):
        if entry is None:
            continue
        for r_idx in range(len(entry.get("ref_audio_latents", ()))):
            n_r = branch_ref_map[(k, r_idx)].shape[0]
            branch_ref_offsets[(k, r_idx)] = (cur_off, cur_off + n_r)
            cur_off += n_r
    target_audio_base = cur_off

    text_0 = context[0]
    if text_0.shape[-1] != dit.hidden_size:
        text_0 = dit.token_refiner(dit.condition_proj(text_0), transformer_options=transformer_options)

    branch_texts: dict[int, torch.Tensor] = {}
    for k, entry in enumerate(take_assignments):
        if entry is None:
            continue
        t_k = entry["text"].to(device=device, dtype=dtype)[0]
        if t_k.shape[-1] != dit.hidden_size:
            t_k = dit.token_refiner(dit.condition_proj(t_k), transformer_options=transformer_options)
        branch_texts[k] = t_k

    h = torch.empty(layout.seq_len, dit.hidden_size, dtype=dtype, device=device)
    voff = 0
    base_aoff = 0
    for a, b, kind, meta in layout.segment_specs:
        n = b - a
        if kind == "text":
            h[a:b] = text_0
        elif kind == "branch_text":
            h[a:b] = branch_texts[meta]
        elif kind in ("cond", "ref_img", "video"):
            h[a:b] = video_embed[voff:voff + n]
            voff += n
        elif kind in ("cond_audio", "ref_audio"):
            h[a:b] = audio_embed[base_aoff:base_aoff + n]
            base_aoff += n
        elif kind == "branch_ref_audio":
            ro, re = branch_ref_offsets[meta]
            h[a:b] = audio_embed[ro:re]
        elif kind in ("audio", "branch_audio"):
            toff = target_audio_base + meta * layout.take_len
            h[a:b] = audio_embed[toff:toff + n]
    return h


def make_multi_take_audio_extra_conds(orig_extra_conds):
    """Wrap MiniMaxH3.extra_conds to preprocess optional per-take text/audio conditionings."""

    def multi_take_audio_extra_conds(self, **kwargs):
        out = orig_extra_conds(**kwargs)
        raw_take_conds = kwargs.get("h3_multi_take_audio_conds", None)
        if not raw_take_conds or "minimax_payload" not in out:
            return out
        raw_entries = raw_take_conds.get("entries") or []
        if not raw_entries:
            return out

        device = kwargs["device"]
        dtype = self.get_dtype_inference()
        processed = []
        for entry in raw_entries:
            text = entry["text"].to(device=device, dtype=dtype)
            text = self.diffusion_model.preprocess_text_embeds(text)
            processed.append({
                "text": text,
                "text_token_tags": entry.get("text_token_tags"),
                "ref_audio_latents": list(entry.get("ref_audio_latents") or ()),
            })

        payload = out["minimax_payload"].cond
        payload["multi_take_audio_conds"] = {
            "entries": processed,
            "assignment_mode": raw_take_conds.get("assignment_mode", "fallback_to_base"),
        }
        return out

    multi_take_audio_extra_conds._h3_multi_take_audio_orig_extra_conds = orig_extra_conds
    return multi_take_audio_extra_conds


def make_multi_take_audio_forward(orig_forward, coupling_mode: str):
    """Create a bound-ready _forward replacement supporting multi-take audio."""

    def multi_take_audio_forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kwargs):
        audio_x = x[1]
        audio_channels = audio_x.shape[2]
        if audio_channels % 2 != 0:
            raise ValueError(f"MiniMax H3 Multi-Take Audio expects an even stereo channel count, got {audio_channels}")
        num_takes = audio_channels // 2
        if num_takes == 1:
            return orig_forward(x, timestep, context, transformer_options=transformer_options,
                                minimax_payload=minimax_payload, denoise_mask=denoise_mask,
                                audio_denoise_mask=audio_denoise_mask, **kwargs)

        video_x = x[0]
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, self.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 Multi-Take Audio supports video batch size 1")

        payload = minimax_payload or {}
        device = video_x.device
        dtype = context.dtype

        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[1]

        take_assignments = _resolve_take_assignments(payload.get("multi_take_audio_conds"), num_takes)
        use_branches = any(entry is not None for entry in take_assignments)

        if use_branches:
            layout = MultiTakeAudioBranchLayout(
                text_len, latent_t, lat_h, lat_w, audio_t, num_takes,
                take_assignments=take_assignments,
                coupling_mode=coupling_mode,
                keyframes=payload.get("keyframes"),
                refs=payload.get("refs"),
            )
        else:
            layout = MultiTakeAudioPackedLayout(
                text_len, latent_t, lat_h, lat_w, audio_t, num_takes,
                keyframes=payload.get("keyframes"),
                refs=payload.get("refs"),
            )
        main_layout = layout.build_main_layout(coupling_mode)
        transformer_options["minimax_h3_layout"] = layout

        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - minimax_model.time_shift_sigma(sigma_v, shift_v, shift_a))

        vis_aug = float(payload.get("visual_cond_noise_aug", minimax_model.VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", minimax_model.AUDIO_COND_TIMESTEP))
        seg_t = {
            "text": t_v,
            "branch_text": t_v,
            "video": t_v,
            "audio": t_a,
            "branch_audio": t_a,
            "cond": max(t_v, vis_aug),
            "ref_img": max(t_v, vis_aug),
            "cond_audio": max(t_a, aud_aug),
            "ref_audio": max(t_a, aud_aug),
            "branch_ref_audio": max(t_a, aud_aug),
        }

        t_pin_v = max(t_v, minimax_model.VISUAL_COND_TIMESTEP)
        t_pin_a = max(t_a, minimax_model.AUDIO_COND_TIMESTEP)
        video_rows_t = None
        audio_rows_t = None
        if denoise_mask is not None:
            m = minimax_model.mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
            if m is not None:
                rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
                if rows_t.unique().numel() == 1:
                    seg_t["video"] = float(rows_t[0])
                else:
                    video_rows_t = rows_t
        if audio_denoise_mask is not None:
            m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
            if not bool((m >= 1.0 - 1e-3).all()):
                sigma_a = 1.0 - t_a
                rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a)
                if rows_t.unique().numel() == 1:
                    seg_t["audio"] = float(rows_t[0])
                    seg_t["branch_audio"] = float(rows_t[0])
                else:
                    audio_rows_t = rows_t

        unique_t = sorted(
            {t_v, t_a}
            | {seg_t[k] for _, _, k in layout.segments}
            | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set())
            | (set(audio_rows_t.unique().tolist()) if audio_rows_t is not None else set())
        )
        t_row = {t: i for i, t in enumerate(unique_t)}

        def rows_to_mod_index(rows_t, tag):
            levels = rows_t.unique()
            base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()], dtype=torch.long, device=rows_t.device)
            return base[torch.searchsorted(levels, rows_t)]

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        if use_branches:
            for a, b, kind, meta in layout.segment_specs:
                row_base = t_row[seg_t[kind]] * 3
                if kind == "text" and text_tags is not None:
                    mod_segments.extend(minimax_model._tag_runs(a, b, row_base, text_tags))
                elif kind == "branch_text":
                    b_tags = take_assignments[meta].get("text_token_tags")
                    if b_tags is not None:
                        mod_segments.extend(minimax_model._tag_runs(a, b, row_base, b_tags))
                    else:
                        mod_segments.append((a, b, row_base + 1))
                elif kind == "video" and video_rows_t is not None:
                    mod_segments.append((a, b, rows_to_mod_index(video_rows_t, 0)))
                elif kind in ("audio", "branch_audio") and audio_rows_t is not None:
                    sl = audio_rows_t[meta * layout.take_len:(meta + 1) * layout.take_len]
                    mod_segments.append((a, b, rows_to_mod_index(sl, 2)))
                else:
                    tag = 1 if "text" in kind else (2 if "audio" in kind else 0)
                    mod_segments.append((a, b, row_base + tag))
            h = _embed_branch_pack(self, video_x, audio_x, context, layout, take_assignments, payload, transformer_options)
        else:
            for a, b, kind in layout.segments:
                row_base = t_row[seg_t[kind]] * 3
                if kind == "text" and text_tags is not None:
                    mod_segments.extend(minimax_model._tag_runs(a, b, row_base, text_tags))
                elif kind == "video" and video_rows_t is not None:
                    mod_segments.append((a, b, rows_to_mod_index(video_rows_t, minimax_model.SEG_TAG[kind])))
                elif kind == "audio" and audio_rows_t is not None:
                    mod_segments.append((a, b, rows_to_mod_index(audio_rows_t, minimax_model.SEG_TAG[kind])))
                else:
                    mod_segments.append((a, b, row_base + minimax_model.SEG_TAG[kind]))
            h = self._embed_and_pack(video_x, audio_x, context, layout, payload, transformer_options)

        t_emb = self._time_embedding(unique_t, device, dtype)

        rope_freqs = minimax_model.rope_rotation_table(self.rope_freqs(layout.position_ids, device), h.dtype)
        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), device, transformer_options)
        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            multi_attn = MultiTakeAudioAttention(block.attn, layout, main_layout, coupling_mode)
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _block=block, _attn=multi_attn):
                    return {
                        "img": _block(
                            args["img"],
                            args["t_emb"],
                            args["mod_segments"],
                            args["rope_freqs"],
                            transformer_options=args["transformer_options"],
                            attention=args.get("attention") or _attn,
                        )
                    }

                h = blocks_replace[("double_block", i)](
                    {
                        "img": h,
                        "t_emb": t_emb,
                        "mod_segments": mod_segments,
                        "rope_freqs": rope_freqs,
                        "layout": layout,
                        "transformer_options": transformer_options,
                    },
                    {"original_block": block_wrap},
                )["img"]
            else:
                h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options, attention=multi_attn)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        grids = (
            minimax_model.pdd_grid(self.final_layer.pdd_steps, shift_v),
            minimax_model.pdd_grid(self.final_layer.pdd_steps, shift_a),
        )
        if use_branches:
            h_final = torch.cat([h[va:vb], *[h[ak:bk] for ak, bk in layout.target_audio_spans]], dim=0)
            v_len = vb - va
            if video_rows_t is not None:
                video_seg = (0, v_len, rows_to_mod_index(video_rows_t, 0) // 3)
            else:
                video_seg = (0, v_len, t_row[seg_t["video"]])
            if audio_rows_t is not None:
                audio_seg = (v_len, h_final.shape[0], rows_to_mod_index(audio_rows_t, 0) // 3)
            else:
                audio_seg = (v_len, h_final.shape[0], t_row[seg_t["audio"]])
            v, a = self.final_layer(h_final, t_emb, video_seg, audio_seg, sigma_v, transformer_options.get("sample_sigmas"), grids)
        else:
            aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
            if video_rows_t is not None:
                video_seg = (va, vb, rows_to_mod_index(video_rows_t, 0) // 3)
            else:
                video_seg = (va, vb, t_row[seg_t["video"]])
            if audio_rows_t is not None:
                audio_seg = (aa, ab, rows_to_mod_index(audio_rows_t, 0) // 3)
            else:
                audio_seg = (aa, ab, t_row[seg_t["audio"]])
            v, a = self.final_layer(h, t_emb, video_seg, audio_seg, sigma_v, transformer_options.get("sample_sigmas"), grids)

        video_out = minimax_model.unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = minimax_model.unpack_audio(a, ch=audio_channels)
        return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]

    multi_take_audio_forward._h3_multi_take_audio_orig_forward = orig_forward
    return multi_take_audio_forward


def _scheduled_correlation(progress: float, start_corr: float, end_corr: float, start_pct: float, end_pct: float) -> float:
    if end_pct <= start_pct:
        return float(end_corr if progress >= start_pct else start_corr)
    if progress <= start_pct:
        return float(start_corr)
    if progress >= end_pct:
        return float(end_corr)
    alpha = (progress - start_pct) / (end_pct - start_pct)
    return float(start_corr + (end_corr - start_corr) * alpha)


def make_take0_correlation_post_cfg(
    start_correlation: float,
    end_correlation: float,
    corr_start_percent: float,
    corr_end_percent: float,
):
    """Create a post-CFG callback that blends extra audio takes' x0 toward Take 0 over sampling."""
    start_corr = max(0.0, min(1.0, float(start_correlation)))
    end_corr = max(0.0, min(1.0, float(end_correlation)))
    start_pct = max(0.0, min(1.0, float(corr_start_percent)))
    end_pct = max(0.0, min(1.0, float(corr_end_percent)))

    def post_cfg_take0_correlation(args):
        denoised = args["denoised"]
        model = args["model"]
        sigma = args["sigma"]
        model_options = args.get("model_options", {})

        to = model_options.get("transformer_options", {})
        shift_v = float(to.get("minimax_h3_sigma_shift_video", getattr(model.diffusion_model, "sigma_shift_video", 12.0)))
        sigma_v = float(sigma.flatten()[0]) if isinstance(sigma, torch.Tensor) else float(sigma)
        sigma_v = max(1e-6, min(1.0, sigma_v))
        base_sigma = float(minimax_model.time_shift_sigma(sigma_v, shift_v, 1.0))
        progress = max(0.0, min(1.0, 1.0 - base_sigma))

        w = _scheduled_correlation(progress, start_corr, end_corr, start_pct, end_pct)
        if w <= 0.0:
            return denoised

        is_nested = bool(getattr(denoised, "is_nested", False))
        latent_shapes = getattr(model, "latent_shapes", None)
        if is_nested:
            streams = list(denoised.unbind())
        elif latent_shapes is not None and len(latent_shapes) >= 2:
            streams = comfy.utils.unpack_latents(denoised, latent_shapes)
        else:
            return denoised

        if len(streams) < 2:
            return denoised
        audio = streams[1]
        if audio.ndim != 4 or audio.shape[2] <= 2 or audio.shape[2] % 2 != 0:
            return denoised

        b, c, ch, t = audio.shape
        num_takes = ch // 2
        take0 = audio[:, :, 0:2, :]
        if w >= 1.0:
            blended = take0.repeat(1, 1, num_takes - 1, 1)
        else:
            extra = audio[:, :, 2:, :].view(b, c, num_takes - 1, 2, t)
            blended = torch.lerp(
                extra.float(),
                take0.unsqueeze(2).float().expand_as(extra),
                w,
            ).to(dtype=audio.dtype).reshape(b, c, (num_takes - 1) * 2, t)

        streams[1] = torch.cat((take0, blended), dim=2)
        if is_nested:
            return comfy.nested_tensor.NestedTensor(streams)
        return comfy.utils.pack_latents(streams)[0]

    post_cfg_take0_correlation._h3_multi_take_audio_corr_fn = True
    return post_cfg_take0_correlation


def patch_minimax_h3_multi_take_audio(
    model,
    coupling_mode: str = "take_0_coupled",
    start_correlation: float = 0.0,
    end_correlation: float = 0.0,
    corr_start_percent: float = 0.0,
    corr_end_percent: float = 0.5,
):
    """Clone `model` and install the MiniMax H3 multi-take audio forward & extra_conds patches."""
    if coupling_mode not in COUPLING_MODES:
        raise ValueError(f"Unsupported coupling_mode {coupling_mode!r}; expected one of {COUPLING_MODES}")

    patched = model.clone()
    diffusion_model = patched.model.diffusion_model
    if not isinstance(diffusion_model, minimax_model.MiniMaxH3Model) or diffusion_model.audio_latents_dim is None:
        raise ValueError(
            "MiniMaxH3MultiTakeAudioPatch requires an audio-video MiniMaxH3Model; "
            f"received {diffusion_model.__class__.__name__}."
        )

    current_forward = patched.get_model_object("diffusion_model._forward")
    orig_forward = getattr(current_forward, "_h3_multi_take_audio_orig_forward", current_forward)
    bound_forward = types.MethodType(make_multi_take_audio_forward(orig_forward, coupling_mode), diffusion_model)
    patched.add_object_patch("diffusion_model._forward", bound_forward)

    current_extra_conds = patched.get_model_object("extra_conds")
    orig_extra_conds = getattr(current_extra_conds, "_h3_multi_take_audio_orig_extra_conds", current_extra_conds)
    bound_extra_conds = types.MethodType(make_multi_take_audio_extra_conds(orig_extra_conds), patched.model)
    patched.add_object_patch("extra_conds", bound_extra_conds)

    post_cfg_fns = patched.model_options.get("sampler_post_cfg_function")
    if post_cfg_fns:
        patched.model_options["sampler_post_cfg_function"] = [
            fn for fn in post_cfg_fns if not getattr(fn, "_h3_multi_take_audio_corr_fn", False)
        ]

    if start_correlation > 0.0 or end_correlation > 0.0:
        corr_fn = make_take0_correlation_post_cfg(
            start_correlation,
            end_correlation,
            corr_start_percent,
            corr_end_percent,
        )
        patched.set_model_sampler_post_cfg_function(corr_fn, disable_cfg1_optimization=False)

    return patched
