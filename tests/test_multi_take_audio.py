import asyncio
import importlib.util
import os
import sys
import unittest
import wave
from pathlib import Path

import av
import torch
import torch.nn.functional as F
from torch import nn

import comfy.cli_args

comfy.cli_args.args.use_pytorch_cross_attention = True

import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.ops
import comfy.sample
import comfy.samplers
import comfy.supported_models
import folder_paths
from comfy.ldm.minimax import model as minimax_model


PACK_DIR = Path(__file__).resolve().parents[1]


def _load_pack_module():
    pkg_name = "comfyui_h3_multi_take_audio_testpkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        PACK_DIR / "__init__.py",
        submodule_search_locations=[str(PACK_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


PACK = _load_pack_module()
multi_take_audio_patch = sys.modules[f"{PACK.__name__}.multi_take_audio_patch"]
nodes_mod = sys.modules[f"{PACK.__name__}.nodes"]


def _build_test_dit(
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    num_layers: int = 2,
    pdd_steps: int = 1,
    seed: int = 42,
):
    gen = torch.Generator("cpu").manual_seed(seed)
    torch.manual_seed(seed)
    m = minimax_model.MiniMaxH3Model(
        hidden_size=256,
        num_layers=num_layers,
        token_refiner_num_layers=1,
        num_attention_heads=2,
        attention_head_dim=128,
        ffn_hidden_size=512,
        latents_dim=24,
        audio_latents_dim=32,
        patch_size=(1, 2, 2),
        text_dim=64,
        timestep_input_dim=32,
        time_embed_hidden_size=128,
        time_embed_dim=128,
        rope_inv_freq_len=16,
        pdd_steps=pdd_steps,
        dtype=dtype,
        device=device,
        operations=comfy.ops.disable_weight_init,
    )
    with torch.no_grad():
        for name, param in m.named_parameters():
            if "norm" in name and "weight" in name:
                param.fill_(1.0)
            elif "bias" in name:
                param.zero_()
            else:
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.02
                param.copy_(vals.to(device=device, dtype=param.dtype))
        inv = 10000.0 ** (-torch.arange(16, dtype=torch.float32) / 16.0)
        m.rope.inv_freq.copy_(inv.to(device=device))
    m.requires_grad_(False)
    m.eval()
    return m


def _wrap_patcher(dit, device: str, dtype: torch.dtype):
    class TestConfig(comfy.supported_models.MiniMaxH3):
        unet_config = {"image_model": "minimax_h3"}

    cfg = TestConfig(unet_config={"image_model": "minimax_h3"})
    base = comfy.model_base.MiniMaxH3.__new__(comfy.model_base.MiniMaxH3)
    nn.Module.__init__(base)
    base.model_config = cfg
    base.model_type = comfy.model_base.ModelType.FLOW_AV
    base.manual_cast_dtype = None
    base.device = torch.device(device)
    base.process_latent_in = lambda x: comfy.model_base.MiniMaxH3.process_latent_in(base, x)
    base.process_latent_out = lambda x: comfy.model_base.MiniMaxH3.process_latent_out(base, x)
    base.latent_format = cfg.latent_format
    base.model_sampling = comfy.model_base.model_sampling(cfg, comfy.model_base.ModelType.FLOW_AV)
    base.model_sampling.set_parameters(shift=12.0, audio_shift=3.0)
    base.current_patcher = None
    base.latent_shapes = None
    base.adm_channels = 0
    base.concat_keys = ()
    base.memory_usage_factor = cfg.memory_usage_factor
    base.memory_usage_factor_conds = ()
    base.memory_usage_shape_process = {}
    base.diffusion_model = dit
    base.get_dtype_inference = lambda: dtype

    load_dev = torch.device(device)
    return comfy.model_patcher.ModelPatcher(base, load_device=load_dev, offload_device=torch.device("cpu"))


def _dense_masked_override(audio_start: int, take_len: int, num_takes: int, coupling_mode: str):
    """Build an optimized_attention_override enforcing exact dense boolean masking."""
    total_len = audio_start + num_takes * take_len
    mask = torch.zeros((total_len, total_len), dtype=torch.bool)
    mask[:audio_start, :audio_start] = True
    if coupling_mode == "take_0_coupled":
        t0_end = audio_start + take_len
        mask[:t0_end, :t0_end] = True
    for k in range(num_takes):
        a = audio_start + k * take_len
        b = a + take_len
        mask[a:b, :audio_start] = True
        mask[a:b, a:b] = True

    def override(orig_fn, q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        assert skip_reshape
        m = mask_tensor.to(device=q.device).unsqueeze(0).unsqueeze(0)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, dropout_p=0.0, is_causal=False)
        if skip_output_reshape:
            return out
        b, _, seq_len, dim_head = out.shape
        return out.transpose(1, 2).reshape(b, seq_len, heads * dim_head)

    mask_tensor = mask
    return override


class MultiTakeAudioTests(unittest.TestCase):
    def _device_cases(self):
        cases = [("cpu", torch.float32, 1e-4)]
        if torch.cuda.is_available():
            cases.append(("cuda", torch.bfloat16, 2e-2))
        return cases

    def test_single_take_passthrough(self):
        dit = _build_test_dit(device="cpu", dtype=torch.float32, num_layers=1)
        patcher = _wrap_patcher(dit, "cpu", torch.float32)
        patched = multi_take_audio_patch.patch_minimax_h3_multi_take_audio(patcher, coupling_mode="take_0_coupled")

        video = torch.randn(1, 24, 2, 4, 4)
        audio = torch.randn(1, 32, 2, 11)
        context = torch.randn(1, 6, 256)
        timestep = torch.tensor([500.0])

        with torch.no_grad():
            ref_v, ref_a = dit._forward([video, audio], timestep, context, transformer_options={}, minimax_payload={})
            patched.patch_model()
            try:
                got_v, got_a = dit._forward([video, audio], timestep, context, transformer_options={}, minimax_payload={})
            finally:
                patched.unpatch_model()

        self.assertTrue(torch.equal(got_v, ref_v))
        self.assertTrue(torch.equal(got_a, ref_a))

    def test_take_0_coupled_matches_vanilla_and_isolates_takes(self):
        for device, dtype, atol in self._device_cases():
            with self.subTest(device=device, dtype=dtype):
                torch.manual_seed(7)
                dit = _build_test_dit(device=device, dtype=dtype, num_layers=2)
                patcher = _wrap_patcher(dit, device, dtype)
                patched = multi_take_audio_patch.patch_minimax_h3_multi_take_audio(patcher, coupling_mode="take_0_coupled")

                num_takes = 4
                audio_t = 37  # non-multiple of 32 to exercise LSE padding slicing
                video = torch.randn(1, 24, 2, 4, 4, device=device, dtype=dtype)
                takes = [torch.randn(1, 32, 2, audio_t, device=device, dtype=dtype) for _ in range(num_takes)]
                audio_multi = torch.cat(takes, dim=2)
                context = torch.randn(1, 7, 256, device=device, dtype=dtype)
                timestep = torch.tensor([650.0], device=device)

                with torch.no_grad():
                    ref_v0, ref_a0 = dit._forward([video, takes[0]], timestep, context, transformer_options={}, minimax_payload={})

                    patched.patch_model()
                    try:
                        got_v, got_a = dit._forward([video, audio_multi], timestep, context, transformer_options={}, minimax_payload={})

                        takes_pert = list(takes)
                        takes_pert[2] = takes_pert[2] + 3.5
                        pert_v, pert_a = dit._forward(
                            [video, torch.cat(takes_pert, dim=2)],
                            timestep,
                            context,
                            transformer_options={},
                            minimax_payload={},
                        )
                    finally:
                        patched.unpatch_model()

                torch.testing.assert_close(got_v, ref_v0, atol=atol, rtol=atol)
                torch.testing.assert_close(got_a[:, :, 0:2, :], ref_a0, atol=atol, rtol=atol)

                self.assertTrue(torch.equal(got_v, pert_v))
                self.assertTrue(torch.equal(got_a[:, :, 0:2, :], pert_a[:, :, 0:2, :]))
                self.assertTrue(torch.equal(got_a[:, :, 2:4, :], pert_a[:, :, 2:4, :]))
                self.assertTrue(torch.equal(got_a[:, :, 6:8, :], pert_a[:, :, 6:8, :]))
                self.assertFalse(torch.equal(got_a[:, :, 4:6, :], pert_a[:, :, 4:6, :]))

                # Ground-truth dense masked reference for every extra take
                layout = multi_take_audio_patch.MultiTakeAudioPackedLayout(7, 2, 4, 4, audio_t, num_takes)
                override = _dense_masked_override(layout.audio_start, layout.take_len, num_takes, "take_0_coupled")
                with torch.no_grad():
                    # Run unpatched blocks via a dense-mask attention wrapper on the same reordered sequence
                    h = dit._embed_and_pack(video, audio_multi, context, layout, {}, {})
                    t_v = float(1.0 - 0.65)
                    t_a = float(1.0 - minimax_model.time_shift_sigma(0.65, 12.0, 3.0))
                    t_emb = dit._time_embedding([t_a, t_v], device, dtype)
                    mod_segs = [(a, b, (0 if k == "audio" else 1) * 3 + minimax_model.SEG_TAG[k]) for a, b, k in layout.segments]
                    h = dit._run_blocks(h, t_emb, mod_segs, layout, {"optimized_attention_override": override})
                    va, vb, _ = next(s for s in layout.segments if s[2] == "video")
                    aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
                    v_ref, a_ref = dit.final_layer(h, t_emb, (va, vb, 1), (aa, ab, 0), torch.tensor(0.65), None, (minimax_model.pdd_grid(1, 12.0), minimax_model.pdd_grid(1, 3.0)))
                    v_ref = -minimax_model.unpatchify_video(v_ref, 2, 2, 2, 24, (1, 2, 2)).to(dtype)
                    a_ref = -minimax_model.unpack_audio(a_ref, ch=num_takes * 2).to(dtype)

                torch.testing.assert_close(got_v, v_ref, atol=atol, rtol=atol)
                torch.testing.assert_close(got_a, a_ref, atol=atol, rtol=atol)

    def test_all_unidirectional_symmetry_and_isolation(self):
        for device, dtype, atol in self._device_cases():
            with self.subTest(device=device, dtype=dtype):
                torch.manual_seed(11)
                dit = _build_test_dit(device=device, dtype=dtype, num_layers=2)
                patcher = _wrap_patcher(dit, device, dtype)
                patched = multi_take_audio_patch.patch_minimax_h3_multi_take_audio(patcher, coupling_mode="all_unidirectional")

                audio_t = 37
                video = torch.randn(1, 24, 2, 4, 4, device=device, dtype=dtype)
                takes = [torch.randn(1, 32, 2, audio_t, device=device, dtype=dtype) for _ in range(4)]
                context = torch.randn(1, 5, 256, device=device, dtype=dtype)
                timestep = torch.tensor([400.0], device=device)

                with torch.no_grad():
                    patched.patch_model()
                    try:
                        v_a, a_a = dit._forward([video, torch.cat(takes, dim=2)], timestep, context, transformer_options={}, minimax_payload={})

                        pert_takes = list(takes)
                        pert_takes[0] = pert_takes[0] - 2.0
                        v_p, a_p = dit._forward([video, torch.cat(pert_takes, dim=2)], timestep, context, transformer_options={}, minimax_payload={})

                        swapped_takes = [takes[2], takes[1], takes[0], takes[3]]
                        v_s, a_s = dit._forward([video, torch.cat(swapped_takes, dim=2)], timestep, context, transformer_options={}, minimax_payload={})
                    finally:
                        patched.unpatch_model()

                self.assertTrue(torch.equal(v_a, v_p))
                self.assertTrue(torch.equal(a_a[:, :, 2:, :], a_p[:, :, 2:, :]))

                torch.testing.assert_close(v_a, v_s, atol=atol, rtol=atol)
                torch.testing.assert_close(a_a[:, :, 0:2, :], a_s[:, :, 4:6, :], atol=atol, rtol=atol)
                torch.testing.assert_close(a_a[:, :, 4:6, :], a_s[:, :, 0:2, :], atol=atol, rtol=atol)
                torch.testing.assert_close(a_a[:, :, 2:4, :], a_s[:, :, 2:4, :], atol=atol, rtol=atol)

    def test_keyframes_refs_masks_pdd_and_audio_scale(self):
        dit = _build_test_dit(device="cpu", dtype=torch.float32, num_layers=1, pdd_steps=4)
        patcher = _wrap_patcher(dit, "cpu", torch.float32)
        patched = multi_take_audio_patch.patch_minimax_h3_multi_take_audio(patcher, coupling_mode="take_0_coupled")

        video = torch.randn(1, 24, 2, 4, 4)
        audio = torch.randn(1, 32, 6, 15)
        context = torch.randn(1, 6, 256)
        timestep = torch.tensor([500.0])
        sample_sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])

        cond_video = torch.randn(1, 24, 1, 4, 4)
        cond_audio = torch.randn(1, 32, 2, 4)
        ref_img = torch.randn(1, 24, 1, 4, 4)
        ref_aud = torch.randn(1, 32, 2, 3)

        payload = {
            "keyframes": [{"resolved_frame_index": 0, "latent": cond_video, "audio_latent": cond_audio}],
            "refs": [
                {"kind": "image", "latent_h": 4, "latent_w": 4, "latent": ref_img},
                {"kind": "audio", "ref_audio_t": 3, "audio_latent": ref_aud},
            ],
            "cond_video_latents": [cond_video, ref_img],
            "cond_audio_latents": [cond_audio, ref_aud],
            "audio_scale": 4.0,
            "seed": 123,
        }
        video_mask = torch.zeros(1, 1, 2, 4, 4)
        audio_mask = torch.ones(1, 1, 6, 15)
        audio_mask[:, :, 0:2, :4] = 0.25

        with torch.no_grad():
            patched.patch_model()
            try:
                out_v, out_a = dit.forward(
                    [video, audio],
                    timestep,
                    context,
                    transformer_options={"sample_sigmas": sample_sigmas},
                    minimax_payload=payload,
                    denoise_mask=video_mask,
                    audio_denoise_mask=audio_mask,
                )
            finally:
                patched.unpatch_model()

        self.assertEqual(out_v.shape, video.shape)
        self.assertEqual(out_a.shape, audio.shape)
        self.assertTrue(torch.all(out_v == 0))
        self.assertTrue(torch.isfinite(out_a).all())

    def test_nodes_and_entrypoint(self):
        self.assertEqual(PACK.WEB_DIRECTORY, "./web")
        self.assertTrue((PACK_DIR / "web" / "audio_audition.js").is_file())

        ext = asyncio.run(PACK.comfy_entrypoint())
        node_classes = asyncio.run(ext.get_node_list())
        ids = {cls.GET_SCHEMA().node_id for cls in node_classes}
        self.assertEqual(
            ids,
            {
                "MiniMaxH3MultiTakeAudioPatch",
                "MiniMaxH3PrepareMultiTakeAudioLatent",
                "MiniMaxH3MultiTakeAudioConditioning",
                "MiniMaxH3MultiTakeAudioNoise",
                "MiniMaxH3UnpackMultiTakeAudio",
                "MiniMaxH3SelectAudioTake",
                "MiniMaxH3AudioAudition",
            },
        )
        for cls in node_classes:
            schema = cls.GET_SCHEMA()
            for inp in schema.inputs:
                self.assertTrue(bool(getattr(inp, "tooltip", None)), f"{schema.node_id}.{inp.id} missing tooltip")
                for opt in getattr(inp, "options", None) or ():
                    for sub_inp in getattr(opt, "inputs", None) or ():
                        self.assertTrue(
                            bool(getattr(sub_inp, "tooltip", None)),
                            f"{schema.node_id}.{inp.id}[{opt.key}].{sub_inp.id} missing tooltip",
                        )
            for out in schema.outputs:
                self.assertTrue(bool(getattr(out, "tooltip", None)), f"{schema.node_id}.output.{out.display_name} missing tooltip")

        video = torch.ones(1, 24, 2, 4, 4)
        audio = torch.zeros(1, 32, 2, 15)
        av_latent = {"samples": comfy.nested_tensor.NestedTensor((video, audio))}

        joint = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(av_latent, num_takes=4, mode="joint_av")[0]
        jv, ja = joint["samples"].unbind()
        self.assertEqual(jv.shape, (1, 24, 2, 4, 4))
        self.assertEqual(ja.shape, (1, 32, 8, 15))
        self.assertNotIn("noise_mask", joint)

        reroll = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(av_latent, num_takes=3, mode="reroll_audio_only")[0]
        rv, ra = reroll["samples"].unbind()
        rm_v, rm_a = reroll["noise_mask"].unbind()
        self.assertEqual(rv.shape, (1, 24, 2, 4, 4))
        self.assertEqual(ra.shape, (1, 32, 6, 15))
        self.assertTrue(torch.all(rm_v == 0))
        self.assertTrue(torch.all(rm_a == 1))

        noise_gen = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=99, audio_seed=500, seed_step=7, match_single_take_0=True
        )[0]
        self.assertEqual(noise_gen.video_seed, 99)
        self.assertEqual(noise_gen.seed, nodes_mod._derive_sampler_seed(99, 500, 7))
        multi_noise = noise_gen.generate_noise(joint)
        single_noise = comfy.sample.prepare_noise(av_latent["samples"], 99)
        nv, na = multi_noise.unbind()
        sv, sa = single_noise.unbind()
        self.assertTrue(torch.equal(nv, sv))
        self.assertTrue(torch.equal(na[:, :, 0:2, :], sa))
        self.assertFalse(torch.equal(na[:, :, 0:2, :], na[:, :, 2:4, :]))
        self.assertFalse(torch.equal(na[:, :, 2:4, :], na[:, :, 4:6, :]))

        fake_takes = torch.cat([torch.full((1, 32, 2, 15), float(i)) for i in range(4)], dim=2)
        packed_out = {"samples": comfy.nested_tensor.NestedTensor((video, fake_takes)), "noise_mask": "stale"}
        v_out, a_batch, sel_av, count = nodes_mod.MiniMaxH3UnpackMultiTakeAudio.execute(packed_out, selected_take=2)
        self.assertEqual(count, 4)
        self.assertNotIn("noise_mask", v_out)
        self.assertEqual(a_batch["samples"].shape, (4, 32, 2, 15))
        self.assertTrue(torch.all(a_batch["samples"][2] == 2.0))
        self.assertTrue(torch.all(sel_av["samples"].unbind()[1] == 2.0))

        fake_audio = {
            "waveform": torch.arange(4, dtype=torch.float32).view(4, 1, 1).expand(4, 2, 100),
            "sample_rate": 32000,
        }
        sel_audio, a_count = nodes_mod.MiniMaxH3SelectAudioTake.execute(fake_audio, take_index=3)
        self.assertEqual(a_count, 4)
        self.assertEqual(sel_audio["waveform"].shape, (1, 2, 100))
        self.assertTrue(torch.all(sel_audio["waveform"] == 3.0))

    def test_audio_audition_node_and_cache(self):
        images = torch.rand(12, 128, 192, 3, dtype=torch.float32)
        t = torch.linspace(0, 1, 16000).view(1, 1, -1)
        waveform = torch.cat([torch.sin(2 * 3.14159 * (220.0 + i * 110.0) * t).expand(1, 2, 16000) for i in range(4)], dim=0)
        audio = {"waveform": waveform, "sample_rate": 32000}

        created_paths = []
        try:
            res1 = nodes_mod.MiniMaxH3AudioAudition.execute(
                images=images, audio=audio, fps=24.0, selected_take=2, preview_max_width=128
            )
            out_audio, sel_idx, count = res1.args
            self.assertEqual(sel_idx, 2)
            self.assertEqual(count, 4)
            self.assertEqual(out_audio["waveform"].shape, (1, 2, 16000))
            self.assertTrue(torch.equal(out_audio["waveform"], waveform[2:3]))

            media = res1.ui["h3_audition"][0]
            self.assertEqual(media["selected_take"], 2)
            self.assertEqual(media["num_takes"], 4)
            self.assertEqual(len(media["audios"]), 4)

            temp_root = Path(folder_paths.get_temp_directory())
            video_path = temp_root / media["video"]["subfolder"] / media["video"]["filename"]
            created_paths.append(video_path)
            self.assertTrue(video_path.is_file())
            with av.open(str(video_path), mode="r") as container:
                vstream = container.streams.video[0]
                self.assertEqual(vstream.width, 128)
                self.assertGreaterEqual(sum(1 for _ in container.decode(video=0)), 12)

            audio_paths = [temp_root / a["subfolder"] / a["filename"] for a in media["audios"]]
            created_paths.extend(audio_paths)
            for apath in audio_paths:
                self.assertTrue(apath.is_file())
                with wave.open(str(apath), "rb") as wf:
                    self.assertEqual(wf.getnchannels(), 2)
                    self.assertEqual(wf.getframerate(), 32000)
                    self.assertEqual(wf.getnframes(), 16000)

            mtimes_before = [p.stat().st_mtime_ns for p in [video_path, *audio_paths]]

            # Second run changing only selected_take reuses cached temp files
            res2 = nodes_mod.MiniMaxH3AudioAudition.execute(
                images=images, audio=audio, fps=24.0, selected_take=3, preview_max_width=128
            )
            out_audio2, sel_idx2, _ = res2.args
            self.assertEqual(sel_idx2, 3)
            self.assertTrue(torch.equal(out_audio2["waveform"], waveform[3:4]))
            media2 = res2.ui["h3_audition"][0]
            self.assertEqual(media2["video"]["filename"], media["video"]["filename"])
            mtimes_after = [p.stat().st_mtime_ns for p in [video_path, *audio_paths]]
            self.assertEqual(mtimes_before, mtimes_after)
        finally:
            for p in created_paths:
                if p.exists():
                    os.remove(p)

    def test_end_to_end_sampler_joint_and_reroll(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        dit = _build_test_dit(device=device, dtype=dtype, num_layers=1)
        patcher = _wrap_patcher(dit, device, dtype)
        patched = nodes_mod.MiniMaxH3MultiTakeAudioPatch.execute(patcher, coupling_mode="take_0_coupled")[0]

        video_init = torch.randn(1, 24, 2, 4, 4) * 0.2
        audio_init = torch.zeros(1, 32, 2, 13)
        av_latent = {"samples": comfy.nested_tensor.NestedTensor((video_init, audio_init))}

        pos_ctx = torch.randn(1, 5, 256)
        neg_ctx = torch.randn(1, 5, 256)
        positive = [[pos_ctx, {}]]
        negative = [[neg_ctx, {}]]

        joint_lat = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(av_latent, num_takes=4, mode="joint_av")[0]
        noise_obj = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=123, audio_seed=1000, seed_step=1, match_single_take_0=True
        )[0]
        joint_noise = noise_obj.generate_noise(joint_lat)

        sampled_joint = comfy.sample.sample(
            patched,
            joint_noise,
            steps=3,
            cfg=2.0,
            sampler_name="euler",
            scheduler="simple",
            positive=positive,
            negative=negative,
            latent_image=joint_lat["samples"],
            denoise=1.0,
            disable_pbar=True,
            seed=123,
        )
        v_joint, a_batch_joint, _, count_j = nodes_mod.MiniMaxH3UnpackMultiTakeAudio.execute(
            {"samples": sampled_joint}, selected_take=1
        )
        self.assertEqual(count_j, 4)
        self.assertTrue(torch.isfinite(v_joint["samples"]).all())
        self.assertEqual(a_batch_joint["samples"].shape, (4, 32, 2, 13))
        self.assertTrue(torch.isfinite(a_batch_joint["samples"]).all())
        self.assertFalse(torch.allclose(a_batch_joint["samples"][0], a_batch_joint["samples"][1]))

        reroll_lat = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(
            {"samples": comfy.nested_tensor.NestedTensor((v_joint["samples"], audio_init))},
            num_takes=4,
            mode="reroll_audio_only",
        )[0]
        reroll_noise_obj = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=123, audio_seed=2000, seed_step=5, match_single_take_0=False
        )[0]
        reroll_noise = reroll_noise_obj.generate_noise(reroll_lat)

        sampled_reroll = comfy.sample.sample(
            patched,
            reroll_noise,
            steps=3,
            cfg=2.0,
            sampler_name="euler",
            scheduler="simple",
            positive=positive,
            negative=negative,
            latent_image=reroll_lat["samples"],
            noise_mask=reroll_lat["noise_mask"],
            denoise=1.0,
            disable_pbar=True,
            seed=2000,
        )
        v_reroll, a_batch_reroll, _, count_r = nodes_mod.MiniMaxH3UnpackMultiTakeAudio.execute(
            {"samples": sampled_reroll}, selected_take=0
        )
        self.assertEqual(count_r, 4)
        torch.testing.assert_close(v_reroll["samples"].float(), v_joint["samples"].float(), atol=1e-3, rtol=1e-3)
        self.assertEqual(a_batch_reroll["samples"].shape, (4, 32, 2, 13))
        self.assertTrue(torch.isfinite(a_batch_reroll["samples"]).all())
        self.assertFalse(torch.allclose(a_batch_reroll["samples"][0], a_batch_reroll["samples"][2]))

    def test_scheduled_take0_correlation_post_cfg_and_sampling(self):
        sched = multi_take_audio_patch._scheduled_correlation
        self.assertAlmostEqual(sched(0.0, 1.0, 0.0, 0.25, 0.75), 1.0)
        self.assertAlmostEqual(sched(0.25, 1.0, 0.0, 0.25, 0.75), 1.0)
        self.assertAlmostEqual(sched(0.50, 1.0, 0.0, 0.25, 0.75), 0.5)
        self.assertAlmostEqual(sched(0.75, 1.0, 0.0, 0.25, 0.75), 0.0)
        self.assertAlmostEqual(sched(1.0, 1.0, 0.0, 0.25, 0.75), 0.0)
        self.assertAlmostEqual(sched(0.29, 1.0, 0.2, 0.3, 0.3), 1.0)
        self.assertAlmostEqual(sched(0.30, 1.0, 0.2, 0.3, 0.3), 0.2)

        dit = _build_test_dit(device="cpu", dtype=torch.float32, num_layers=1)
        patcher = _wrap_patcher(dit, "cpu", torch.float32)

        # Verify re-patching replaces rather than stacks post-CFG callbacks, and all_unidirectional disables correlation
        p1 = nodes_mod.MiniMaxH3MultiTakeAudioPatch.execute(
            patcher,
            coupling_mode={
                "coupling_mode": "take_0_coupled",
                "start_correlation": 1.0,
                "end_correlation": 0.0,
                "corr_start_percent": 0.25,
                "corr_end_percent": 0.75,
            },
        )[0]
        p2 = nodes_mod.MiniMaxH3MultiTakeAudioPatch.execute(
            p1,
            coupling_mode={
                "coupling_mode": "take_0_coupled",
                "start_correlation": 0.8,
                "end_correlation": 0.0,
                "corr_start_percent": 0.2,
                "corr_end_percent": 0.6,
            },
        )[0]
        fns = p2.model_options.get("sampler_post_cfg_function", [])
        self.assertEqual(len(fns), 1)
        p_uni = nodes_mod.MiniMaxH3MultiTakeAudioPatch.execute(
            p2,
            coupling_mode={"coupling_mode": "all_unidirectional"},
        )[0]
        self.assertEqual(len(p_uni.model_options.get("sampler_post_cfg_function", [])), 0)

        # Direct callback check on packed latents at progress=0.0 (w=1.0), 0.5 (w=0.5), 1.0 (w=0.0)
        fn = multi_take_audio_patch.make_take0_correlation_post_cfg(1.0, 0.0, 0.25, 0.75)
        video = torch.randn(1, 24, 2, 4, 4)
        takes = [torch.full((1, 32, 2, 13), float(i)) for i in range(4)]
        packed, shapes = comfy.utils.pack_latents([video, torch.cat(takes, dim=2)])
        p1.model.latent_shapes = shapes

        for base_prog, expected_w in [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]:
            sigma_v = minimax_model.time_shift_sigma(1.0 - base_prog, 1.0, 12.0)
            out = fn({"denoised": packed.clone(), "model": p1.model, "sigma": torch.tensor([sigma_v]), "model_options": {}})
            v_out, a_out = comfy.utils.unpack_latents(out, shapes)
            self.assertTrue(torch.equal(v_out, video))
            self.assertTrue(torch.equal(a_out[:, :, 0:2, :], takes[0]))
            for k in range(1, 4):
                expected_k = expected_w * takes[0] + (1.0 - expected_w) * takes[k]
                torch.testing.assert_close(a_out[:, :, 2 * k:2 * k + 2, :], expected_k, atol=1e-5, rtol=1e-5)

        # End-to-end sampling with both cfg=2.0 and cfg=1.0 (turbo)
        video_init = torch.zeros(1, 24, 2, 4, 4)
        audio_init = torch.zeros(1, 32, 2, 13)
        av_latent = {"samples": comfy.nested_tensor.NestedTensor((video_init, audio_init))}
        joint_lat = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(av_latent, num_takes=4, mode="joint_av")[0]
        noise = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=77, audio_seed=3000, seed_step=1, match_single_take_0=True
        )[0].generate_noise(joint_lat)
        pos_ctx = torch.randn(1, 5, 256)
        neg_ctx = torch.randn(1, 5, 256)

        for cfg in (2.0, 1.0):
            sampled = comfy.sample.sample(
                p1,
                noise,
                steps=4,
                cfg=cfg,
                sampler_name="euler",
                scheduler="simple",
                positive=[[pos_ctx, {}]],
                negative=[[neg_ctx, {}]],
                latent_image=joint_lat["samples"],
                denoise=1.0,
                disable_pbar=True,
                seed=77,
            )
            v_out, a_batch, _, count = nodes_mod.MiniMaxH3UnpackMultiTakeAudio.execute({"samples": sampled}, selected_take=0)
            self.assertEqual(count, 4)
            self.assertTrue(torch.isfinite(v_out["samples"]).all())
            self.assertTrue(torch.isfinite(a_batch["samples"]).all())
            self.assertFalse(torch.allclose(a_batch["samples"][0], a_batch["samples"][1]))
            self.assertFalse(torch.allclose(a_batch["samples"][1], a_batch["samples"][2]))

    def test_per_take_unique_conditioning_isolation_and_sampling(self):
        # Verify assignment resolution modes
        entries = [{"id": 1}, {"id": 2}]
        fb = multi_take_audio_patch._resolve_take_assignments({"entries": entries, "assignment_mode": "fallback_to_base"}, 4)
        self.assertEqual([x["id"] if x else None for x in fb], [None, 1, 2, None])
        cyc = multi_take_audio_patch._resolve_take_assignments({"entries": entries, "assignment_mode": "cycle"}, 4)
        self.assertEqual([x["id"] if x else None for x in cyc], [None, 1, 2, 1])

        for device, dtype, atol in self._device_cases():
            with self.subTest(device=device, dtype=dtype):
                torch.manual_seed(19)
                dit = _build_test_dit(device=device, dtype=dtype, num_layers=2)
                patcher = _wrap_patcher(dit, device, dtype)

                num_takes = 4
                audio_t = 37
                video = torch.randn(1, 24, 2, 4, 4, device=device, dtype=dtype)
                takes = [torch.randn(1, 32, 2, audio_t, device=device, dtype=dtype) for _ in range(num_takes)]
                audio_multi = torch.cat(takes, dim=2)
                base_ctx = torch.randn(1, 5, 256, device=device, dtype=dtype)
                ctx_1 = torch.randn(1, 9, 256, device=device, dtype=dtype)
                ctx_2 = torch.randn(1, 3, 256, device=device, dtype=dtype)
                ref_aud_2 = torch.randn(1, 32, 2, 7, device=device, dtype=dtype)
                timestep = torch.tensor([600.0], device=device)

                # Take 0: base_ctx; Take 1: ctx_1; Take 2: ctx_2 + ref_aud_2; Take 3: fallback to base_ctx
                take_conds_payload = {
                    "entries": [
                        {"text": ctx_1, "text_token_tags": None, "ref_audio_latents": []},
                        {"text": ctx_2, "text_token_tags": torch.tensor([[1, 0, 1]], device=device), "ref_audio_latents": [ref_aud_2]},
                    ],
                    "assignment_mode": "fallback_to_base",
                }
                payload = {"multi_take_audio_conds": take_conds_payload}

                patched_coupled = multi_take_audio_patch.patch_minimax_h3_multi_take_audio(patcher, coupling_mode="take_0_coupled")
                with torch.no_grad():
                    ref_v0, ref_a0 = dit._forward([video, takes[0]], timestep, base_ctx, transformer_options={}, minimax_payload={})

                    patched_coupled.patch_model()
                    try:
                        got_v, got_a = dit._forward([video, audio_multi], timestep, base_ctx, transformer_options={}, minimax_payload=payload)

                        # Perturb ctx_2 & takes[2]: video, take 0, take 1, take 3 must have ZERO diff
                        takes_pert = list(takes)
                        takes_pert[2] = takes_pert[2] + 2.5
                        payload_pert = {
                            "multi_take_audio_conds": {
                                "entries": [
                                    take_conds_payload["entries"][0],
                                    {"text": ctx_2 + 1.5, "text_token_tags": torch.tensor([[1, 0, 1]], device=device), "ref_audio_latents": [ref_aud_2]},
                                ],
                                "assignment_mode": "fallback_to_base",
                            }
                        }
                        pert_v, pert_a = dit._forward(
                            [video, torch.cat(takes_pert, dim=2)],
                            timestep,
                            base_ctx,
                            transformer_options={},
                            minimax_payload=payload_pert,
                        )
                    finally:
                        patched_coupled.unpatch_model()

                torch.testing.assert_close(got_v, ref_v0, atol=atol, rtol=atol)
                torch.testing.assert_close(got_a[:, :, 0:2, :], ref_a0, atol=atol, rtol=atol)

                self.assertTrue(torch.equal(got_v, pert_v))
                self.assertTrue(torch.equal(got_a[:, :, 0:2, :], pert_a[:, :, 0:2, :]))
                self.assertTrue(torch.equal(got_a[:, :, 2:4, :], pert_a[:, :, 2:4, :]))
                self.assertTrue(torch.equal(got_a[:, :, 6:8, :], pert_a[:, :, 6:8, :]))
                self.assertFalse(torch.equal(got_a[:, :, 4:6, :], pert_a[:, :, 4:6, :]))

                # Also verify all_unidirectional branch isolation (perturbing take 0 leaves video & takes 1..3 unchanged)
                patched_uni = multi_take_audio_patch.patch_minimax_h3_multi_take_audio(patcher, coupling_mode="all_unidirectional")
                with torch.no_grad():
                    patched_uni.patch_model()
                    try:
                        uni_v, uni_a = dit._forward([video, audio_multi], timestep, base_ctx, transformer_options={}, minimax_payload=payload)
                        takes_p0 = list(takes)
                        takes_p0[0] = takes_p0[0] - 2.0
                        uni_vp, uni_ap = dit._forward(
                            [video, torch.cat(takes_p0, dim=2)],
                            timestep,
                            base_ctx,
                            transformer_options={},
                            minimax_payload=payload,
                        )
                    finally:
                        patched_uni.unpatch_model()
                self.assertTrue(torch.equal(uni_v, uni_vp))
                self.assertTrue(torch.equal(uni_a[:, :, 2:, :], uni_ap[:, :, 2:, :]))

        # End-to-end sampling with MiniMaxH3MultiTakeAudioConditioning (raw text_dim=64 preprocessed via extra_conds)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        dit = _build_test_dit(device=device, dtype=dtype, num_layers=1)
        patcher = _wrap_patcher(dit, device, dtype)
        patched = nodes_mod.MiniMaxH3MultiTakeAudioPatch.execute(patcher, coupling_mode="take_0_coupled")[0]

        base_pos = [[torch.randn(1, 5, 64), {}]]
        take1_cond = [[torch.randn(1, 8, 64), {"minimax_refs": [{"kind": "audio", "ref_audio_t": 4, "audio_latent": torch.randn(1, 32, 2, 4)}]}]]
        take2_cond = [[torch.randn(1, 4, 64), {}]]
        pos = nodes_mod.MiniMaxH3MultiTakeAudioConditioning.execute(
            base_pos,
            assignment_mode="cycle",
            take_conds={"take_cond_1": take1_cond, "take_cond_2": take2_cond},
        )[0]
        neg = [[torch.randn(1, 5, 64), {}]]

        av_latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros(1, 24, 2, 4, 4), torch.zeros(1, 32, 2, 13)))}
        joint_lat = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(av_latent, num_takes=4, mode="joint_av")[0]
        noise = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=55, audio_seed=4000, seed_step=1, match_single_take_0=True
        )[0].generate_noise(joint_lat)

        sampled = comfy.sample.sample(
            patched,
            noise,
            steps=3,
            cfg=2.0,
            sampler_name="euler",
            scheduler="simple",
            positive=pos,
            negative=neg,
            latent_image=joint_lat["samples"],
            denoise=1.0,
            disable_pbar=True,
            seed=55,
        )
        v_out, a_batch, _, count = nodes_mod.MiniMaxH3UnpackMultiTakeAudio.execute({"samples": sampled}, selected_take=0)
        self.assertEqual(count, 4)
        self.assertTrue(torch.isfinite(v_out["samples"]).all())
        self.assertTrue(torch.isfinite(a_batch["samples"]).all())
        self.assertFalse(torch.allclose(a_batch["samples"][0], a_batch["samples"][1]))
        self.assertFalse(torch.allclose(a_batch["samples"][1], a_batch["samples"][2]))

    def test_audio_seed_increment_no_take_overlap(self):
        video_init = torch.zeros(1, 24, 2, 4, 4)
        audio_init = torch.zeros(1, 32, 2, 13)
        av_latent = {"samples": comfy.nested_tensor.NestedTensor((video_init, audio_init))}
        joint_lat = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(av_latent, num_takes=4, mode="joint_av")[0]

        def _split_takes(noise_obj):
            v_n, a_n = noise_obj.generate_noise(joint_lat).unbind()
            return v_n, [a_n[:, :, 2 * i : 2 * (i + 1), :] for i in range(4)]

        # match_single_take_0=True: video and take 0 stay fixed; takes 1..3 have zero overlap when audio_seed increments by 1
        n0 = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=42, audio_seed=100, seed_step=1, match_single_take_0=True
        )[0]
        n1 = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=42, audio_seed=101, seed_step=1, match_single_take_0=True
        )[0]
        v0, t0 = _split_takes(n0)
        v1, t1 = _split_takes(n1)
        self.assertTrue(torch.equal(v0, v1))
        self.assertTrue(torch.equal(t0[0], t1[0]))
        for j in range(1, 4):
            for i in range(4):
                self.assertFalse(torch.equal(t0[i], t1[j]), f"Unexpected collision between run0 take {i} and run1 take {j}")

        # match_single_take_0=False: ALL takes 0..3 have zero overlap when audio_seed increments by 1
        m0 = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=42, audio_seed=100, seed_step=1, match_single_take_0=False
        )[0]
        m1 = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=42, audio_seed=101, seed_step=1, match_single_take_0=False
        )[0]
        mv0, mt0 = _split_takes(m0)
        mv1, mt1 = _split_takes(m1)
        self.assertTrue(torch.equal(mv0, mv1))
        for j in range(4):
            for i in range(4):
                self.assertFalse(torch.equal(mt0[i], mt1[j]), f"Unexpected collision between run0 take {i} and run1 take {j}")

        # Changing seed_step produces a distinct set of extra takes
        s2 = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=42, audio_seed=100, seed_step=2, match_single_take_0=True
        )[0]
        _, st2 = _split_takes(s2)
        for j in range(1, 4):
            for i in range(4):
                self.assertFalse(torch.equal(t0[i], st2[j]), f"Unexpected collision when changing seed_step: {i} vs {j}")

        # Sampler seed varies with audio_seed/seed_step in multi-take runs and stays within signed 63-bit range
        for n_obj in (n0, n1, m0, m1, s2):
            self.assertGreaterEqual(n_obj.seed, 0)
            self.assertLessEqual(n_obj.seed, 0x7FFFFFFFFFFFFFFE)
        self.assertNotEqual(n0.seed, n1.seed)
        self.assertNotEqual(m0.seed, m1.seed)
        self.assertNotEqual(n0.seed, s2.seed)

        # Single-take match_single_take_0=True preserves exact video_seed as sampler seed
        single_lat = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(av_latent, num_takes=1, mode="joint_av")[0]
        n_single = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=42, audio_seed=100, seed_step=1, match_single_take_0=True
        )[0]
        n_single.generate_noise(single_lat)
        self.assertEqual(n_single.seed, 42)

        # End-to-end euler_ancestral reroll_audio_only sampling with fixed video_seed and audio_seed=100 vs 101
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        dit = _build_test_dit(device=device, dtype=dtype, num_layers=1)
        patcher = _wrap_patcher(dit, device, dtype)
        patched = nodes_mod.MiniMaxH3MultiTakeAudioPatch.execute(patcher, coupling_mode="take_0_coupled")[0]

        locked_video = torch.randn(1, 24, 2, 4, 4) * 0.25
        reroll_lat = nodes_mod.MiniMaxH3PrepareMultiTakeAudioLatent.execute(
            {"samples": comfy.nested_tensor.NestedTensor((locked_video, audio_init))},
            num_takes=4,
            mode="reroll_audio_only",
        )[0]
        pos = [[torch.randn(1, 5, 256), {}]]
        neg = [[torch.randn(1, 5, 256), {}]]

        noise_a = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=42, audio_seed=100, seed_step=1, match_single_take_0=True
        )[0]
        noise_b = nodes_mod.MiniMaxH3MultiTakeAudioNoise.execute(
            video_seed=42, audio_seed=101, seed_step=1, match_single_take_0=True
        )[0]
        na = noise_a.generate_noise(reroll_lat)
        nb = noise_b.generate_noise(reroll_lat)

        sa = comfy.sample.sample(
            patched, na, steps=3, cfg=1.0, sampler_name="euler_ancestral", scheduler="simple",
            positive=pos, negative=neg, latent_image=reroll_lat["samples"],
            noise_mask=reroll_lat["noise_mask"], denoise=1.0, disable_pbar=True, seed=noise_a.seed,
        )
        sb = comfy.sample.sample(
            patched, nb, steps=3, cfg=1.0, sampler_name="euler_ancestral", scheduler="simple",
            positive=pos, negative=neg, latent_image=reroll_lat["samples"],
            noise_mask=reroll_lat["noise_mask"], denoise=1.0, disable_pbar=True, seed=noise_b.seed,
        )
        va, aa, _, _ = nodes_mod.MiniMaxH3UnpackMultiTakeAudio.execute({"samples": sa}, selected_take=0)
        vb, ab, _, _ = nodes_mod.MiniMaxH3UnpackMultiTakeAudio.execute({"samples": sb}, selected_take=0)
        torch.testing.assert_close(va["samples"].float(), locked_video.float(), atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(vb["samples"].float(), locked_video.float(), atol=1e-3, rtol=1e-3)
        for take_idx in range(4):
            diff = (aa["samples"][take_idx] - ab["samples"][take_idx]).float().abs().mean().item()
            self.assertGreater(diff, 1e-2, f"Expected euler_ancestral take {take_idx} to differ when audio_seed changes")


if __name__ == "__main__":
    unittest.main()
