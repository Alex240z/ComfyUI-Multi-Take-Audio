"""ComfyUI V3 nodes for MiniMax H3 multi-take audio generation and auditioning."""

from __future__ import annotations

import torch

import comfy.nested_tensor
import comfy.sample
import node_helpers
from comfy_api.latest import io

from .audition_media import build_audition_media
from .multi_take_audio_patch import ASSIGNMENT_MODES, patch_minimax_h3_multi_take_audio


def _unpack_h3_av_latent(av_latent):
    samples = av_latent.get("samples") if isinstance(av_latent, dict) else None
    if (
        samples is None
        or not getattr(samples, "is_nested", False)
        or len(samples.tensors) != 2
    ):
        raise ValueError("Expected a 2-stream MiniMax H3 AV NestedTensor latent")
    video, audio = samples.unbind()
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError(f"Expected MiniMax H3 video latent [B, 24, T, H, W], got {tuple(video.shape)}")
    if audio.ndim != 4 or audio.shape[1] != 32 or audio.shape[2] < 2 or audio.shape[2] % 2 != 0:
        raise ValueError(f"Expected MiniMax H3 audio latent [B, 32, 2*N, T], got {tuple(audio.shape)}")
    return video, audio


class MiniMaxH3MultiTakeAudioPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MultiTakeAudioPatch",
            display_name="MiniMax H3 Multi-Take Audio Patch",
            category="model/patch/minimax",
            description=(
                "Enable isolated multi-take audio generation in a single MiniMax H3 pass. "
                "'take_0_coupled' keeps video-audio_0 bidirectional coupling identical to stock H3 "
                "while extra takes attend unidirectionally; 'all_unidirectional' treats all takes symmetrically."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="MiniMax H3 AV diffusion model to patch for multi-take audio generation.",
                ),
                io.DynamicCombo.Input(
                    "coupling_mode",
                    options=[
                        io.DynamicCombo.Option(
                            "take_0_coupled",
                            [
                                io.Float.Input(
                                    "start_correlation",
                                    default=1.0,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip=(
                                        "Initial post-CFG x0 pull toward take 0 for extra takes 1..N-1 (1.0 locks early steps to take 0's "
                                        "speech timing in a single sampler while keeping each take's own noise; 0.0 disables)."
                                    ),
                                ),
                                io.Float.Input(
                                    "end_correlation",
                                    default=0.0,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip=(
                                        "Final post-CFG x0 pull toward take 0 after corr_end_percent (0.0 lets takes diverge freely "
                                        "for the rest of sampling; higher values keep takes closer to take 0's voice/delivery)."
                                    ),
                                ),
                                io.Float.Input(
                                    "corr_start_percent",
                                    default=0.25,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="Sampling progress (0.0-1.0) where correlation begins ramping from start_correlation to end_correlation.",
                                ),
                                io.Float.Input(
                                    "corr_end_percent",
                                    default=0.55,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="Sampling progress (0.0-1.0) where correlation finishes ramping to end_correlation.",
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option("all_unidirectional", []),
                    ],
                    tooltip=(
                        "How video attends to audio takes: 'take_0_coupled' lets video attend to take 0 "
                        "(matching stock H3) while takes 1..N-1 follow video unidirectionally and exposes Take-0 correlation scheduling; "
                        "'all_unidirectional' keeps video independent of all audio takes (for use with reroll_audio_only)."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(
                    tooltip="Patched MiniMax H3 model supporting multi-take packed audio latents.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, coupling_mode="take_0_coupled") -> io.NodeOutput:
        if isinstance(coupling_mode, dict):
            mode = coupling_mode.get("coupling_mode", "take_0_coupled")
            start_correlation = coupling_mode.get("start_correlation", 0.0)
            end_correlation = coupling_mode.get("end_correlation", 0.0)
            corr_start_percent = coupling_mode.get("corr_start_percent", 0.0)
            corr_end_percent = coupling_mode.get("corr_end_percent", 0.5)
        else:
            mode = coupling_mode
            start_correlation = 0.0
            end_correlation = 0.0
            corr_start_percent = 0.0
            corr_end_percent = 0.5

        if mode != "take_0_coupled":
            start_correlation = 0.0
            end_correlation = 0.0

        return io.NodeOutput(
            patch_minimax_h3_multi_take_audio(
                model,
                coupling_mode=mode,
                start_correlation=start_correlation,
                end_correlation=end_correlation,
                corr_start_percent=corr_start_percent,
                corr_end_percent=corr_end_percent,
            )
        )


class MiniMaxH3PrepareMultiTakeAudioLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3PrepareMultiTakeAudioLatent",
            display_name="Prepare MiniMax H3 Multi-Take Audio Latent",
            category="model/latent/minimax",
            description=(
                "Expand a MiniMax H3 AV latent to generate `num_takes` stereo audio tracks in parallel. "
                "In 'reroll_audio_only' mode, locks the existing video latent via noise_mask and resets audio to zeros."
            ),
            inputs=[
                io.Latent.Input(
                    "av_latent",
                    tooltip="MiniMax H3 nested audio-video latent to expand into multiple audio takes.",
                ),
                io.Int.Input(
                    "num_takes",
                    default=4,
                    min=1,
                    max=32,
                    tooltip="Number of independent stereo audio takes to generate simultaneously in one pass.",
                ),
                io.Combo.Input(
                    "mode",
                    options=["joint_av", "reroll_audio_only"],
                    default="joint_av",
                    tooltip=(
                        "'joint_av' denoises video and all audio takes together from scratch; "
                        "'reroll_audio_only' locks the existing video stream (noise_mask=0) and resets audio to generate new takes."
                    ),
                ),
            ],
            outputs=[
                io.Latent.Output(
                    tooltip="Expanded AV latent with N packed stereo audio takes ready for sampling.",
                ),
            ],
        )

    @classmethod
    def execute(cls, av_latent, num_takes=4, mode="joint_av") -> io.NodeOutput:
        video, audio = _unpack_h3_av_latent(av_latent)
        out = av_latent.copy()

        if mode == "joint_av":
            base_audio = audio[:, :, :2, :]
            new_audio = base_audio.repeat(1, 1, num_takes, 1) if num_takes > 1 else base_audio.clone()
            noise_mask = av_latent.get("noise_mask")
            if noise_mask is not None and getattr(noise_mask, "is_nested", False):
                masks = noise_mask.unbind()
                if len(masks) >= 2:
                    audio_mask = masks[1][:, :, :2, :]
                    audio_mask = audio_mask.repeat(1, 1, num_takes, 1) if num_takes > 1 else audio_mask.clone()
                    out["noise_mask"] = comfy.nested_tensor.NestedTensor((masks[0], audio_mask))
        elif mode == "reroll_audio_only":
            new_audio = torch.zeros(
                (audio.shape[0], audio.shape[1], 2 * num_takes, audio.shape[3]),
                dtype=audio.dtype,
                device=audio.device,
            )
            out["noise_mask"] = comfy.nested_tensor.NestedTensor((torch.zeros_like(video), torch.ones_like(new_audio)))
        else:
            raise ValueError(f"Unsupported mode {mode!r}")

        out["samples"] = comfy.nested_tensor.NestedTensor((video, new_audio))
        return io.NodeOutput(out)


def _mix_seed64(value: int) -> int:
    z = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _derive_audio_take_seed(audio_seed: int, take_idx: int, seed_step: int) -> int:
    h = _mix_seed64(audio_seed & 0xFFFFFFFFFFFFFFFF)
    h = _mix_seed64(h ^ ((take_idx + 1) * 0x9E3779B97F4A7C15))
    if seed_step != 1:
        h = _mix_seed64(h ^ (seed_step * 0xBF58476D1CE4E5B9))
    return h


def _derive_sampler_seed(video_seed: int, audio_seed: int, seed_step: int) -> int:
    h = _mix_seed64(video_seed & 0xFFFFFFFFFFFFFFFF)
    h = _mix_seed64(h ^ _mix_seed64(audio_seed & 0xFFFFFFFFFFFFFFFF))
    if seed_step != 1:
        h = _mix_seed64(h ^ (seed_step * 0xBF58476D1CE4E5B9))
    return h & 0x7FFFFFFFFFFFFFFE


class Noise_MiniMaxH3MultiTakeAudio:
    def __init__(self, video_seed: int, audio_seed: int, seed_step: int, match_single_take_0: bool):
        self.video_seed = int(video_seed)
        self.audio_seed = int(audio_seed)
        self.seed_step = int(seed_step)
        self.match_single_take_0 = bool(match_single_take_0)
        self.seed = _derive_sampler_seed(self.video_seed, self.audio_seed, self.seed_step)

    def generate_noise(self, input_latent):
        latent_image = input_latent["samples"]
        batch_inds = input_latent.get("batch_index", None)
        if not getattr(latent_image, "is_nested", False):
            self.seed = self.video_seed
            return comfy.sample.prepare_noise(latent_image, self.video_seed, batch_inds)
        tensors = latent_image.unbind()
        if len(tensors) != 2 or tensors[1].ndim != 4 or tensors[1].shape[2] < 2 or tensors[1].shape[2] % 2 != 0:
            self.seed = self.video_seed
            return comfy.sample.prepare_noise(latent_image, self.video_seed, batch_inds)

        video_lat, audio_lat = tensors
        video_gen = torch.manual_seed(self.video_seed)
        video_noise = comfy.sample.prepare_noise_inner(video_lat, video_gen, batch_inds)

        num_takes = audio_lat.shape[2] // 2
        if num_takes == 1 and self.match_single_take_0:
            self.seed = self.video_seed
        else:
            self.seed = _derive_sampler_seed(self.video_seed, self.audio_seed, self.seed_step)

        take_ref = audio_lat[:, :, :2, :]
        takes = []
        for idx in range(num_takes):
            if idx == 0 and self.match_single_take_0:
                gen = video_gen
            else:
                seed = _derive_audio_take_seed(self.audio_seed, idx, self.seed_step)
                gen = torch.Generator("cpu").manual_seed(seed)
            takes.append(comfy.sample.prepare_noise_inner(take_ref, gen, batch_inds))

        audio_noise = torch.cat(takes, dim=2)
        return comfy.nested_tensor.NestedTensor((video_noise, audio_noise))


class MiniMaxH3MultiTakeAudioNoise(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MultiTakeAudioNoise",
            display_name="MiniMax H3 Multi-Take Audio Noise",
            category="model/sampling/noise",
            description=(
                "Generate independent per-take audio noise alongside deterministic video noise "
                "for SamplerCustomAdvanced. When match_single_take_0 is enabled, take 0 reproduces "
                "a standard 1-take run with video_seed identically."
            ),
            inputs=[
                io.Int.Input(
                    "video_seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    extra_dict={"control_prefix": "video"},
                    tooltip="Seed used to generate initial noise for the video stream (and take 0 when match_single_take_0 is enabled).",
                ),
                io.Int.Input(
                    "audio_seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    extra_dict={"control_prefix": "audio"},
                    tooltip="Base seed hashed independently for each audio take so incrementing audio_seed produces fresh takes with no overlap. Take 0 ignores this when match_single_take_0 is enabled.",
                ),
                io.Int.Input(
                    "seed_step",
                    default=1,
                    min=1,
                    max=1000000,
                    tooltip="Secondary salt mixed into per-take audio seed hashing to generate an alternate family of takes.",
                ),
                io.Boolean.Input(
                    "match_single_take_0",
                    default=True,
                    tooltip="When enabled, take 0 shares the exact RNG stream of a standard 1-take run using video_seed (so take 0 stays fixed when only audio_seed changes). Disable to vary take 0 with audio_seed as well.",
                ),
            ],
            outputs=[
                io.Noise.Output(
                    tooltip="Noise generator for SamplerCustomAdvanced producing separate video and per-take audio noise.",
                ),
            ],
        )

    @classmethod
    def execute(cls, video_seed, audio_seed, seed_step=1, match_single_take_0=True) -> io.NodeOutput:
        return io.NodeOutput(Noise_MiniMaxH3MultiTakeAudio(video_seed, audio_seed, seed_step, match_single_take_0))


class MiniMaxH3UnpackMultiTakeAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3UnpackMultiTakeAudio",
            display_name="Unpack MiniMax H3 Multi-Take Audio",
            category="model/latent/minimax",
            description=(
                "Split a sampled multi-take audio AV latent into the video latent, a batched [N, 32, 2, T] "
                "audio latent for VAEDecodeAudio, and a single-take AV latent."
            ),
            inputs=[
                io.Latent.Input(
                    "av_latent",
                    tooltip="Sampled MiniMax H3 multi-take audio AV latent containing N packed stereo audio takes.",
                ),
                io.Int.Input(
                    "selected_take",
                    default=0,
                    min=0,
                    max=31,
                    tooltip="0-based index of the audio take to bundle into the selected_av_latent output (clamped to valid range).",
                ),
            ],
            outputs=[
                io.Latent.Output(
                    display_name="video_latent",
                    tooltip="Video-only latent [1, 24, T, H, W] for VAE Decode.",
                ),
                io.Latent.Output(
                    display_name="audio_batch_latent",
                    tooltip="Batched audio latent [N, 32, 2, T] for VAE Decode Audio (decodes all N takes in one batch).",
                ),
                io.Latent.Output(
                    display_name="selected_av_latent",
                    tooltip="Single-take nested AV latent combining video with the chosen take (can feed back into Prepare Multi-Take Audio Latent for re-rolling).",
                ),
                io.Int.Output(
                    display_name="num_takes",
                    tooltip="Total number of audio takes unpacked from av_latent.",
                ),
            ],
        )

    @classmethod
    def execute(cls, av_latent, selected_take=0) -> io.NodeOutput:
        video, audio = _unpack_h3_av_latent(av_latent)
        if audio.shape[0] != 1:
            raise ValueError(f"Expected audio batch size 1 before unpacking, got {audio.shape[0]}")

        num_takes = audio.shape[2] // 2
        audio_batch = audio[0].view(audio.shape[1], num_takes, 2, audio.shape[3]).permute(1, 0, 2, 3).contiguous()
        idx = max(0, min(int(selected_take), num_takes - 1))

        base = av_latent.copy()
        base.pop("noise_mask", None)

        video_out = {**base, "samples": video}
        audio_batch_out = {**base, "samples": audio_batch}
        selected_av_out = {
            **base,
            "samples": comfy.nested_tensor.NestedTensor((video, audio_batch[idx:idx + 1])),
        }
        return io.NodeOutput(video_out, audio_batch_out, selected_av_out, num_takes)


class MiniMaxH3SelectAudioTake(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SelectAudioTake",
            display_name="Select Audio Take",
            category="audio",
            description="Select one take from a batched AUDIO output (e.g. from VAEDecodeAudio).",
            inputs=[
                io.Audio.Input(
                    "audio",
                    tooltip="Batched AUDIO containing N takes (e.g. from VAE Decode Audio).",
                ),
                io.Int.Input(
                    "take_index",
                    default=0,
                    min=0,
                    max=31,
                    tooltip="0-based index of the take to extract (clamped to valid range).",
                ),
            ],
            outputs=[
                io.Audio.Output(
                    display_name="audio",
                    tooltip="Single selected stereo AUDIO take ready for Create Video or Save Audio.",
                ),
                io.Int.Output(
                    display_name="num_takes",
                    tooltip="Total number of takes in the input audio batch.",
                ),
            ],
        )

    @classmethod
    def execute(cls, audio, take_index=0) -> io.NodeOutput:
        if audio is None:
            raise ValueError("MiniMaxH3SelectAudioTake: input audio is None")
        waveform = audio["waveform"]
        num_takes = waveform.shape[0]
        if num_takes < 1:
            raise ValueError("MiniMaxH3SelectAudioTake: input audio batch is empty")
        idx = max(0, min(int(take_index), num_takes - 1))
        selected = {"waveform": waveform[idx:idx + 1], "sample_rate": audio["sample_rate"]}
        return io.NodeOutput(selected, num_takes)


class MiniMaxH3AudioAudition(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AudioAudition",
            display_name="MiniMax H3 Audio Audition",
            category="audio",
            description=(
                "Lightweight AV preview player for rapidly auditioning batched audio takes against "
                "the decoded video with a persistent loop window, then passing the chosen take downstream."
            ),
            is_output_node=True,
            inputs=[
                io.Image.Input(
                    "images",
                    tooltip="Decoded video frame sequence [F, H, W, C] to preview alongside the audio takes.",
                ),
                io.Audio.Input(
                    "audio",
                    tooltip="Batched AUDIO containing all N decoded takes from VAE Decode Audio.",
                ),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=1.0,
                    max=120.0,
                    step=0.5,
                    tooltip="Playback frame rate of the input video frames (MiniMax H3 default is 24.0 fps).",
                ),
                io.Int.Input(
                    "selected_take",
                    default=0,
                    min=0,
                    max=31,
                    step=1,
                    tooltip="0-based index of the take to pass downstream. Clicking a take pill in the preview player updates this automatically.",
                ),
                io.Int.Input(
                    "preview_max_width",
                    default=512,
                    min=128,
                    max=1920,
                    step=32,
                    advanced=True,
                    tooltip="Maximum width (px) of the temporary preview MP4. Lower values encode faster and stay lighter in the browser.",
                ),
            ],
            outputs=[
                io.Audio.Output(
                    display_name="audio",
                    tooltip="Selected single-take AUDIO passed downstream (e.g. directly into Create Video).",
                ),
                io.Int.Output(
                    display_name="selected_take",
                    tooltip="Clamped 0-based index of the selected take.",
                ),
                io.Int.Output(
                    display_name="num_takes",
                    tooltip="Total number of takes available in the input audio batch.",
                ),
            ],
        )

    @classmethod
    def execute(cls, images, audio, fps=24.0, selected_take=0, preview_max_width=512) -> io.NodeOutput:
        if audio is None:
            raise ValueError("MiniMaxH3AudioAudition: input audio is None")
        waveform = audio["waveform"]
        num_takes = int(waveform.shape[0])
        if num_takes < 1:
            raise ValueError("MiniMaxH3AudioAudition: input audio batch is empty")
        idx = max(0, min(int(selected_take), num_takes - 1))

        media = build_audition_media(images, audio, float(fps), int(preview_max_width))
        media["selected_take"] = idx

        selected_audio = {"waveform": waveform[idx:idx + 1], "sample_rate": audio["sample_rate"]}
        return io.NodeOutput(selected_audio, idx, num_takes, ui={"h3_audition": [media]})


class MiniMaxH3MultiTakeAudioConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MultiTakeAudioConditioning",
            display_name="MiniMax H3 Multi-Take Audio Conditioning",
            category="model/conditioning/minimax",
            description=(
                "Assign unique text prompts and/or reference audio conditionings to individual audio takes "
                "(take 0 keeps the main positive prompt; take_cond_1..N supply takes 1..N)."
            ),
            inputs=[
                io.Conditioning.Input(
                    "positive",
                    tooltip="Main positive conditioning used for the video stream, take 0, and any fallback takes.",
                ),
                io.Combo.Input(
                    "assignment_mode",
                    options=list(ASSIGNMENT_MODES),
                    default="fallback_to_base",
                    tooltip=(
                        "'fallback_to_base': take k uses take_cond_k and remaining takes fall back to the main positive prompt; "
                        "'cycle': takes 1..N-1 cycle across the connected take_cond inputs while take 0 keeps positive."
                    ),
                ),
                io.Autogrow.Input(
                    "take_conds",
                    optional=True,
                    tooltip="Optional per-take conditionings (take_cond_1 -> take 1, take_cond_2 -> take 2, etc.) from CLIPTextEncode or MiniMaxH3ReferenceToVideo.",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Conditioning.Input(
                            "take_cond",
                            tooltip="Conditioning for an extra audio take (uses its text prompt and any audio references).",
                        ),
                        prefix="take_cond_",
                        min=0,
                        max=31,
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="positive",
                    tooltip="Conditioning carrying per-take text/reference audio payloads for the patched H3 model.",
                ),
            ],
        )

    @classmethod
    def execute(cls, positive, assignment_mode="fallback_to_base", take_conds=None) -> io.NodeOutput:
        if not take_conds:
            return io.NodeOutput(positive)

        ordered_keys = sorted(
            (k for k, v in take_conds.items() if v is not None and len(v) > 0),
            key=lambda name: int(name.rsplit("_", 1)[-1]) if name.rsplit("_", 1)[-1].isdigit() else 0,
        )
        entries = []
        for key in ordered_keys:
            cond_tensor, cond_meta = take_conds[key][0]
            cond_meta = cond_meta or {}
            ref_audio_latents = [
                ref["audio_latent"]
                for ref in (cond_meta.get("minimax_refs") or ())
                if ref.get("audio_latent") is not None
            ]
            entries.append({
                "text": cond_tensor,
                "text_token_tags": cond_meta.get("minimax_token_tags"),
                "ref_audio_latents": ref_audio_latents,
            })

        if not entries:
            return io.NodeOutput(positive)

        out = node_helpers.conditioning_set_values(
            positive,
            {"h3_multi_take_audio_conds": {"entries": entries, "assignment_mode": assignment_mode}},
        )
        return io.NodeOutput(out)
