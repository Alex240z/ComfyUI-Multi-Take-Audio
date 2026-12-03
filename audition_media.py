"""Lightweight temporary MP4 + per-take WAV encoding for MiniMax H3 audio auditioning."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import os
import wave

import av
import torch

import comfy.utils
import folder_paths


_SUBFOLDER = "h3_audition"


def _even_dim(value: int) -> int:
    return max(2, (int(value) // 2) * 2)


def _fingerprint(images: torch.Tensor, waveform: torch.Tensor, sample_rate: int, fps: float, preview_max_width: int) -> str:
    h = hashlib.sha1()
    h.update(f"{tuple(images.shape)}|{tuple(waveform.shape)}|{sample_rate}|{fps:.6f}|{preview_max_width}".encode("utf-8"))

    first_frame = images[0].detach().cpu().reshape(-1)[::64].float().sum().item()
    last_frame = images[-1].detach().cpu().reshape(-1)[::64].float().sum().item()
    mid_frame = images[images.shape[0] // 2].detach().cpu().reshape(-1)[::64].float().sum().item()
    h.update(f"|{first_frame:.6f}|{mid_frame:.6f}|{last_frame:.6f}".encode("utf-8"))

    audio_sample = waveform.detach().cpu().reshape(-1)[::128].float()
    audio_sum = audio_sample.sum().item()
    audio_abs = audio_sample.abs().sum().item()
    h.update(f"|{audio_sum:.6f}|{audio_abs:.6f}".encode("utf-8"))
    return h.hexdigest()[:16]


def _encode_preview_mp4(images: torch.Tensor, out_path: str, fps: float, preview_max_width: int) -> None:
    _, orig_h, orig_w, _ = images.shape
    if orig_w > preview_max_width:
        scale = preview_max_width / float(orig_w)
        target_w = _even_dim(preview_max_width)
        target_h = _even_dim(round(orig_h * scale))
    else:
        target_w = _even_dim(orig_w)
        target_h = _even_dim(orig_h)

    frames = images[..., :3].detach()
    if (orig_w, orig_h) != (target_w, target_h):
        frames = comfy.utils.common_upscale(
            frames.movedim(-1, 1), target_w, target_h, "bilinear", "disabled"
        ).movedim(1, -1)

    rgb_uint8 = (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
    rate = Fraction(float(fps)).limit_denominator(10000)

    tmp_path = f"{out_path}.tmp.mp4"
    with av.open(tmp_path, mode="w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width = target_w
        stream.height = target_h
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "preset": "ultrafast",
            "crf": "26",
            "g": "6",
            "bf": "0",
            "tune": "zerolatency",
        }
        for idx in range(rgb_uint8.shape[0]):
            frame = av.VideoFrame.from_ndarray(rgb_uint8[idx], format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    os.replace(tmp_path, out_path)


def _encode_take_wav(waveform_take: torch.Tensor, out_path: str, sample_rate: int) -> None:
    # waveform_take: [C, L]
    num_channels = waveform_take.shape[0]
    pcm = (waveform_take.detach().clamp(-1.0, 1.0).transpose(0, 1).contiguous() * 32767.0).round().to(torch.int16).cpu().numpy()
    tmp_path = f"{out_path}.tmp.wav"
    with wave.open(tmp_path, "wb") as wf:
        wf.setnchannels(num_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    os.replace(tmp_path, out_path)


def build_audition_media(images: torch.Tensor, audio: dict, fps: float, preview_max_width: int = 512) -> dict:
    """Write or reuse temp preview MP4 and per-take WAV files for inline AV auditioning."""
    if images is None or images.ndim != 4 or images.shape[0] < 1:
        raise ValueError("MiniMaxH3AudioAudition expects a non-empty [F, H, W, C] image sequence")
    if audio is None or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("MiniMaxH3AudioAudition expects a valid AUDIO input")

    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if waveform.ndim != 3 or waveform.shape[0] < 1:
        raise ValueError(f"Expected AUDIO waveform [N, C, L], got {tuple(waveform.shape)}")

    num_takes = int(waveform.shape[0])
    num_frames = int(images.shape[0])
    num_samples = int(waveform.shape[2])

    temp_dir = os.path.join(folder_paths.get_temp_directory(), _SUBFOLDER)
    os.makedirs(temp_dir, exist_ok=True)

    digest = _fingerprint(images, waveform, sample_rate, float(fps), int(preview_max_width))
    video_filename = f"preview_{digest}.mp4"
    video_path = os.path.join(temp_dir, video_filename)

    audio_entries = []
    audio_paths = []
    for idx in range(num_takes):
        fname = f"take_{digest}_{idx}.wav"
        audio_paths.append(os.path.join(temp_dir, fname))
        audio_entries.append({
            "filename": fname,
            "subfolder": _SUBFOLDER,
            "type": "temp",
            "index": idx,
        })

    if not os.path.isfile(video_path):
        _encode_preview_mp4(images, video_path, float(fps), int(preview_max_width))

    for idx, apath in enumerate(audio_paths):
        if not os.path.isfile(apath):
            _encode_take_wav(waveform[idx], apath, sample_rate)

    video_duration = float(num_frames / float(fps))
    audio_duration = float(num_samples / float(sample_rate))
    return {
        "video": {
            "filename": video_filename,
            "subfolder": _SUBFOLDER,
            "type": "temp",
        },
        "audios": audio_entries,
        "fps": float(fps),
        "video_duration": video_duration,
        "audio_duration": audio_duration,
        "duration": float(max(video_duration, audio_duration)),
        "num_takes": num_takes,
    }
