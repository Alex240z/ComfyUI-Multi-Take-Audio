# ComfyUI Multi-Take Audio (MiniMax H3)

Custom ComfyUI nodes for generating and auditioning **N isolated stereo audio takes** in a single MiniMax H3 pass—avoiding repeated video denoising when auditioning dialogue, voices, sound effects, or timing variations.

## Features

- **Single-pass Multi-Take Audio (`joint_av` & `reroll_audio_only`)**: Packs `N` stereo audio streams `[1, 32, 2 * N, T]` alongside a single video stream so shared context and video tokens run once while each audio take remains attention-isolated from the other takes.
- **Two Attention Coupling Modes**:
  - `take_0_coupled` *(default)*: Video and Take 0 attend bidirectionally (reproducing standard 1-take MiniMax H3 quality), while extra takes `1..N-1` attend unidirectionally to `[shared context + video]` plus their own audio tokens. Includes an optional scheduled Take-0 `x0` correlation blend (`start_correlation` → `end_correlation` across `corr_start_percent`..`corr_end_percent`) to anchor lip-sync/timing early while letting extra takes diverge cleanly.
  - `all_unidirectional`: Video attends only to shared context and itself (`0` audio influence on video), while all audio takes `0..N-1` attend to video and themselves symmetrically.
- **Per-Take Unique Conditioning**: Assign distinct prompts, tags, or reference audio (`MiniMaxH3MultiTakeAudioConditioning`) to individual takes (`fallback_to_base` or `cycle`) while keeping video conditioning shared.
- **Video-Locked Audio Re-Rolling**: Re-use an existing denoised video latent with `reroll_audio_only` mode (`noise_mask = 0` on video, `1` on audio) to generate fresh batches of audio takes without regenerating the video.
- **Inline AV Audition Player**: Synchronized video + Web Audio API take switcher (`MiniMaxH3AudioAudition`) inside the ComfyUI node with 1-click take pills, persistent `[ In` / `Out ]` loop handles, and content-fingerprinted temp media caching so switching `selected_take` does not re-encode video/WAV files.

## Installation

Clone into your `ComfyUI/custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Alex240z/ComfyUI-Multi-Take-Audio.git
```

No extra Python dependencies are required beyond standard ComfyUI (PyTorch + PyAV).

## Example Workflow

An example workflow JSON is included in this repository:
- `H3 Multi-Take Audio Example WF.json`

Drag and drop it onto the ComfyUI canvas to load a complete setup.

## Nodes

| Node ID | Display Name | Purpose |
| --- | --- | --- |
| `MiniMaxH3MultiTakeAudioPatch` | MiniMax H3 Multi-Take Audio Patch | Clones and patches a MiniMax H3 AV model for multi-take isolated attention, per-take conditioning, and optional scheduled Take-0 correlation. |
| `MiniMaxH3PrepareMultiTakeAudioLatent` | Prepare MiniMax H3 Multi-Take Audio Latent | Expands an AV nested latent into `num_takes` stereo audio takes (`joint_av` or video-locked `reroll_audio_only`). |
| `MiniMaxH3MultiTakeAudioConditioning` | MiniMax H3 Multi-Take Audio Conditioning | Attaches per-take prompts/tags/reference audio (`take_cond_1..`) for audio takes while sharing base conditioning with video (`fallback_to_base` or `cycle`). |
| `MiniMaxH3MultiTakeAudioNoise` | MiniMax H3 Multi-Take Audio Noise | Generates independent per-take audio noise via 64-bit hashed seeds (`audio_seed`, `seed_step`) alongside `video_seed`, with `match_single_take_0` to match vanilla 1-take runs on Take 0. |
| `MiniMaxH3UnpackMultiTakeAudio` | Unpack MiniMax H3 Multi-Take Audio | Splits sampled multi-take AV latents into `video_latent`, batched `[N, 32, 2, T]` `audio_batch_latent` (ready for `VAEDecodeAudio`), `selected_av_latent`, and `num_takes`. |
| `MiniMaxH3SelectAudioTake` | Select Audio Take | Extracts a single stereo `AUDIO` take from a batched multi-take `AUDIO` output by index. |
| `MiniMaxH3AudioAudition` | MiniMax H3 Audio Audition | Renders an inline synced AV preview widget with 1-click take switching and loop controls, and outputs the selected stereo `AUDIO`. |

## Seed Behavior & Sampler Notes

- **`match_single_take_0`**: When enabled on `MiniMaxH3MultiTakeAudioNoise`, Take 0 shares the exact `video_seed` RNG stream of a standard 1-take run (so Take 0 stays fixed if only `audio_seed` changes, while Takes `1..N-1` vary). Turn `match_single_take_0` off to vary Take 0 with `audio_seed` as well.
- **Deterministic ODE vs. Stochastic Samplers**: ComfyUI passes a single per-step `seed` (`noise.seed`) to stochastic/ancestral/SDE samplers (`euler_ancestral`, `res_multistep_ancestral`, `er_sde`, `dpmpp_2m_sde`, etc.). With deterministic ODE samplers (`euler`, `uni_pc`, `res_multistep`, etc.) in `joint_av` mode, changing `audio_seed` keeps the video locked to `video_seed`; with stochastic samplers, use `reroll_audio_only` mode when you want the video strictly locked while changing `audio_seed`.

## Running Tests

From the `ComfyUI` root directory:

```bash
PYTHONPATH=. python custom_nodes/ComfyUI-Multi-Take-Audio/tests/test_multi_take_audio.py -v
```
