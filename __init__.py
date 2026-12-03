"""ComfyUI-Multi-Take-Audio extension entrypoint."""

from comfy_api.latest import ComfyExtension

from .nodes import (
    MiniMaxH3AudioAudition,
    MiniMaxH3MultiTakeAudioConditioning,
    MiniMaxH3MultiTakeAudioNoise,
    MiniMaxH3MultiTakeAudioPatch,
    MiniMaxH3PrepareMultiTakeAudioLatent,
    MiniMaxH3SelectAudioTake,
    MiniMaxH3UnpackMultiTakeAudio,
)

WEB_DIRECTORY = "./web"


class MiniMaxH3MultiTakeAudioExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            MiniMaxH3MultiTakeAudioPatch,
            MiniMaxH3PrepareMultiTakeAudioLatent,
            MiniMaxH3MultiTakeAudioConditioning,
            MiniMaxH3MultiTakeAudioNoise,
            MiniMaxH3UnpackMultiTakeAudio,
            MiniMaxH3SelectAudioTake,
            MiniMaxH3AudioAudition,
        ]


async def comfy_entrypoint() -> MiniMaxH3MultiTakeAudioExtension:
    return MiniMaxH3MultiTakeAudioExtension()
