"""Shared spatial-upscale helpers for the packed MiniMax H3 AV latent (HD
second pass).

The interpolation node (``LKH3AVUpscale``) was removed in v2.0.1 — the
checkpoint-driven ``LKH3AVLearnedUpscale`` is the pack's single upscale path.
What remains here are the pieces the learned upscaler still needs: the
frame-local chunk interpolation used to resize the packed video mask
(``_upscale_video_chunk``).
"""

from __future__ import annotations

import comfy.utils


def _upscale_video_chunk(chunk, width: int, height: int, upscale_method: str):
    # common_upscale reshapes 5D input internally (extra dims move to batch)
    # and restores the shape, so the packed video latent goes in as-is.
    if (height, width) == tuple(chunk.shape[-2:]):
        return chunk
    return comfy.utils.common_upscale(
        chunk.contiguous(), width, height, upscale_method, "disabled"
    )
