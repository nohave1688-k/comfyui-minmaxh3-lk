"""ComfyUI MiniMax H3 Long Video (LK) — segmented multi-shot audio-video
generation for the MiniMax H3 hybrid Ref2VA model.

Node roster:

* LKH3Composer — one-stop film composer: whole-film prompt, model
  selection, shot collection, and the empty-AV template output.
* LKH3Shot — one shot: duration, prompt, reference media, LoRA rows.
* LKH3ShotGroup — up to 3 shots in one node (shot 1 keeps full reference
  sockets; shots 2-3 are panel-edited and inherit shot 1's refs by default).
  Groups chain through group_in/group_out and feed the composer's
  分镜组链 input, lifting the 8-shot ceiling.
* LKH3ShotMatrix — whole-film shot matrix in one node: grid tiles + popup
  editor.  Mute = soft delete (1s empty stub keeps the shot's position —
  cache-safe and reversible); hard delete changes film identity and re-samples the whole film into a new bundle.
* LKH3SegmentGuider — first pass: owns the segmented loop (per-shot
  conditioning + LoRA, latent continuation) and emits its own SAMPLER/SIGMAS.
* LKH3RefineSegments — second pass: refines the upscaled whole-film latent
  one shot at a time (per-shot HD conditioning, internal refine schedule split
  base/coarse, first-pass audio kept verbatim).
* LKH3AVLearnedUpscale — checkpoint-driven dense latent resizer; the 3D
  forward runs per shot (temporal chunking with context heads), so the VRAM
  peak stays O(one shot) no matter how many shots the film has.
* LKH3AVDecode — decodes the packed AV latent to frames/audio (whole-film tensor path) or,
  for films whose output buffer exceeds LKH3_AV_TENSOR_LIMIT, streams the SAME single
  decode_temporal call into one MP4 via a write-through sink (RAM = one block).
* LKH3LoadFirstPass — loads the cached first-pass draft from the project bundle as a
  packed AV latent, so the refine arm can run without re-executing the draft sampler.
* LKH3DocImport — imports a formatted script document (md/txt/docx) into the
  shot matrix: blocks -> matrix rows, shell -> Composer film_prompt.  The node
  stays in the workflow as the ownership ledger: manual edits always win over
  re-imports, updates only touch doc-owned fields and never user media.

The plan socket type is LKH3_H3_SEGMENTS (v3.0.0; formerly
LANXI_H3_SEGMENTS — old saved workflows need that wire reconnected once).
"""

from __future__ import annotations

import logging

WEB_DIRECTORY = "./web"

from .gh import nodes as _gh_nodes
from .gh import long_video as _gh_long_video
from .gh import learned_upscale as _gh_learned_upscale
from .gh import sampling as _gh_sampling
from .gh import audio_ops as _gh_audio_ops
from .gh import prompt_optimizer as _gh_prompt_optimizer  # noqa: F401  (registers prompt-optimizer routes)
from .gh import bundle as _gh_bundle
from .gh import doc_import as _gh_doc_import

_gh_doc_import.register_doc_import_routes()

# aimdo×torch2.13 高危组合下的进程级经典装载翻转（见 gh/long_video.py 块注释）：
# 必须发生在任何模型装载之前——包导入时机正好。失败静默（三注入点还会兜底）。
try:
    _gh_long_video._maybe_disable_aimdo_streaming_global()
except Exception:
    pass

__version__ = "3.1.0"

NODE_CLASS_MAPPINGS = {
    "LKH3Shot": _gh_nodes.MiniMaxH3ShotGH,
    "LKH3ShotGroup": _gh_nodes.MiniMaxH3ShotGroupGH,
    "LKH3ShotMatrix": _gh_nodes.MiniMaxH3ShotMatrixGH,
    "LKH3AVLearnedUpscale": _gh_learned_upscale.MiniMaxH3AVLearnedUpscaleGH,
    "LKH3AVDecode": _gh_audio_ops.MiniMaxH3AVDecodeGH,
    "LKH3LoadFirstPass": _gh_long_video.LKH3LoadFirstPassGH,
    "LKH3SegmentGuider": _gh_long_video.MiniMaxH3SegmentGuiderGH,
    "LKH3RefineSegments": _gh_long_video.MiniMaxH3RefineSegmentsGH,
    "LKH3Composer": _gh_nodes.MiniMaxH3ComposerGH,
    "LKH3ShotRehash": _gh_nodes.MiniMaxH3ShotRehashGH,
    "LKH3DocImport": _gh_nodes.MiniMaxH3DocImportGH,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LKH3Shot": "MiniMaxH3 Shot (LK)",
    "LKH3ShotGroup": "MiniMaxH3 Shot Group (LK)",
    "LKH3ShotMatrix": "MiniMaxH3 Shot Matrix (LK)",
    "LKH3AVLearnedUpscale": "MiniMax-H3 AV Learned Upscale (LK)",
    "LKH3AVDecode": "MiniMax-H3 AV Decode & Save (LK)",
    "LKH3LoadFirstPass": "MiniMax-H3 First-Pass Relay (LK)",
    "LKH3SegmentGuider": "MiniMax-H3 Segment Guider (LK)",
    "LKH3RefineSegments": "MiniMax-H3 Segmented Refine (LK)",
    "LKH3Composer": "MiniMaxH3 Long-Video Composer (LK)",
    "LKH3ShotRehash": "MiniMaxH3 Per-Shot Reroll (LK)",
    "LKH3DocImport": "MiniMaxH3 Doc Import (LK)",
}

# LoRA list for the per-segment LoRA slots.  ``folder_paths`` is resolved at
# request time so extra_model_paths.yaml changes are picked up on refresh.
def _register_loras_route() -> None:
    try:
        from aiohttp import web
        import folder_paths
        from server import PromptServer

        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return

        @instance.routes.get("/lk/minimax_h3/loras")
        async def _list_loras(_request):
            try:
                names = list(folder_paths.get_filename_list("loras"))
            except Exception:
                names = []
            return web.json_response({"loras": names})
    except Exception:
        # API-only / CLI contexts: the panel simply falls back to its cache.
        pass


_register_loras_route()


# 项目束管理（2026-11-20）：列出/删除项目束。删除只认索引在案且带
# manifest 的目录（gh.bundle.delete_bundle），路径不跨 API 边界——前端
# 仅传 film_key，作字典键查找，无注入面。
def _register_bundle_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer

        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return

        @instance.routes.get("/lk/minimax_h3/bundles")
        async def _list_bundles(_request):
            try:
                return web.json_response({"bundles": _gh_bundle.list_bundles()})
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=500)

        @instance.routes.post("/lk/minimax_h3/bundles/delete")
        async def _delete_bundle(request):
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Request body is not JSON"}, status=400)
            keys = (body or {}).get("film_keys")
            if isinstance(keys, list):
                # 批量模式：逐键独立成败，聚合计数返回（恒 200，成败看字段）。
                return web.json_response(_gh_bundle.delete_bundles(keys))
            result = _gh_bundle.delete_bundle((body or {}).get("film_key"))
            return web.json_response(result, status=200 if result.get("deleted") else 400)
    except Exception:
        # API-only / CLI contexts: 面板按钮会拿到 404 并提示走删目录逃生舱。
        pass


_register_bundle_routes()

logging.basicConfig(level=logging.INFO)
logging.info(
    "[LKH3] LK 包 v%s 已加载: %d 个节点（Composer/Shot/ShotGroup/ShotMatrix/SegmentGuider/RefineSegments/"
    "AVLearnedUpscale/AVDecode/LoadFirstPass/ShotRehash/DocImport）",
    __version__, len(NODE_CLASS_MAPPINGS),
)

# 草稿审片 + aimdo 降级恢复在包加载期执行（S3）：编排节点先于 runner 装载模型——
# 恢复必须发生在任何模型装载之前才兑现「零失败起步」。
_gh_long_video._restore_aimdo_degradation()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
