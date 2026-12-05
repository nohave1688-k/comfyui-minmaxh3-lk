from __future__ import annotations

import ast
import inspect
import logging
import math
import os
import weakref
from pathlib import Path

import torch

import node_helpers
from comfy.ldm.minimax.model import PackedLayout
from comfy.model_base import MiniMaxH3 as MiniMaxH3BaseModel

from .core import (
    CANVAS_MULTIPLE,
    FPS,
    align_frame_count_down,
    empty_av_latent,
    encode_audio_once,
    fit_audio_latent,
    nested_av_parts,
    replace_audio_latent,
    resize_image,
    sorted_autogrow_items,
    sorted_autogrow_values,
)
from .prompt_tags import media_map_json, pack_media_tag_ordinals, prepare_prompt


HYBRID_KEYFRAME_SENTINEL = "t8_keyframe_latent"
MAX_REFERENCE_IMAGE_PIXELS = 4 * 1024 * 1024
MIN_REFERENCE_VIDEO_PIXELS = 300_000
MAX_REFERENCE_VIDEO_PIXELS = 1_600_000
REFS_OVERWRITE = "refs_overwrite"
KEYFRAME_REF_CONCAT = "concat"


# Cross-pass conditioning-encode cache: pass 1 and the refine pass build the
# SAME shot conditioning twice (identical packed prompt and reference media —
# both passes load the same temp files and resize them with the same policy),
# and each encode runs the full Qwen3VL text encoder (~15-20s per shot with
# the load/unload dance).  Cache entries are keyed by the clip instance (via
# weakref, so a swapped CLIP can never hit a stale entry), the packed prompt,
# and content fingerprints of every tensor fed into tokenize.  Cached objects
# are safe to share: conditioning_set_values copies before attaching
# per-pass refs/keyframes.
_ENCODE_CACHE: dict[tuple, object] = {}
# 2026-11-19 速度审查：16 项装不下全片工作流（23 镜 × 一跑条件化/二跑预构建，
# 两跑画布尺寸不同 → 参考图指纹不同 → 键不同）——交替轮之间互相驱逐、跨轮
# 必 miss，接力二跑每轮白付全量 TE 条件化（实测 149s/23 镜）。48 = 23×2 跑
# + 余量；代价是缓存条目的 RAM 占用（每条几十 MB 量级），LK_ENCODE_CACHE=0
# 仍可整体关闭。
_ENCODE_CACHE_MAX = 48


class _StopDebugPNG(Exception):
    """诊断存证的控制流信号：统计已记录、PNG 不落盘，不算失败。"""


def _tensor_fingerprint(tensor) -> tuple:
    # Sum ON the tensor's own device: .item() syncs a scalar, so there is no
    # reason to copy multi-GB video-ref tensors across the bus just to hash
    # them.  Low dtypes are upcast first so the sum does not saturate.
    t = tensor.detach()
    if t.dtype in (torch.float16, torch.bfloat16):
        t = t.float()
    return (tuple(t.shape), str(t.dtype), float(t.sum().item()))


def _encode_fingerprint(packed_prompt, branch, ref_items, keyframe_images):
    parts = [
        packed_prompt,
        branch,
        tuple(
            (
                item.get("type"),
                _tensor_fingerprint(item["data"]) if "data" in item else None,
                str(item.get("timestamps")),
            )
            for item in (ref_items or [])
        ),
        tuple(_tensor_fingerprint(image) for image in (keyframe_images or ())),
    ]
    return tuple(parts)


def _cached_conditioning_encode(clip, tokens, cache_key):
    # A/B 已结案（2026-11-18）：闪烁根因 = 画布采样配置（6→4 步），与编码缓存
    # 无关——恢复缓存为默认开启。每镜条件构建可命中 16 项 FIFO 缓存跳过
    # 25GB TE 的逐镜 staging（实测每镜 4-19s 的条件构建大头）。
    # LK_ENCODE_CACHE=0 可显式关闭（诊断用）。
    import os
    if os.environ.get("LK_ENCODE_CACHE") == "0":
        logging.info("[LKH3] encode cache bypassed via LK_ENCODE_CACHE=0 — this shot fully re-encodes")
        return clip.encode_from_tokens_scheduled(tokens)
    clip_ref = weakref.ref(clip)
    key = (clip_ref, cache_key)
    cached = _ENCODE_CACHE.get(key)
    if cached is not None:
        logging.info("[LKH3] conditioning encode cache hit — skipping the text-encoder forward")
        return cached
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if len(_ENCODE_CACHE) >= _ENCODE_CACHE_MAX:
        # Evict dead-clip entries first, then the oldest entry.
        for stale in [k for k in _ENCODE_CACHE if k[0]() is None]:
            _ENCODE_CACHE.pop(stale, None)
        while len(_ENCODE_CACHE) >= _ENCODE_CACHE_MAX:
            _ENCODE_CACHE.pop(next(iter(_ENCODE_CACHE)))
    _ENCODE_CACHE[key] = conditioning
    return conditioning


def _const_str(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Index):
        return _const_str(node.value)
    return None


def _is_payload_cond_video_latents(target) -> bool:
    return (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id == "payload"
        and _const_str(target.slice) == "cond_video_latents"
    )


def _listcomp_iter_name(node):
    if not isinstance(node, ast.ListComp) or not node.generators:
        return None
    iterator = node.generators[0].iter
    return iterator.id if isinstance(iterator, ast.Name) else None


def extra_conds_source_from_file(path) -> str:
    text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "MiniMaxH3":
            continue
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "extra_conds":
                segment = ast.get_source_segment(text, item)
                if segment:
                    return segment
    raise RuntimeError(f"MiniMaxH3.extra_conds was not found in {path}")


def classify_cond_video_latents_policy(source: str) -> str:
    """Classify how MiniMaxH3.extra_conds fills cond_video_latents when both keyframes and refs exist."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "unknown"

    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(_is_payload_cond_video_latents(target) for target in node.targets)
    ]
    assignments.sort(key=lambda node: (getattr(node, "lineno", 0), getattr(node, "col_offset", 0)))

    last_policy = "unknown"
    for node in assignments:
        value = node.value
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            last_policy = KEYFRAME_REF_CONCAT
            continue
        iter_name = _listcomp_iter_name(value)
        if iter_name == "refs":
            last_policy = REFS_OVERWRITE
        elif iter_name in {"keyframes", "kf", "keyframe"}:
            last_policy = "keyframes_only"
        elif isinstance(value, ast.Name) and value.id in {"refs", "ref_latents"}:
            last_policy = REFS_OVERWRITE
    return last_policy


def _live_extra_conds_source() -> str | None:
    try:
        return inspect.getsource(inspect.unwrap(MiniMaxH3BaseModel.extra_conds))
    except (OSError, TypeError):
        return None


def _installed_extra_conds_source() -> str | None:
    try:
        import comfy.model_base as model_base
    except Exception:
        return None
    try:
        return extra_conds_source_from_file(inspect.getfile(model_base))
    except Exception:
        return None


def _assert_sentinel_is_ignored_by_packed_layout() -> None:
    keyframe = {"resolved_frame_index": 0, "latent": torch.zeros(1)}
    baseline = PackedLayout(1, 2, 2, 2, 1, keyframes=[keyframe], frame_count=5)
    hybrid = PackedLayout(
        1,
        2,
        2,
        2,
        1,
        keyframes=[keyframe],
        refs=[{"kind": HYBRID_KEYFRAME_SENTINEL, "latent": torch.zeros(1)}],
        frame_count=5,
    )
    if baseline.segments != hybrid.segments or baseline.seq_len != hybrid.seq_len:
        raise RuntimeError(
            "This ComfyUI build changed MiniMax H3 PackedLayout reference handling; "
            "the T8 exact-keyframe + reference compatibility path is disabled to prevent corrupt conditioning."
        )


def assert_hybrid_layout_contract() -> str:
    """Return the live Hybrid packing policy, or fail if it cannot be used safely.

    RH / current ComfyUI still overwrites keyframe cond latents with the ref latent
    list when both payloads are present. The T8 sentinel then restores keyframe
    tensors in that list while PackedLayout ignores the unknown ref kind.

    The check is semantic (AST of extra_conds), not a brittle source substring, so
    formatting or comments in ComfyUI no longer disable Hybrid.
    """
    sources = [src for src in (_live_extra_conds_source(), _installed_extra_conds_source()) if src]
    policy = "unknown"
    for source in sources:
        policy = classify_cond_video_latents_policy(source)
        if policy != "unknown":
            break

    if policy == REFS_OVERWRITE:
        _assert_sentinel_is_ignored_by_packed_layout()
        return REFS_OVERWRITE
    if policy == KEYFRAME_REF_CONCAT:
        return KEYFRAME_REF_CONCAT
    raise RuntimeError(
        "This ComfyUI build changed MiniMax H3 ref/keyframe latent assembly; "
        "the T8 Hybrid path is disabled until its ordering can be revalidated."
    )


def resolve_task_type(task_type: str, first_frame, last_frame, has_refs: bool) -> str:
    first = first_frame is not None
    last = last_frame is not None
    requested = (task_type or "auto").lower()
    if requested == "auto":
        if has_refs and (first or last):
            return "hybrid"
        if has_refs:
            return "ref2va"
        if first and last:
            return "fl2va"
        if first:
            return "i2va"
        if last:
            return "l2va"
        return "t2va"

    requirements = {
        "t2va": (False, False, False),
        "i2va": (True, False, False),
        "fl2va": (True, True, False),
        "l2va": (False, True, False),
        "ref2va": (False, False, True),
        "hybrid": (None, None, True),
    }
    if requested not in requirements:
        raise ValueError(f"Unknown MiniMax H3 task type: {task_type}")
    need_first, need_last, need_refs = requirements[requested]
    if need_first is not None and first != need_first:
        raise ValueError(f"{requested.upper()} first_frame connection does not match the selected task")
    if need_last is not None and last != need_last:
        raise ValueError(f"{requested.upper()} last_frame connection does not match the selected task")
    if need_refs and not has_refs:
        raise ValueError(f"{requested.upper()} requires at least one reference media input")
    if requested == "hybrid" and not (first or last):
        raise ValueError("HYBRID requires first_frame and/or last_frame")
    if requested not in {"ref2va", "hybrid"} and has_refs:
        raise ValueError(f"{requested.upper()} cannot include reference media; use Auto or Hybrid")
    return requested


REFERENCE_SIZE_SCALES = {"match": 1.0, "1.2x": 1.2, "1.5x": 1.5, "2x": 2.0}


def _reference_pixel_budget(width: int, height: int, mode: str, *, video: bool) -> int:
    maximum = MAX_REFERENCE_VIDEO_PIXELS if video else MAX_REFERENCE_IMAGE_PIXELS
    if mode == "max":
        return maximum
    desired = width * height * REFERENCE_SIZE_SCALES.get(mode, 1.0)
    if video:
        desired = max(MIN_REFERENCE_VIDEO_PIXELS, desired)
    return min(maximum, round(desired))


def _resize_reference_media(media, desired_pixels: int):
    h, w = int(media.shape[1]), int(media.shape[2])
    source_pixels = w * h
    # Reference media is never enlarged. When it is already below the chosen
    # budget, retain its pixel scale and only crop the sub-32 edge remainder.
    scale = min(1.0, math.sqrt(desired_pixels / source_pixels))
    scaled_width = max(CANVAS_MULTIPLE, round(w * scale))
    scaled_height = max(CANVAS_MULTIPLE, round(h * scale))
    target_width = max(CANVAS_MULTIPLE, math.floor(scaled_width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    target_height = max(CANVAS_MULTIPLE, math.floor(scaled_height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    resized = resize_image(media, scaled_width, scaled_height)
    left = max(0, (scaled_width - target_width) // 2)
    top = max(0, (scaled_height - target_height) // 2)
    return resized[:, top:top + target_height, left:left + target_width], target_width, target_height


def _resize_reference_image(image, width: int, height: int, ref_image_size: str):
    budget = _reference_pixel_budget(width, height, ref_image_size, video=False)
    return _resize_reference_media(image[:1], budget)


def _resize_reference_video(frames, width: int, height: int, ref_image_size: str):
    budget = _reference_pixel_budget(width, height, ref_image_size, video=True)
    return _resize_reference_media(frames, budget)


def _encode_reference_audio(audio_vae, audio: dict):
    latent = encode_audio_once(audio_vae, audio)
    return latent, int(latent.shape[-1])


def build_conditioning(
    clip,
    video_vae,
    audio_vae,
    prompt: str,
    width: int,
    height: int,
    length: int,
    task_type: str = "auto",
    audio_mode: str = "lock_source",
    audio_denoise_strength: float = 0.0,
    add_source_as_reference: bool = True,
    strict_prompt_tags: bool = True,
    ref_image_size: str = "match",
    drive_audio=None,
    final_audio=None,
    first_frame=None,
    last_frame=None,
    ref_images=None,
    ref_videos=None,
    ref_video_audios=None,
    ref_audios=None,
):
    if width % 32 or height % 32:
        raise ValueError("MiniMax H3 width and height must be divisible by 32")
    if not 0.0 <= audio_denoise_strength <= 1.0:
        raise ValueError("audio_denoise_strength must be between 0 and 1")

    ref_image_entries = sorted_autogrow_items(ref_images)
    ref_image_values = [value for _, value in ref_image_entries]
    ref_video_entries = sorted_autogrow_items(ref_videos)
    ref_video_values = [value for _, value in ref_video_entries]
    ref_audio_values = sorted_autogrow_values(ref_audios)
    ref_video_audio_by_ordinal = dict(sorted_autogrow_items(ref_video_audios))
    if len(ref_image_values) > 9 or len(ref_video_values) > 3 or len(ref_audio_values) > 3:
        raise ValueError("MiniMax H3 reference limits are 9 pictures, 3 videos, and 3 standalone audios")
    video_ordinals = {ordinal for ordinal, _ in ref_video_entries}
    orphan_soundtracks = sorted(set(ref_video_audio_by_ordinal) - video_ordinals)
    if orphan_soundtracks:
        raise ValueError(
            "Reference-video soundtrack(s) have no same-numbered video: "
            + ", ".join(map(str, orphan_soundtracks))
        )

    mode = audio_mode.lower()
    if mode not in {"native", "reference_only", "lock_source", "remix_source"}:
        raise ValueError(f"Unknown audio mode: {audio_mode}")
    if mode != "native" and drive_audio is None:
        raise ValueError(f"Audio mode {audio_mode} requires drive_audio")
    if drive_audio is None and add_source_as_reference:
        add_source_as_reference = False

    latent, frame_count = empty_av_latent(width, height, length)
    latent["gh_h3_audio_mode"] = mode
    _, template_audio = nested_av_parts(latent)

    keyframes = []
    keyframe_images = []
    picture_labels: list[str] = []
    if first_frame is not None:
        image = resize_image(first_frame[:1], width, height, "center")
        keyframe_images.append(image)
        picture_labels.append("first_frame (exact frame 0)")
        keyframes.append({
            "resolved_frame_index": 0,
            "latent": video_vae.encode(image),
            # Keep the pre-encode image/VAE so a later second-pass upscale can
            # re-encode at the new target resolution instead of interpolating
            # an already downsampled latent.
            "source_image": first_frame[:1].detach().cpu(),
            "video_vae": video_vae,
        })
    if last_frame is not None:
        image = resize_image(last_frame[:1], width, height, "center")
        keyframe_images.append(image)
        picture_labels.append(f"last_frame (exact frame {frame_count - 1})")
        keyframes.append({
            "resolved_frame_index": frame_count - 1,
            "latent": video_vae.encode(image),
            "source_image": last_frame[:1].detach().cpu(),
            "video_vae": video_vae,
        })

    real_ref_items: list[dict] = []
    real_ref_blocks: list[dict] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    # Tag ordinals are dense: video_1 is always <Video 1>, video_2 is always
    # <Video 2>, in uploaded reference video order.
    video_tag_ordinals: list[int] = []

    for image_ordinal, image in ref_image_entries:
        resized, ref_width, ref_height = _resize_reference_image(image, width, height, ref_image_size)
        encoded = video_vae.encode(resized)
        if logging.getLogger().isEnabledFor(logging.INFO):
            # Reference-adherence forensics, fully self-logging: every encode
            # appends to user/LK_debug/refdbg.jsonl and drops a timestamped PNG
            # of the EXACT image fed to the VAE.  Cross-run comparison (same
            # shot, consecutive queues) is then read straight from the files.
            #
            # 法证存证默认关（LK_DEBUG=1 打开）：闸门放在一切统计/落盘之前，
            # 关闭态零开销（_StopDebugPNG 哨兵被 except 静默吞掉）。
            try:
                # 闸门必须是 try 的第一条语句：哨兵靠 except 静默吞掉——放在
                # try 外会直接炸掉整个 build_conditioning（LK_DEBUG 未设即崩）。
                if os.environ.get("LK_DEBUG") != "1":
                    raise _StopDebugPNG()
                import io as _io
                import json as _json
                import time as _time

                with torch.no_grad():
                    _e = encoded.detach().float()
                    _r = resized.detach()[0].clamp(0, 1).mul(255).round().to(torch.uint8).cpu()
                from PIL import Image as _PILImage
                import folder_paths as _folder_paths

                _stamp = _time.strftime("%Y%m%d_%H%M%S")
                _dbgdir = os.path.join(_folder_paths.get_user_directory(), "LK_debug")
                os.makedirs(_dbgdir, exist_ok=True)
                _png = os.path.join(_dbgdir, f"refdbg_{_stamp}_ord{image_ordinal}.png")
                _PILImage.fromarray(_r.numpy()).save(_png, format="PNG")
                _entry = {
                    "ts": _stamp,
                    "ordinal": image_ordinal,
                    "w": int(ref_width),
                    "h": int(ref_height),
                    "shape": list(_e.shape),
                    "std": round(float(_e.std()), 6),
                    "mean": round(float(_e.mean()), 6),
                    "vae": type(video_vae).__name__,
                    "png": _png,
                }
                with open(os.path.join(_dbgdir, "refdbg.jsonl"), "a", encoding="utf-8") as _fh:
                    _fh.write(_json.dumps(_entry, ensure_ascii=False) + "\n")
                logging.info(
                    "[LKH3] 参考图%d VAE编码: 喂入=%dx%d 潜空间%s std=%.4f mean=%.4f | 存证=%s",
                    image_ordinal, ref_width, ref_height, tuple(_e.shape),
                    float(_e.std()), float(_e.mean()), _png,
                )
            except _StopDebugPNG:
                pass
            except Exception as _dbg_err:
                logging.info("[LKH3] reference image %d VAE-encode diagnostics failed: %s", image_ordinal, _dbg_err)
        real_ref_items.append({"type": "image", "data": resized})
        real_ref_blocks.append(
            {
                "kind": "image",
                "latent_h": ref_height // 16,
                "latent_w": ref_width // 16,
                "latent": encoded,
            }
        )
        picture_labels.append(f"ref_image_{image_ordinal}")
        if logging.getLogger().isEnabledFor(logging.INFO) and image_ordinal == ref_image_entries[0][0]:
            # Decode the PACKED reference latent back through the video VAE:
            # if this round-trip shows the person, the conditioning content is
            # proven good end-to-end and any downstream resemblance loss is a
            # sampling-side problem, not a conditioning-side one.
            try:
                import time as _time

                # 闸门置顶：关闭态连回解码都不跑（一次 VAE decode 不便宜）。
                if os.environ.get("LK_DEBUG") != "1":
                    raise _StopDebugPNG
                with torch.no_grad():
                    _back = video_vae.decode(encoded)
                    if _back.ndim == 5:  # [B, C, T, H, W] -> [B, C, H, W]（切掉时间维，保留 RGB 通道）
                        _back = _back[:, :, 0]
                    _back_img = _back[0].clamp(0, 1).mul(255).round().to(torch.uint8).cpu()
                    _e = encoded.detach().float()
                # 打包 AV 潜空间走视频 VAE 回解码时通道数可能不是 RGB——
                # 形状不符就只记统计，不落 PNG（否则 PIL 每镜报一次错）。
                _frame = _back_img.permute(1, 2, 0).numpy()
                if _frame.ndim != 3 or _frame.shape[2] not in (1, 3):
                    logging.info(
                        "[LKH3] 参考潜空间回解码: 潜空间%s std=%.4f mean=%.4f"
                        "（解码形状%s 不符，跳过PNG存证）",
                        tuple(_e.shape), float(_e.std()), float(_e.mean()),
                        tuple(_frame.shape),
                    )
                    raise _StopDebugPNG
                from PIL import Image as _PILImage
                import folder_paths as _folder_paths

                _dbgdir = os.path.join(_folder_paths.get_user_directory(), "LK_debug")
                os.makedirs(_dbgdir, exist_ok=True)
                _png = os.path.join(
                    _dbgdir, f"reflatent_{_time.strftime('%Y%m%d_%H%M%S')}_ord{image_ordinal}.png"
                )
                _PILImage.fromarray(_frame).save(_png, format="PNG")
                logging.info(
                    "[LKH3] 参考潜空间回解码: 潜空间%s std=%.4f mean=%.4f | 存证=%s",
                    tuple(_e.shape), float(_e.std()), float(_e.mean()), _png,
                )
            except _StopDebugPNG:
                pass
            except Exception as _dbg_err:
                logging.info("[LKH3] reference latent re-decode diagnostics failed: %s", _dbg_err)

    for index, (video_ordinal, frames) in enumerate(ref_video_entries, 1):
        if frames.ndim != 4 or frames.shape[0] < 5:
            raise ValueError(f"ref_video_{index} must contain at least 5 IMAGE frames")
        frames, canvas_width, canvas_height = _resize_reference_video(
            frames, width, height, ref_image_size
        )
        # Match the official H3 behavior: clip references that exceed the
        # generated-video window, but never extend a short reference by
        # repeating its final frame.
        frames = frames[:frame_count]
        aligned_count = align_frame_count_down(int(frames.shape[0]))
        if aligned_count < 5:
            raise ValueError(f"ref_video_{index} is too short after 17n+5 alignment")
        frames = frames[:aligned_count]
        encoded_video = video_vae.encode(frames)

        soundtrack = ref_video_audio_by_ordinal.get(video_ordinal)
        encoded_soundtrack, soundtrack_t = None, 0
        if soundtrack is not None:
            encoded_soundtrack, soundtrack_t = _encode_reference_audio(audio_vae, soundtrack)
            real_ref_items.append({"type": "audio"})
            audio_labels.append(f"ref_video_audio_{video_ordinal}")
        sample_indices = list(range(0, frames.shape[0], FPS // 2))
        real_ref_items.append(
            {
                "type": "video",
                "data": frames[sample_indices],
                "timestamps": [sample_index / FPS for sample_index in sample_indices],
            }
        )
        real_ref_blocks.append(
            {
                "kind": "video_audio" if soundtrack_t else "video",
                "latent_t": int(encoded_video.shape[2]),
                "latent_h": canvas_height // 16,
                "latent_w": canvas_width // 16,
                "ref_audio_t": soundtrack_t,
                "latent": encoded_video,
                "audio_latent": encoded_soundtrack,
            }
        )
        video_labels.append(f"ref_video_{video_ordinal}")
        video_tag_ordinals.append(index)

    encoded_source = None
    if drive_audio is not None:
        encoded_source = fit_audio_latent(encode_audio_once(audio_vae, drive_audio), template_audio)
        existing_reference_audio = any(
            drive_audio is candidate
            for candidate in list(ref_video_audio_by_ordinal.values()) + ref_audio_values
        )
        if add_source_as_reference and not existing_reference_audio:
            real_ref_items.append({"type": "audio"})
            real_ref_blocks.append(
                {
                    "kind": "audio",
                    "ref_audio_t": int(encoded_source.shape[-1]),
                    "audio_latent": encoded_source,
                }
            )
    for index, audio in enumerate(ref_audio_values, 1):
        encoded_audio, audio_t = _encode_reference_audio(audio_vae, audio)
        real_ref_items.append({"type": "audio"})
        real_ref_blocks.append({"kind": "audio", "ref_audio_t": audio_t, "audio_latent": encoded_audio})
        audio_labels.append(f"ref_audio_{index}")

    has_refs = bool(real_ref_blocks)
    resolved_task = resolve_task_type(task_type, first_frame, last_frame, has_refs)
    counts = {"pictures": len(picture_labels), "videos": len(video_labels), "audios": len(audio_labels)}
    picture_ordinals = {
        *range(1, len(keyframe_images) + 1),
        *(ordinal + len(keyframe_images) for ordinal, _ in ref_image_entries),
    }
    video_ordinals_for_prompt = set(video_tag_ordinals)
    audio_ordinals_for_prompt = set(range(1, len(audio_labels) + 1))
    if not keyframe_images:
        picture_ordinals = {ordinal for ordinal, _ in ref_image_entries}
    if not video_tag_ordinals:
        video_ordinals_for_prompt = set()
    conditioned_prompt, prompt_warnings = prepare_prompt(
        prompt,
        counts,
        strict=strict_prompt_tags,
        task_type=resolved_task,
        valid_ordinals={
            "picture": picture_ordinals,
            "video": video_ordinals_for_prompt,
            "audio": audio_ordinals_for_prompt,
        },
    )
    packed_prompt = pack_media_tag_ordinals(
        conditioned_prompt,
        {
            "picture": {
                ordinal: packed
                for packed, ordinal in enumerate(sorted(picture_ordinals), 1)
            },
            "video": {
                ordinal: packed
                for packed, ordinal in enumerate(sorted(video_ordinals_for_prompt), 1)
            },
            "audio": {
                ordinal: packed
                for packed, ordinal in enumerate(sorted(audio_ordinals_for_prompt), 1)
            },
        },
    )
    if keyframes and real_ref_blocks:
        hybrid_policy = assert_hybrid_layout_contract()
        ref_items = [{"type": "image", "data": image} for image in keyframe_images] + real_ref_items
        if hybrid_policy == REFS_OVERWRITE:
            refs = [
                {"kind": HYBRID_KEYFRAME_SENTINEL, "latent": keyframe["latent"]}
                for keyframe in keyframes
            ] + real_ref_blocks
        else:
            refs = real_ref_blocks
        tokens = clip.tokenize(packed_prompt, minimax_ref_items=ref_items)
        encode_key = _encode_fingerprint(packed_prompt, "hybrid", ref_items, ())
    elif real_ref_blocks:
        refs = real_ref_blocks
        tokens = clip.tokenize(packed_prompt, minimax_ref_items=real_ref_items)
        encode_key = _encode_fingerprint(packed_prompt, "refs", real_ref_items, ())
    else:
        refs = []
        tokens = clip.tokenize(packed_prompt, images=keyframe_images)
        encode_key = _encode_fingerprint(packed_prompt, "keyframes", (), keyframe_images)

    conditioning = _cached_conditioning_encode(clip, tokens, encode_key)
    values = {}
    if keyframes:
        values.update({"minimax_keyframes": keyframes, "minimax_frame_count": frame_count})
    if refs:
        values["minimax_refs"] = refs
    if values:
        conditioning = node_helpers.conditioning_set_values(conditioning, values)

    if mode == "lock_source":
        latent = replace_audio_latent(latent, encoded_source, 0.0)
    elif mode == "remix_source":
        latent = replace_audio_latent(latent, encoded_source, audio_denoise_strength)

    picture_map = {
        **{index: label for index, label in enumerate(picture_labels[:len(keyframe_images)], 1)},
        **{
            ordinal + len(keyframe_images): f"ref_image_{ordinal}"
            for ordinal, _ in ref_image_entries
        },
    }
    video_map = {
        tag_ordinal: label for tag_ordinal, label in zip(video_tag_ordinals, video_labels)
    }
    media_map = media_map_json(picture_map, video_map, audio_labels)
    report_lines = [
        f"task={resolved_task}",
        f"audio_mode={mode}",
        f"frames={frame_count} ({frame_count / FPS:.3f}s at 24fps)",
        f"pictures={len(picture_labels)}, videos={len(video_labels)}, audios={len(audio_labels)}",
    ]
    report_lines.extend(f"warning: {warning}" for warning in prompt_warnings)
    output_audio = final_audio if final_audio is not None else drive_audio
    return conditioning, latent, output_audio, conditioned_prompt, media_map, "\n".join(report_lines)
