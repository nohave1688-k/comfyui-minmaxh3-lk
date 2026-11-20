"""Long-video multi-segment continuation for the unified MiniMax H3 node.

The integrated node owns the segment table (UI) and emits a lightweight
``LK_H3_SEGMENTS`` plan.  `run_long_video` walks the selected
range, rebuilds that segment's conditioning, carries the previous segment's
latent tail into the next segment's head (``_carry_latent``), applies the
segment's LoRAs, samples with the dual clock, decodes, trims the overlap and
concatenates the result.  It also emits the whole-video packed AV latent
(``av_latent``) with ``lk_layout`` metadata.

Feeding the packed AV latent (via ``LKH3AVLearnedUpscale``) into downstream chains
switches the same loop into the HD second pass: per-segment slices are
re-sampled from a truncated sigma schedule instead of being generated fresh.

Only ``MODEL`` is patched per segment; CLIP stays untouched (the UI only exposes
a model strength for each LoRA slot), so prompts keep encoding with the base
text encoder.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time

import folder_paths
import nodes as comfy_nodes
import torch
from comfy_api.latest import io
import comfy.model_prefetch

import comfy.nested_tensor
import comfy.samplers
import comfy.utils

from .conditioning import build_conditioning
from .core import (
    CARRY_AUDIO_STEPS,
    CARRY_TOKENS,
    RUNTIME_TYPE,
    VramLedger,
    empty_av_latent,
    nested_av_parts,
    runtime_parts,
)
from . import bundle as bundle_mod
from .sampling import (
    DEFAULT_SAMPLER_NAME,
    DEFAULT_SCHEDULER_NAME,
    SAMPLER_OPTIONS,
    SCHEDULER_OPTIONS,
    _make_sampling,
    _pixel_frames_from_latent_t,
    _scheduler_sigmas,
    setup_dual_clock_sampling_gh,
    shift_sigma,
    time_shift_sigma,
)

MAX_SEGMENTS = 8
MAX_IMAGES = 6
MAX_VIDEOS = 2
MAX_AUDIOS = 3
MAX_LORAS = 4
MIN_DURATION = 2
MAX_DURATION = 30
DEFAULT_DURATION = 5
MIN_OVERLAP = 0
MAX_OVERLAP = 20
DEFAULT_OVERLAP = 20
# Latent continuation (the 'latent_continue' toggle): carry the previous
# segment's last 7 latent tokens (22 pixel frames on H3's 17n+5 grid) as
# the next segment's first tokens, held at sigma 0 via noise_mask=0.
CARRY_FRAMES = 22  # CARRY_TOKENS/CARRY_AUDIO_STEPS 从 .core 导入（单一事实来源）

# 权重预取子系统（aimdo host_buffer / malloc graph）的瞬时失败标记：这类错误
# 重跑即好（文件锁/IO 抖动/编译状态损坏），逐镜清理后重试即可自愈——
# 无人值守挂机的核心保障。非此类错误照常上抛。
_TRANSIENT_PREFETCH_MARKERS = (
    "hostbuf_file_reader_read failed",
    "aimdo memory compile error",
    "malloc_graph_abort",
    "hostbuf_file_reader_prepare",
)


def _is_transient_prefetch_error(exc: BaseException) -> bool:
    text = str(exc)
    return any(marker in text for marker in _TRANSIENT_PREFETCH_MARKERS)


_AIMDO_DEGRADED = False


def _degrade_aimdo_malloc_graph() -> None:
    """aimdo malloc graph 编译反复失败时的精准降级（2026-11-20 用户实测：
    干净重启后确定性复现——非碎片化，是该编译器对特定装载序列的 bug）。

    **只断 malloc graph 编译（disable_comfy_compiler），不动 aimdo_enabled**
    ——aimdo_enabled 是 DynamicVRAM 装载策略的总开关（memory_management/
    model_patcher/ops 多处消费），禁它会回退 legacy 装载、复发旧日精修 OOM。
    malloc graph 只是「CUDA malloc 序列编译缓存」，失去它仅装载稍慢；
    本工作流多日实测它的编译/abort 失败是队列死亡的第一大来源，收益远
    低于代价。进程级持久，重启 ComfyUI 可恢复。
    """
    global _AIMDO_DEGRADED
    if _AIMDO_DEGRADED:
        return
    _AIMDO_DEGRADED = True
    try:
        import comfy.cli_args as _cli
        _cli.args.disable_comfy_compiler = True
    except Exception:
        pass
    logging.warning(
        "[LKH3] comfy_aimdo 的 malloc graph 编译在本工作流反复失败（该子系统 "
        "bug，非本包问题）——已禁用 malloc graph 编译：模型装载回退普通 malloc "
        "路径，速度略降但不再触发 aimdo 编译/abort 错误。进程级持久，重启可恢复。"
    )
# Shared with the lanxi pack on purpose: the storyboard node's plan must stay
# connectable to BOTH packs' long-video samplers (and the lanxi studio's plan
# to ours), so the socket type keeps the original LANXI id.
SEGMENT_TYPE = "LANXI_H3_SEGMENTS"


def _clamp_int(value, default, low, high):
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = int(default)
    return max(int(low), min(int(high), number))


def _clamp_float(value, default, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(default)
    if not math.isfinite(number):
        number = float(default)
    return max(float(low), min(float(high), number))


def _finite_clamp(value, default, low, high):
    """Coerce a widget value to a finite float in [low, high], falling back to
    default for NaN/garbage.  Stale canvases from schema changes can hand
    this node misaligned widget values (e.g. a filename landing in a float
    slot); a NaN here poisons denoise masks and schedules downstream."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float(default)
    if not math.isfinite(v):
        logging.warning("[LKH3] 非有限数值输入(%r)已回退为默认值 %s", value, default)
        v = float(default)
    return max(float(low), min(float(high), v))


def _media():
    """Resolve shared media helpers lazily (``nodes.py`` imports this module)."""
    from . import nodes as gh_nodes
    return gh_nodes


def _clean_name(value) -> str:
    return str(value or "").strip().replace("\\", "/")


def _normalize_segment(raw, index):
    raw = raw if isinstance(raw, dict) else {}
    images = []
    for item in raw.get("images") or []:
        name = _clean_name(item)
        if name and name not in images and len(images) < MAX_IMAGES:
            images.append(name)
    videos = []
    for item in raw.get("videos") or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name"))
        if name and len(videos) < MAX_VIDEOS:
            videos.append({"name": name, "muted": bool(item.get("muted"))})
    audios = []
    for item in raw.get("audios") or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name"))
        if not name or len(audios) >= MAX_AUDIOS:
            continue
        try:
            start = max(0.0, float(item.get("trimStart", 0) or 0))
        except (TypeError, ValueError):
            start = 0.0
        try:
            raw_end = item.get("trimEnd")
            end = float(raw_end) if raw_end is not None else None
        except (TypeError, ValueError):
            end = None
        audios.append({
            "name": name,
            "trimStart": start,
            "trimEnd": end if end is not None and end > start else None,
        })
    loras = []
    for item in raw.get("loras") or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name"))
        if not name or name in ("(none)", "None"):
            continue
        strength = _clamp_float(item.get("strength_model", item.get("strength", 1.0)), 1.0, -10.0, 10.0)
        if len(loras) < MAX_LORAS:
            loras.append({"name": name, "strength_model": strength})
    per_shot_audio = str(raw.get("audio_mode") or "").strip().lower()
    if per_shot_audio not in ("lock_source", "reference_only", "native"):
        per_shot_audio = ""  # empty = follow the composer's global audio mode
    return {
        "index": index,
        "duration": _clamp_int(raw.get("duration", DEFAULT_DURATION), DEFAULT_DURATION, MIN_DURATION, MAX_DURATION),
        "prompt": str(raw.get("prompt") or ""),
        "first_frame": _clean_name(raw.get("first_frame")),
        "last_frame": _clean_name(raw.get("last_frame")),
        "images": images,
        "videos": videos,
        "audios": audios,
        "loras": loras,
        "audio_mode": per_shot_audio,
    }


def parse_segments(segments_json) -> dict:
    """Validate the panel's segment config into a plain plan dictionary."""
    data = segments_json
    if isinstance(data, str):
        try:
            data = json.loads(data) if data.strip() else {}
        except (TypeError, ValueError):
            data = {}
    if not isinstance(data, dict):
        data = {}
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raw_segments = [{}]
    segments = [
        _normalize_segment(raw, index)
        for index, raw in enumerate(raw_segments[:MAX_SEGMENTS])
    ]
    count = len(segments)
    raw_range = data.get("range") if isinstance(data.get("range"), dict) else {}
    start = _clamp_int(raw_range.get("start", 1), 1, 1, count)
    end = _clamp_int(raw_range.get("end", count), count, 1, count)
    if start > end:
        start, end = end, start
    overlap = _clamp_int(data.get("overlap_frames", DEFAULT_OVERLAP), DEFAULT_OVERLAP, MIN_OVERLAP, MAX_OVERLAP)
    return {
        "version": 1,
        "segments": segments,
        "count": count,
        "range": {"start": start, "end": end},
        "overlap_frames": overlap,
        "latent_continue": bool(data.get("latent_continue", True)),
        "carry_source": str(data.get("carry_source", "chained")),
    }




def _segment_source_size(segment):
    """Best-effort aspect source for the adaptive canvas."""
    loader = _media()._load_image_file
    if segment.get("first_frame"):
        image = loader(segment["first_frame"])
        if image is not None:
            return int(image.shape[2]), int(image.shape[1])
    for name in segment.get("images") or []:
        image = loader(name)
        if image is not None:
            return int(image.shape[2]), int(image.shape[1])
    return None, None


def _video_soundtrack(frames, soundtrack, muted, duration_seconds):
    if soundtrack is None or muted:
        return None
    from .core import align_frame_count_down
    reference_duration = align_frame_count_down(int(frames.shape[0])) / 24.0
    return _media()._trim_audio_to_duration(soundtrack, min(duration_seconds, reference_duration))


def build_segment_bundle(plan, index, first_frame_override=None, clip=None, connected=None,
                         extra_ref_images=None):
    """Build one segment's conditioning bundle (also used for the ``>`` preview).

    ``extra_ref_images`` rides AFTER the resolved references (panel or
    connected sockets) as additional images — the sharpening anchor's
    non-destructive channel: it can never displace a lanxi-style plan's
    filename refs the way mutating ``connected["images"]`` would.
    """
    segments = plan["segments"]
    segment = segments[index]
    width, height = int(plan["width"]), int(plan["height"])
    length = int(segment.get("length") or _media().calculate_length(segment["duration"]))
    effective_duration = length / 24.0
    loader = _media()
    if clip is None:
        clip = plan.get("clip") or _load_clip(plan)
    # Connected media sockets override the panel's same-kind upload for this
    # segment (replace, not append).
    connected = connected or {}

    if first_frame_override is not None:
        first = first_frame_override[:1]
    elif connected.get("first_frame") is not None:
        first = connected["first_frame"][:1]
    else:
        first = loader._load_image_file(segment.get("first_frame") or "")
    last = connected.get("last_frame")
    if last is None:
        last = loader._load_image_file(segment.get("last_frame") or "")

    refs = {}
    connected_images = connected.get("images")
    if connected_images:
        for image_index, image in enumerate(connected_images, 1):
            refs[f"ref_image_{image_index}"] = image
    else:
        for image_index, name in enumerate(segment.get("images") or [], 1):
            image = loader._load_image_file(name)
            if image is not None:
                refs[f"ref_image_{image_index}"] = image
    # 附加参考（锐度锚）：排在已解析参考之后；H3 上限 9 张图，超出的附加
    # 丢弃并告警（与注入点的旧守卫同一语义，只是搬进了装配处——这里才
    # 知道最终解析出几张图）。
    if extra_ref_images:
        for anchor in extra_ref_images:
            if anchor is None:
                continue
            if len(refs) >= 9:
                logging.warning(
                    "[LKH3] 镜头%d 参考已满 9 张，附加参考（锐度锚）本镜丢弃",
                    index + 1,
                )
                break
            # 槽位取"现有最大编号+1"而非 len+1：文件名参考可含 "(none)"/加载
            # 失败的空洞（ref_image_1、ref_image_3），len+1 会撞已占用的键、
            # 静默覆盖一张真实参考。
            next_slot = max((int(k.rsplit("_", 1)[-1]) for k in refs), default=0) + 1
            refs[f"ref_image_{next_slot}"] = anchor
            logging.info("[LKH3] 镜头%d 注入附加参考（当前共 %d 张）", index + 1, len(refs))

    ref_videos = {}
    video_audio = {}
    connected_videos = connected.get("videos")
    if connected_videos:
        for video_index, video in enumerate(connected_videos, 1):
            frames, soundtrack = loader._load_video_object(video, length)
            if frames is None:
                continue
            ref_videos[f"ref_video_{video_index}"] = frames
            audio = _video_soundtrack(frames, soundtrack, False, effective_duration)
            if audio is not None:
                video_audio[f"ref_video_audio_{video_index}"] = audio
    else:
        for video_index, item in enumerate(segment.get("videos") or [], 1):
            frames, soundtrack = loader._load_video_frames(item["name"], length)
            if frames is None:
                continue
            ref_videos[f"ref_video_{video_index}"] = frames
            audio = _video_soundtrack(frames, soundtrack, bool(item.get("muted")), effective_duration)
            if audio is not None:
                video_audio[f"ref_video_audio_{video_index}"] = audio

    audios = {}
    connected_audios = connected.get("audios")
    if connected_audios:
        for audio_index, audio in enumerate(connected_audios, 1):
            audio = loader._trim_audio_to_duration(audio, effective_duration)
            if audio is not None:
                audios[f"ref_audio_{audio_index}"] = audio
    else:
        for audio_index, item in enumerate(segment.get("audios") or [], 1):
            audio = loader._load_audio_file(item["name"])
            selection = None
            if item.get("trimEnd") is not None:
                selection = (float(item.get("trimStart") or 0.0), float(item["trimEnd"]))
            audio = loader._apply_audio_selection(audio, selection)
            audio = loader._trim_audio_to_duration(audio, effective_duration)
            if audio is not None:
                audios[f"ref_audio_{audio_index}"] = audio

    ordered_drive = list(video_audio.values()) + list(audios.values())
    drive_audio = ordered_drive[0] if ordered_drive else None
    # Per-shot audio mode overrides the composer's global mode (empty string =
    # follow the composer).  lock/reference modes without any drive audio fall
    # back to native below, exactly like the global fallback.
    audio_mode = str(segment.get("audio_mode") or plan.get("audio_mode") or "lock_source")
    if audio_mode not in {"lock_source", "reference_only", "native"}:
        audio_mode = "lock_source"
    if drive_audio is None:
        audio_mode = "native"
    add_source_as_reference = audio_mode != "native"
    final_audio = loader._trim_audio_to_duration(drive_audio, effective_duration)

    result = build_conditioning(
        clip, plan["video_vae"], plan["audio_vae"],
        segment.get("prompt") or "", width, height, length,
        "auto", audio_mode, 0.0, add_source_as_reference,
        False, plan.get("ref_image_size") or "match",
        drive_audio, final_audio,
        first, last, refs, ref_videos, video_audio, audios,
    )
    bundle = {
        "positive": result[0], "av_latent": result[1], "mux_audio": result[2],
        "conditioned_prompt": result[3], "media_map_json": result[4], "report": result[5],
        "video_vae": plan["video_vae"], "audio_vae": plan["audio_vae"],
        "width": width, "height": height, "length": length,
        "duration_seconds": segment["duration"], "resolved_mode": "all_reference",
        "is_original_audio": audio_mode == "lock_source",
        "segment_index": index + 1, "prompt": segment.get("prompt") or "",
    }
    report = bundle.get("report") or ""
    bundle["report"] = f"segment={index + 1}\n{report}".strip()
    # Console visibility: what actually got packed for this shot. A prompt tag
    # pointing at an unconnected slot (e.g. <Video 1> with no video reference)
    # shows up here as a warning line — the model cannot reference media that
    # was never packed.
    logging.info(
        "[LKH3] 镜头%d 条件打包: pictures=%d videos=%d audios=%d loras=%d audio_mode=%s | %s",
        index + 1,
        len(refs),
        len(ref_videos),
        len(audios),
        len(segment.get("loras") or []),
        audio_mode,
        " | ".join(report.splitlines()[:10]),
    )
    return bundle


def _connected_source_size(connected):
    """Aspect source from connected socket tensors (overrides panel files)."""
    first = connected.get("first_frame")
    if first is not None:
        return int(first.shape[2]), int(first.shape[1])
    for image in connected.get("images") or []:
        return int(image.shape[2]), int(image.shape[1])
    return None, None




def _clamp_shot_loras(raw_loras):
    loras = []
    for item in raw_loras or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or name in {"(none)", "None"}:
            continue
        # strength 0 是合法值（中和一行 LoRA）——只有键缺失/非法才回退 1.0，
        # 不能用 or 链（falsy 0 会被吞成 1.0）。
        raw_strength = item.get("strength_model", item.get("strength"))
        try:
            strength = float(raw_strength)
        except (TypeError, ValueError):
            strength = 1.0
        loras.append({
            "name": name,
            "strength_model": max(-10.0, min(10.0, strength)),
        })
    return loras[:MAX_LORAS]


def _save_image_temp(tensor, name) -> str:
    """Save an IMAGE tensor [B,H,W,C] into ComfyUI's temp directory and return
    the annotated name ([temp] suffix) that both packs' loaders resolve."""
    from PIL import Image as PILImage
    image = (
        tensor[0].detach().to("cpu").clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    )
    path = os.path.join(folder_paths.get_temp_directory(), name)
    PILImage.fromarray(image).save(path, format="PNG")
    return f"{name} [temp]"


def _save_audio_temp(audio, name) -> str:
    """Save an AUDIO dict to the temp directory.  torchaudio.save may route to
    the (often missing) TorchCodec backend on newer builds, so fall back to
    soundfile and then to a plain stdlib WAV writer."""
    path = os.path.join(folder_paths.get_temp_directory(), name)
    waveform = audio["waveform"][0].detach().to("cpu").float()
    sample_rate = int(audio.get("sample_rate") or 24000)
    try:
        import torchaudio
        torchaudio.save(path, waveform, sample_rate)
        return f"{name} [temp]"
    except Exception:
        pass
    try:
        import soundfile as sf
        sf.write(path, waveform.numpy().T, sample_rate)
        return f"{name} [temp]"
    except Exception:
        pass
    import wave
    import numpy as np
    data = waveform.numpy()
    if data.ndim == 1:
        data = data[None, :]
    interleaved = np.transpose(data).reshape(-1)
    pcm = (np.clip(interleaved, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(int(data.shape[0]))
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return f"{name} [temp]"


def _video_source_path(video):
    """Best-effort source path of a V3 VIDEO input (files only; in-memory
    components cannot be referenced by name)."""
    source = getattr(video, "get_stream_source", None)
    if callable(source):
        try:
            source = source()
        except Exception:
            return None
    return source if isinstance(source, str) and os.path.exists(source) else None


def _persist_shot_media(shot, idx):
    """Materialize a shot's linked tensor media as temp-directory files and
    return the filename-keyed segment entries the lanxi sampler consumes —
    its loaders resolve media by name through
    ``folder_paths.get_annotated_filepath`` and cannot read tensors.  Our own
    sampler ignores these entries while the tensor channel in
    ``connected_by_segment`` carries content, so both samplers stay fed by the
    same sockets."""
    media = {}
    first_frame = shot.get("first_frame")
    if first_frame is not None:
        try:
            media["first_frame"] = _save_image_temp(first_frame, f"lk_shot{idx}_first.png")
        except Exception as error:
            logging.warning("[LKH3] 镜头%d first_frame 落盘失败: %s", idx, error)
    last_frame = shot.get("last_frame")
    if last_frame is not None:
        try:
            media["last_frame"] = _save_image_temp(last_frame, f"lk_shot{idx}_last.png")
        except Exception as error:
            logging.warning("[LKH3] 镜头%d last_frame 落盘失败: %s", idx, error)
    images = []
    for slot, image in enumerate(shot.get("images") or [], 1):
        try:
            images.append(_save_image_temp(image, f"lk_shot{idx}_img{slot}.png"))
        except Exception as error:
            logging.warning("[LKH3] 镜头%d 参考图%d 落盘失败: %s", idx, slot, error)
    if images:
        media["images"] = images
    videos = []
    for slot, video in enumerate(shot.get("videos") or [], 1):
        source = _video_source_path(video)
        if not source:
            logging.warning(
                "[LKH3] 镜头%d 参考视频%d 无法落盘（内存型视频没有源文件），lanxi 采样器将看不到它",
                idx, slot,
            )
            continue
        name = f"lk_shot{idx}_vid{slot}{os.path.splitext(source)[1] or '.mp4'}"
        try:
            shutil.copyfile(source, os.path.join(folder_paths.get_temp_directory(), name))
            videos.append({"name": f"{name} [temp]", "muted": False})
        except Exception as error:
            logging.warning("[LKH3] 镜头%d 参考视频%d 拷贝失败: %s", idx, slot, error)
    if videos:
        media["videos"] = videos
    audios = []
    for slot, audio in enumerate(shot.get("audios") or [], 1):
        try:
            audios.append({"name": _save_audio_temp(audio, f"lk_shot{idx}_aud{slot}.wav")})
        except Exception as error:
            logging.warning("[LKH3] 镜头%d 参考音频%d 落盘失败: %s", idx, slot, error)
    if audios:
        media["audios"] = audios
    return media


def _clamp_shot_audio_mode(value) -> str:
    """Per-shot audio mode from a LKH3Shot node: '' = follow the composer."""
    mode = str(value or "").strip().lower()
    return mode if mode in ("lock_source", "reference_only", "native") else ""


def build_plan_from_shot_nodes(*, settings=None, shots, film_settings=None,
                               latent_continue=True, range_start=1, range_end=1,
                               carry_source="chained", clip=None, video_vae=None,
                               audio_vae=None, max_segments=None):
    """Assemble the long-video plan from the composer + ordered LKH3Shot
    nodes / 分镜组 chains.

    ``max_segments``: per-call shot-cap override.  None keeps the legacy
    MAX_SEGMENTS=8 behaviour (lanxi-style callers); the composer passes
    max(MAX_SEGMENTS, len(shots)) so 分镜组 chains lift the 8-shot ceiling.

    ``settings`` (模型设置) is optional legacy fallback: it only contributes the
    CLIP name plus canvas/audio knobs when the 全片提示词设置 node is absent.
    ``film_settings`` (全片提示词设置) supplies the whole-film prompt block —
    prepended to every shot's prompt — and overrides the canvas/audio knobs.
    Linked clip/VAEs (from the 模型设置 node) are baked into the plan as
    objects, which is the only channel the lanxi sampler can consume.
    Each shot dict carries its own media as tensors (first_frame, last_frame,
    images/videos/audios lists) which are routed through the
    ``connected_by_segment`` tensor channel for this pack's samplers; the same
    media is also materialized as temp-directory files referenced by name in
    the segment entries, which is the channel the lanxi pack's sampler reads
    (its loaders go through ``folder_paths.get_annotated_filepath``).  CLIP
    stays None when no link and no name is available (this pack's samplers
    take it as a link or lazy-load it).
    """
    settings = settings if isinstance(settings, dict) else {}
    film = film_settings if isinstance(film_settings, dict) else {}
    if not isinstance(shots, (list, tuple)) or not shots:
        raise ValueError("至少连接一个「MiniMaxH3分镜/分镜组」的「分镜序列」输出到 编排节点 的 分镜序列 输入。")
    limit = max_segments or MAX_SEGMENTS

    try:
        start = max(1, min(limit, int(range_start)))
        end = max(1, min(limit, int(range_end)))
    except (TypeError, ValueError):
        start, end = 1, 1
    if start > end:
        start, end = end, start
    # The range auto-narrows to the shots actually connected: a 结束镜头 set
    # past the last wired shot can never execute and should not error out.
    if end > len(shots):
        logging.info(
            "[LKH3] 结束镜头 %d 超出已连接的分镜数，自动收窄为 %d（分镜 1-%d）",
            end, len(shots), len(shots),
        )
        end = len(shots)
    if start > end:
        logging.info(
            "[LKH3] 起始镜头 %d 超出已连接的分镜数，自动收窄为 %d",
            start, end,
        )
        start = end

    aspect = film.get("aspect") or settings.get("aspect", "adaptive")
    megapixels = film.get("megapixels", settings.get("megapixels", 0.5))
    clip_name = settings.get("clip_name")
    video_vae_name = settings.get("video_vae_name")
    audio_vae_name = settings.get("audio_vae_name")
    film_prompt = str(film.get("film_prompt") or "").strip()

    segments, connected_by_segment = [], {}
    for i, shot in enumerate(shots[:limit]):
        idx = i + 1
        shot = shot if isinstance(shot, dict) else {}
        try:
            duration = max(MIN_DURATION, min(MAX_DURATION, int(shot.get("duration") or 5)))
        except (TypeError, ValueError):
            duration = 5
        shot_prompt = str(shot.get("prompt") or "").strip()
        prompt = f"{film_prompt}\n\n{shot_prompt}".strip() if film_prompt else shot_prompt
        segments.append({
            "duration": duration,
            "prompt": prompt,
            "length": _media().calculate_length(duration),

            "loras": _clamp_shot_loras(shot.get("loras")),
            "index": idx,
            "audio_mode": _clamp_shot_audio_mode(shot.get("audio_mode")),
            **_persist_shot_media(shot, idx),
        })
        connected_by_segment[idx] = {
            "first_frame": shot.get("first_frame"),
            "last_frame": shot.get("last_frame"),
            "images": list(shot.get("images") or []),
            "videos": list(shot.get("videos") or []),
            "audios": list(shot.get("audios") or []),
        }

    first_conn = connected_by_segment.get(start) or {}
    source_width, source_height = _connected_source_size(first_conn)
    width, height = _media().calculate_canvas(aspect, megapixels, source_width, source_height)

    # Linked clip/VAEs win; names are the legacy fallback.  The lanxi sampler
    # can only consume objects baked into the plan (it has no link inputs).
    video_vae = video_vae if video_vae is not None else (
        comfy_nodes.VAELoader().load_vae(video_vae_name)[0] if video_vae_name else None
    )
    audio_vae = audio_vae if audio_vae is not None else (
        comfy_nodes.VAELoader().load_vae(audio_vae_name)[0] if audio_vae_name else None
    )
    if clip is None and not clip_name:
        logging.warning(
            "[LKH3] 计划未携带 CLIP（未连模型设置、也没接 CLIP 连线）："
            "喂给 lanxi 长视频分段采样会失败；本包采样器请把 CLIP 直接连到采样节点。"
        )
    if video_vae is None or audio_vae is None:
        logging.warning(
            "[LKH3] 计划未携带 视频/音频 VAE：lanxi 采样器解码需要它们；"
            "本包采样器可直接把 VAE 连到采样节点。"
        )

    return {
        "version": 1,
        "segments": segments,
        "count": len(segments),
        "range": {"start": start, "end": end},
        "latent_continue": bool(latent_continue),
        "carry_source": str(carry_source or "chained"),
        "width": width,
        "height": height,
        "clip_name": clip_name,
        "video_vae_name": video_vae_name,
        "audio_vae_name": audio_vae_name,
        "aspect": aspect,
        "megapixels": megapixels,
        "audio_mode": film.get("audio_mode") or settings.get("audio_mode", "lock_source"),
        "audio_denoise_strength": 0.0,
        "strict_prompt_tags": False,
        "ref_image_size": film.get("ref_image_size") or settings.get("ref_image_size", "match"),
        "clip": clip,
        "video_vae": video_vae,
        "audio_vae": audio_vae,
        "connected_by_segment": connected_by_segment,
        "preview": None,
    }


def _load_clip(plan):
    if not plan.get("clip_name"):
        raise ValueError(
            "CLIP 未就绪：请把模型设置节点的 CLIP 连线到采样节点，或在模型设置里选择 CLIP 名称。"
        )
    clip = comfy_nodes.CLIPLoader().load_clip(plan["clip_name"], "minimax")[0]
    plan["clip"] = clip
    return clip


def _release_clip(plan, clip):
    from .nodes import _release_text_encoder
    _release_text_encoder(clip)
    plan["clip"] = None


def _lora_cache():
    return {}


def _apply_model_loras(model, loras, cache):
    if not loras:
        return model
    import comfy.sd
    import comfy.utils

    patched = model.clone()
    for entry in loras:
        name = entry.get("name")
        path = folder_paths.get_full_path("loras", name)
        if not path or not os.path.isfile(path):
            try:
                searched = ", ".join(str(item) for item in folder_paths.get_folder_paths("loras"))
            except Exception:
                searched = "ComfyUI/models/loras"
            raise ValueError(
                f"LoRA '{name}' not found. Searched loras folders: {searched}. "
                "Refresh the LoRA list in the long-video panel after adding files."
            )
        key = os.path.normcase(os.path.abspath(path))
        weights = cache.get(key)
        if weights is None:
            weights = comfy.utils.load_torch_file(path)
            cache[key] = weights
        patched, _clip = comfy.sd.load_lora_for_models(
            patched, None, weights, float(entry.get("strength_model", 1.0)), 0.0
        )
    return patched


def _make_guider(model, positive, cfg):
    cfg = float(cfg)
    if abs(cfg - 1.0) < 1e-6:
        # H3 is distilled and normally runs without CFG; Guider_Basic also
        # avoids evaluating the negative branch for every step.
        #
        # Current ComfyUI exposes the guiders in comfy_extras as V3 nodes
        # (io.ComfyNode subclasses): instantiating them with a model raises
        # "_ComfyNodeBaseInternal.__init__() takes 1 positional argument".
        # Use the runtime class Guider_Basic from the same module instead;
        # the CFG path below uses comfy.samplers.CFGGuider.
        try:
            from comfy_extras.nodes_custom_sampler import Guider_Basic
            guider = Guider_Basic(model)
            guider.set_conds(positive)
            return guider
        except Exception:
            pass
    try:
        import comfy.samplers
        guider = comfy.samplers.CFGGuider(model)
    except Exception as exc:  # pragma: no cover - depends on ComfyUI version
        raise RuntimeError("This ComfyUI build has no CFGGuider; update ComfyUI to use long video.") from exc
    guider.set_conds(positive, positive)
    guider.set_cfg(cfg)
    return guider


def _randn_like(part, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    dtype = part.dtype if getattr(part.dtype, "is_floating_point", False) else torch.float32
    return torch.randn(
        part.size(), dtype=dtype, layout=part.layout, generator=generator, device="cpu"
    )


def _make_noise(samples, seed):
    if getattr(samples, "is_nested", False):
        from comfy.nested_tensor import NestedTensor
        parts = [
            _randn_like(part, int(seed) + index * 104729)
            for index, part in enumerate(samples.unbind())
        ]
        return NestedTensor(parts)
    return _randn_like(samples, int(seed))


def _carry_latent(previous_samples, av_latent, context_noise=0.0):
    """Place the previous segment's latent tail at the start of the next one.

    The carried video tokens use ``context_noise`` as their denoise mask: 0
    keeps them exactly, while 0.1-0.3 lets the sampler re-noise and clean the
    carried face without breaking motion.  Audio stays at 0 so speech stays
    continuous.  ``CARRY_TOKENS=7`` and ``CARRY_FRAMES=22`` are the same point
    on H3's 5n+2 latent / 17n+5 pixel grids, so the duplicated pixel span can
    be trimmed 1:1 after decoding.

    Returns ``(latent, carried_tokens, carried_audio_steps)`` so the runner can
    trim the exact duplicated span from the whole-video latent output.
    """
    if not getattr(previous_samples, "is_nested", False):
        return av_latent, 0, 0
    samples = av_latent.get("samples")
    if not getattr(samples, "is_nested", False):
        return av_latent, 0, 0
    previous_video, previous_audio = previous_samples.unbind()
    video, audio = samples.unbind()
    tokens = min(CARRY_TOKENS, int(previous_video.shape[2]), int(video.shape[2]))
    audio_steps = min(CARRY_AUDIO_STEPS, int(previous_audio.shape[-1]), int(audio.shape[-1]))
    if tokens <= 0:
        return av_latent, 0, 0
    video[..., :tokens, :, :] = previous_video[..., -tokens:, :, :].to(video)
    if audio_steps > 0:
        audio[..., :audio_steps] = previous_audio[..., -audio_steps:].to(audio)

    existing = av_latent.get("noise_mask")
    if getattr(existing, "is_nested", False):
        video_mask, audio_mask = existing.unbind()
        # H3's own masks are channel-shaped, but the generic sampler's
        # denoise_mask is a single-channel mask.  Keeping 24 channels here
        # made prepare_mask/KSamplerX0Inpaint reinterpret the mask and the
        # carried rows were effectively not held, which is why the seams
        # still jumped.  Collapse to [B, 1, T, H, W] / [B, 1, 2, T].
        if video_mask.shape[1] != 1:
            video_mask = video_mask.amax(dim=1, keepdim=True)
        if audio_mask.shape[1] != 1:
            audio_mask = audio_mask.amax(dim=1, keepdim=True)
        video_mask = video_mask.clone()
        audio_mask = audio_mask.clone()
    else:
        video_mask = torch.ones(
            (video.shape[0], 1, video.shape[2], video.shape[3], video.shape[4]),
            device=video.device, dtype=torch.float32,
        )
        audio_mask = torch.ones(
            (audio.shape[0], 1, audio.shape[2], audio.shape[3]),
            device=audio.device, dtype=torch.float32,
        )
    video_mask[..., :tokens, :, :] = max(0.0, min(1.0, float(context_noise)))
    if audio_steps > 0:
        audio_mask[..., :audio_steps] = 0.0
    out = dict(av_latent)
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return out, tokens, audio_steps


def _collapse_av_mask(av_latent):
    """Normalize the AV noise_mask to the sampler's single-channel layout.

    H3's own masks are channel-shaped ([B,24,T,H,W] video / [B,32,2,T] audio),
    but the generic denoise_mask path is single-channel.  Collapse via amax so
    the whole-video latent output and the refine input share one layout.
    """
    masks = av_latent.get("noise_mask")
    if not getattr(masks, "is_nested", False):
        return None, None
    video_mask, audio_mask = masks.unbind()
    if video_mask.shape[1] != 1:
        video_mask = video_mask.amax(dim=1, keepdim=True)
    if audio_mask.shape[1] != 1:
        audio_mask = audio_mask.amax(dim=1, keepdim=True)
    return video_mask, audio_mask


def _carry_backtrack_start(first_entries, start, plan, seed, seed_policy, sampling_payload):
    """真值链自动回溯：子集起跑时沿台账向回走，返回最近「新鲜」上游之后的位置。

    背景（2026-11-20 续接世代盲区定案）：2026-11-18 频闪定案把上游 spec 走查
    降为告警（拒绝续接=冷启动=网格相位漂移），起跑续接只查身份/形状不查世代
    ——「改下游+静音上游」时起跑镜以过期上游的存储尾部为上文续接，头部延续
    旧世代；锐度锚参考图又从同一条过期尾部解码，双重注入（实测：伴生图重建
    工作流改提示词后单镜测试四跑，头部全是旧片内容）。

    回溯语义：过期上游不续接，先重采再续接。
    - 返回 start：无过期上游（单镜改镜工作流零扰动，行为与今天逐位一致）。
    - 返回更小起点：本轮先重采回溯区间再续接原请求镜——区间内的镜改过未
      重跑，最终整片跑时反正要级联重采，总账不变，只是提前付。
    - 台账缺条目（从未跑过）是回溯边界：从未采样不是「编辑未重跑」，不自动
      扩跑（那会是无限定成本），其下一镜按原方式冷启动。
    - 续接内容漂移（上游重跑过、下游没跟上）不在此处理：运行时键的 carry
      哈希天然覆盖（上游字节变 → 下游键失配 → 自动重采），无需回溯介入。

    LK_CARRY_GENERATION=loose：退回旧行为（告警+照旧续接过期尾），单镜快速
    预览、不在乎接缝世代的逃生舱（沿 LK_SEGMENT_CACHE/LK_BUNDLE_ROOT 惯例）。
    """
    if os.environ.get("LK_CARRY_GENERATION", "").strip().lower() == "loose":
        return start
    k = start - 1
    while k >= 0:
        entry = first_entries.get(str(k))
        if entry is None:
            break  # 从未跑过：不是「编辑未重跑」，回溯到此为止（其下一镜冷启动）
        back_seed = int(seed) if seed_policy == "fixed" else int(seed) + k
        back_spec = bundle_mod.spec_hash(plan, k, back_seed, sampling_payload,
                                         bundle_mod.PASS_FIRST)
        if entry.get("spec_hash") == back_spec:
            break  # 新鲜祖先：从它续接，世代纯
        k -= 1
    return k + 1


def _clip_grid_misaligned(spans):
    """H3 解码网格对齐检查：返回违反不变量的 (镜头号, 期望起点相位, 实际相位)。

    每个镜头内容的原生 clip 网格以存储窗口的 token 0 为界（VAE 编码按 17n+5
    帧格切片），裁掉 CARRY_TOKENS=7 的续接头后网格相位平移 7%5=2。解码窗口
    按全片 token 流 ≡0 (mod 5) 滑动，只有镜头起点偏移 ≡ 裁剪量 (mod 5)
    （未裁剪 ≡0 / 裁头 ≡2）时窗口与内容网格同相；错相时每个解码 blend 区
    首帧（17 帧周期）出现曝光冲击（2026-11-18 频闪根因，实测脉冲 4.8 倍于
    基线）。链式裁剪跑天然满足（裁剪跨度 ≡0 使边界恒 ≡2）；冷启动镜头
    （无续接头、全长 ≡2）使其后所有边界相位漂移。
    """
    bad = []
    offset = 0
    for shot, tokens, cropped in spans:
        phase = offset % 5
        expect = (CARRY_TOKENS if cropped else 0) % 5
        if phase != expect:
            bad.append((shot, expect, phase))
        offset += int(tokens)
    return bad


def _assemble_whole_av_latent(collected, audio_mode, latent_continue, start, end, plan=None):
    """Concatenate the executed segments into one whole-video AV latent.

    Carried heads are already trimmed by the caller (except single-shot runs,
    which keep the head and record it via ``lk_layout["head_trim"]`` — see the
    single-shot note in run_long_video), so the packed latent decodes into the
    concatenated output frames.  ``lk_layout`` records the per-segment token
    counts (the refine pass's slicing map).
    """
    video = torch.cat([item["video"] for item in collected], dim=2)
    audio = torch.cat([item["audio"] for item in collected], dim=-1)
    head_trim = None
    if collected and collected[0].get("_head_kept"):
        # run 首段整窗输出（窗口含续接头：上一镜尾 7 token/36 音频步）——
        # 解码后由 AVDecode 裁掉头 CARRY_FRAMES 帧/CARRY_AUDIO_STEPS 音频步。
        head_trim = {"video_frames": CARRY_FRAMES, "audio_steps": CARRY_AUDIO_STEPS}
    entries = []
    video_offset = 0
    audio_offset = 0
    for item in collected:
        tokens = int(item["video"].shape[2])
        audio_steps = int(item["audio"].shape[-1])
        entries.append({
            "segment": item["segment"],
            "video_offset": video_offset,
            "video_tokens": tokens,
            "audio_offset": audio_offset,
            "audio_steps": audio_steps,
            "frames": _pixel_frames_from_latent_t(tokens),
        })
        video_offset += tokens
        audio_offset += audio_steps
    misaligned = _clip_grid_misaligned(
        (e["segment"], e["video_tokens"], bool(item.get("cropped")))
        for e, item in zip(entries, collected)
    )
    if misaligned:
        detail = "、".join(f"镜{s}(起点相位{p},应为{xp})" for s, xp, p in misaligned)
        logging.warning(
            "[LKH3] 解码网格错位：%s——这些镜头的起点 token 相位不满足 ≡裁剪量(mod 5)，"
            "整片解码将在每个 17 帧周期的 blend 区首帧出现曝光冲击（周期性频闪）。"
            "起因通常是起跑镜冷启动（无续接头）使其后边界相位漂移——请重跑草稿臂让"
            "起跑镜续接上一镜尾部（latent_continue 关闭的多镜片属已知代价）。", detail,
        )
    out = {
        "samples": comfy.nested_tensor.NestedTensor((video, audio)),
        "gh_h3_audio_mode": audio_mode or "native",
        "lk_layout": {
            "version": 1,
            "pass": "first",
            "latent_continue": bool(latent_continue),
            "range": {"start": start + 1, "end": end + 1},
            "video_hw": [int(video.shape[3]), int(video.shape[4])],
            "segments": entries,
            **({"head_trim": head_trim} if head_trim else {}),
        },
    }
    if any(item["video_mask"] is not None or item["audio_mask"] is not None for item in collected):
        video_masks = []
        audio_masks = []
        for item in collected:
            v, a = item["video"], item["audio"]
            video_masks.append(
                item["video_mask"] if item["video_mask"] is not None
                else torch.ones((v.shape[0], 1) + tuple(v.shape[2:]), device=v.device, dtype=v.dtype)
            )
            audio_masks.append(
                item["audio_mask"] if item["audio_mask"] is not None
                else torch.ones((a.shape[0], 1, a.shape[2], a.shape[3]), device=a.device, dtype=a.dtype)
            )
        out["noise_mask"] = comfy.nested_tensor.NestedTensor(
            (torch.cat(video_masks, dim=2), torch.cat(audio_masks, dim=-1))
        )
    return out





class LKH3LoadFirstPassGH(io.ComfyNode):
    """一跑接力（束）：从项目束载入已完成的草稿（一跑）分段缓存，重建打包
    AV latent——二跑臂（学习型放大→精修→解码）的接力入口。

    有了它，「草稿→审片→接力」不再重排整条工作流：草稿阶段静音成片解码
    （整条二跑臂因惰性求值不执行）；审片满意后静音草稿解码、解静音本节点
    所在的二跑臂再点队列——一跑采样链完全不执行，放大/精修走各自的逐镜
    缓存，接力队列分钟级。

    注意：接力载入的是【草稿时】的一跑结果。草稿之后改过提示词/参数的镜，
    其束内条目的 spec 已与当前规格不符——先重跑草稿臂（anchor 模式只重采
    被改的镜）再接力。
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3LoadFirstPass",
            display_name="MiniMaxH3 一跑接力（LK）",
            category="LK/MiniMax H3 Integration",
            description="Loads the cached first-pass draft from the project bundle as a packed AV latent.",
            inputs=[
                io.Custom(SEGMENT_TYPE).Input(
                    "segments", display_name="分段计划",
                    tooltip="接 MiniMaxH3 长视频编排 的 分段计划 输出——提供项目束目录、镜范围与画布身份。",
                ),
            ],
            outputs=[
                io.Latent.Output(
                    "av_latent", display_name="AV潜空间",
                    tooltip="重建的一跑草稿打包 AV latent（含 lk_layout）——接 学习型放大 的 av_latent，开始接力。",
                ),
            ],
        )

    @classmethod
    def execute(cls, segments):
        plan = segments if isinstance(segments, dict) else None
        if not plan or not plan.get("segments"):
            raise ValueError(
                "一跑接力 缺少 分段计划——请把 MiniMaxH3 长视频编排 的 分段计划 输出连到本节点。"
            )
        bundle_dir = plan.get("bundle_dir")
        if not bundle_dir or not plan.get("cache_enabled"):
            raise ValueError(
                "一跑接力需要项目束缓存（束目录全自动：output/LK_H3_projects/ 按片建束；"
                "LK_BUNDLE_ROOT 可换根）——缓存被 LK_SEGMENT_CACHE=0 关闭时本节点不可用。"
            )
        # plan["range"] 是 1 基闭区间（与一跑/精修消费者同口径 -1）
        rng = plan.get("range") or {}
        start = int(rng.get("start", 1)) - 1
        end = int(rng.get("end", plan.get("count", 1))) - 1
        manifest = bundle_mod.load_manifest(bundle_dir) or {}
        first_entries = manifest.get("first") or {}
        collected = []
        cropped_flags = []
        audio_mode = None
        for index in range(start, end + 1):
            entry = first_entries.get(str(index))
            if not entry:
                raise RuntimeError(
                    f"镜头{index + 1} 没有一跑缓存——先跑一次草稿（一跑）。束按片身份自动"
                    "定位（换模型/画布/镜数会换束目录，日志的 项目束 行可查当前路径）。"
                )
            data = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_FIRST, index,
                                           key=entry.get("key"))
            if data is None:
                raise RuntimeError(
                    f"镜头{index + 1} 的缓存文件缺失（键 {str(entry.get('key'))[:8]}…）——"
                    "束目录被清理过，请重跑草稿臂补齐后再接力。"
                )
            # 存量首采含续接头（首镜除外，见台账 carry_hash）：接力重建按同一
            # 规则裁回纯跨度，Σ 与张量严格一致，下游（放大/精修/解码）免治愈。
            carried = entry.get("carry_hash") not in (None, "", "none")
            cropped_flags.append(bool(carried))
            # min 钳位与一跑命中路径同源（MIN_DURATION 保证当前恒等，防的是
            # 未来更短分镜下多裁真内容）
            ct = min(CARRY_TOKENS, int(data["video"].shape[2])) if carried else 0
            ca = min(CARRY_AUDIO_STEPS, int(data["audio"].shape[-1])) if carried else 0
            video = data["video"][..., ct:, :, :]
            audio = data["audio"][..., ca:]
            if int(video.shape[2]) < 1:
                raise RuntimeError(f"镜头{index + 1} 裁除续接头后为空——缓存异常，请重跑草稿臂。")
            collected.append({
                "segment": index + 1,
                "video": video.contiguous(),
                "audio": audio.contiguous(),
                "audio_mode": entry.get("audio_mode"),
            })
            audio_mode = audio_mode or entry.get("audio_mode")
        video = torch.cat([item["video"] for item in collected], dim=2)
        audio = torch.cat([item["audio"] for item in collected], dim=-1)
        entries = []
        video_offset = audio_offset = 0
        for item in collected:
            tokens = int(item["video"].shape[2])
            steps = int(item["audio"].shape[-1])
            entries.append({
                "segment": item["segment"],
                "video_offset": video_offset, "video_tokens": tokens,
                "audio_offset": audio_offset, "audio_steps": steps,
                "frames": _pixel_frames_from_latent_t(tokens),
            })
            video_offset += tokens
            audio_offset += steps
        # 解码网格不变量（起点 ≡ 裁剪量 mod 5）：违反 = 出片 17 帧周期频闪
        # （2026-11-18 定案根因）。全片接力（start==0）是成片入口，受控中止；
        # 片段接力（start>0）的对齐依赖未载入的上游内容，载入端无法修复——
        # 降级为告警放行（片段自身的首镜/链内错位属已知代价）。
        misaligned = _clip_grid_misaligned(
            (e["segment"], e["video_tokens"], cropped)
            for e, cropped in zip(entries, cropped_flags)
        )
        if misaligned:
            detail = "、".join(f"镜{s}(起点相位{p},应为{xp})" for s, xp, p in misaligned)
            if start == 0:
                raise RuntimeError(
                    f"一跑接力中止：{detail} 的缓存跨度破坏 H3 解码网格对齐——冷启动镜头"
                    "（起跑时没有续接上一镜尾部）使其后镜头边界相位漂移，出片会出现 17 帧"
                    "周期频闪与硬切接缝。请先重跑一次草稿臂（覆盖这些镜头的范围即可；新版"
                    "一跑会让起跑镜自动续接上一镜尾部，对齐随之恢复），再重新接力。"
                )
            logging.warning(
                "[LKH3] 片段接力（镜头%d起）解码网格错位：%s——片段潜空间的解码网格从"
                "自身 0 重启：起跑镜若是裁剪跨度（期望相位 2）必落在片段相位 0 上；片内"
                "冷启动跨度（全长 ≡2）也会使其后边界相位漂移。两种来源都无法在载入端"
                "修复（对齐依赖未载入的上游内容）——片段单独出片时这些镜头的解码 "
                "blend 区会出现 17 帧周期曝光冲击；整片接力不受片段重启影响。",
                start + 1, detail,
            )
        out = {
            "samples": comfy.nested_tensor.NestedTensor((video, audio)),
            "gh_h3_audio_mode": audio_mode or plan.get("audio_mode") or "native",
            "lk_layout": {
                "version": 1,
                "pass": "first",
                "latent_continue": bool(plan.get("latent_continue", True)),
                "range": {"start": start + 1, "end": end + 1},
                "video_hw": [int(video.shape[3]), int(video.shape[4])],
                "segments": entries,
            },
        }
        logging.info(
            "[LKH3] 一跑接力：已从束 %s 载入镜头 %d-%d（%d token，续接头已裁）——接力用的是"
            "草稿时的结果；改过提示词/参数的镜请先重跑草稿臂",
            os.path.basename(bundle_dir), start + 1, end + 1, int(video.shape[2]),
        )
        return io.NodeOutput(out)

def _external_sampler_for(av_latent, external_sampler):
    """Validate an externally handed-in dual-clock KSAMPLER against THIS latent.

    The dual-clock euler splits the packed AV tensor at ``packed - audio_values``
    where ``audio_values`` was captured from the latent the sampler was BUILT
    on.  Contract samplers are built on the whole-film template, so their split
    is wrong for every individual segment: each segment's tail (plus its real
    audio) silently took the AUDIO clock instead of the video clock, and since
    that tail is exactly what the next shot carries, the film degraded hop over
    hop.  The original pack never hit this because it rebuilds the sampler per
    segment.  Reject mismatched samplers and fall back to the per-segment
    builtin.
    """
    if external_sampler is None:
        return None
    want = getattr(external_sampler, "_goohai_audio_values", None)
    if want is None:
        return external_sampler
    _video, audio = nested_av_parts(av_latent)
    have = int(math.prod(audio.shape[1:]))
    if int(want) != have:
        logging.info(
            "[LKH3] 外接双钟采样器的音频切分(%d)与本镜(%d)不符 —— 本镜改用按本镜音频长度构建的内置双钟采样器",
            int(want), have,
        )
        return None
    return external_sampler


def _sample_bundle(model, bundle, *, steps, shift_video, shift_audio,
                   sampler_name, scheduler, seed, cfg, progress=None,
                   external_noise=None, external_sigmas=None, external_sampler=None,
                   external_noise_tensor=None, schedule_tag=""):
    av_latent = bundle["av_latent"]
    # An external plain standard sampler requires the native FLOW_AV model
    # -sampling patch (any sampler name other than dual_clock_euler selects it)
    # so the sampler advances the audio clock correctly. Our own dual-clock
    # KSAMPLER (marker attr) pairs with the dual-clock patch instead — the
    # segmented guider path hands it in as an external sampler.
    external_sampler = _external_sampler_for(av_latent, external_sampler)
    effective_sampler_name = sampler_name
    if external_sampler is not None and not getattr(external_sampler, "_goohai_dual_clock", False):
        effective_sampler_name = "euler"
    patched_model, _sampler_builtin, default_sigmas = setup_dual_clock_sampling_gh(
        model, av_latent, steps, shift_video, shift_audio, effective_sampler_name, scheduler
    )
    sampler = external_sampler if external_sampler is not None else _sampler_builtin
    if external_sigmas is not None:
        # User-owned schedule: used as-is for every pass.
        sigmas = external_sigmas
    else:
        sigmas = default_sigmas
    if logging.getLogger().isEnabledFor(logging.INFO):
        # Schedule visibility: vendor-distilled LoRAs only follow conditioning
        # on their own sigma trajectory - a silently swapped schedule (e.g.
        # ManualSigmas not reaching SCA) looks exactly like "the model ignored
        # the reference image".  Log every schedule actually used.
        try:
            _sig = [round(float(s), 4) for s in sigmas.detach().cpu().flatten().tolist()]
            logging.info("[LKH3] 采样调度%s: %d 步 σ=%s", schedule_tag, len(_sig) - 1, _sig)
        except Exception:
            pass
    guider = _make_guider(patched_model, bundle["positive"], cfg)
    samples = av_latent["samples"]
    if external_noise_tensor is not None:
        # Pre-built noise (the refine's global field, sliced per window) —
        # positioned so neighboring chunks share one coherent noise draw.
        noise = external_noise_tensor
    elif external_noise is not None:
        try:
            noise = external_noise.generate_noise(samples, int(seed) & 0x7FFFFFFFFFFFFFFF)
        except TypeError:
            # comfy-core noise objects (Noise_RandomNoise) bake their own seed
            # and only accept the latent — fall back to this pack's per-seed
            # generator so every shot still gets its own noise.
            noise = _make_noise(samples, seed)
    else:
        noise = _make_noise(samples, seed)
    disable_pbar = not getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True)
    previewer = None
    try:
        import latent_preview
        previewer = latent_preview.get_previewer(
            patched_model.load_device, patched_model.model.latent_format
        )
    except Exception:
        previewer = None
    progress_callback = None
    if progress is not None:
        def progress_callback(step, x0, x, total):
            preview_bytes = None
            if previewer is not None:
                try:
                    latent = x0.tensors[0] if getattr(x0, "is_nested", False) else x0
                    preview_bytes = previewer.decode_latent_to_preview_image("JPEG", latent)
                except Exception:
                    preview_bytes = None
            progress.update_absolute(progress.current + 1, progress.total, preview_bytes)
    sampled = guider.sample(
        noise, samples, sampler, sigmas,
        denoise_mask=av_latent.get("noise_mask"),
        seed=int(seed), disable_pbar=disable_pbar,
        callback=progress_callback,
    )
    out = dict(av_latent)
    out["samples"] = sampled
    return out


def run_long_video(model, segments, *, steps, shift_video, shift_audio,
                   sampler_name, scheduler, seed, seed_policy, cfg, release_clip,
                   free_between_segments, context_noise=0.0,
                   video_vae=None, audio_vae=None, clip=None, prebuilt=None,
                   external_noise=None, external_sigmas=None, external_sampler=None,
                   model_tag=""):
    plan = segments
    if not isinstance(plan, dict) or not plan.get("segments"):
        raise ValueError("Connect the storyboard node's 'segments' output to the long video sampler.")
    # Linked CLIP/VAEs override the name-based loading the plan builder
    # performed, so conditioning sees exactly these objects.
    if clip is not None:
        plan["clip"] = clip
    if video_vae is not None:
        plan["video_vae"] = video_vae
    if audio_vae is not None:
        plan["audio_vae"] = audio_vae
    start = int(plan["range"]["start"]) - 1
    end = int(plan["range"]["end"]) - 1
    requested_start = start  # 回溯前的编排请求起点（预构建条件化属于它，见回溯落点）
    latent_continue = bool(plan.get("latent_continue", True))
    context_noise = _finite_clamp(context_noise, 0.0, 0.0, 1.0)
    # 锐度锚 = 编排节点的片级开关（plan 携带；键缺省按关处理，兼容外来 plan）。
    # P2 台账规则之后「锚定⇒键匹配⇒命中不采样」，实际采样的镜头续接永远取
    # 当前世代内容——「旧锚点续接 + 新尾帧参考混世代」结构上不可能发生，
    # 锚点模式与锐度锚可同开（互斥守卫已删，见 2026-11-18 定案）。
    sharpness_anchor = bool(plan.get("sharpness_anchor", False))
    anchor_tail_image = None  # previous shot's decoded last frame (pixels)
    lora_cache = _lora_cache()
    clip = plan.get("clip")
    prebuilt_bundle = None
    prebuilt_clip = None
    if prebuilt is not None:
        prebuilt_bundle, prebuilt_clip = prebuilt
        if clip is None:
            clip = prebuilt_clip
    preview = plan.get("preview") or {}
    previous_samples = None
    collected = []
    audio_mode = None
    first_positive = None

    # Conditioning builds are LAZY by default (the pre-4fe6157 behavior):
    # each shot builds right before it samples, with the CLIP unload/reload
    # cycle between shots.  LK_PREBUILD=1 keeps builds interleaved with
    # sampling (the loop builds each shot in its own iteration) and only
    # defers the CLIP release to the end of the range — one text-encoder
    # load per run instead of one per shot.  It changed the encoder-call
    # pattern relative to every reference-good run when it shipped, and a
    # reference-adherence regression appeared the same day, so the default
    # stays lazy.  Continuation is carried in latent space (never as a
    # conditioning image), so lazy builds stay semantically correct either way.
    prebuild = os.environ.get("LK_PREBUILD") == "1"
    if sharpness_anchor and prebuild:
        # The anchor needs each shot built AFTER the previous one sampled
        # (its tail frame feeds the next build) - the hoisted pre-build order
        # can never see an anchor image.  Reference adherence wins over the
        # load-count optimization.
        prebuild = False
        logging.info("[LKH3] 锐度锚已启用：切回逐镜懒构建（预构建与锚不兼容）")
    # Frontend/back-end desync tripwire: a widget can RENDER one value while
    # the serialized slot still holds another (the 1.57.x widget-store rebuild
    # resets advanced widgets to schema defaults without writing the value
    # array).  Log what the backend ACTUALLY received every queue, so a stuck
    # release_clip=true shows up in the console as the TE hot-reload hazard it
    # is instead of silently degrading reference embeddings.
    if logging.getLogger().isEnabledFor(logging.INFO):
        # 外接 SIGMAS（SCA 的 sigmas 口接自定义调度）时，steps 控件不参与
        # 采样——实际步数 = 外接 σ 表长度-1，日志必须写实际生效值防误导
        # （2026-11-20 用户实测反馈）。
        eff_steps = (len(external_sigmas) - 1) if external_sigmas is not None else int(steps)
        _steps_src = "外接调度" if external_sigmas is not None else "控件"
        logging.info(
            "[LKH3] 一跑分段启动: 镜头%d-%d 步数=%d(%s) release_clip=%s 续接加噪=%.2f 预构建=%s 锐度锚=%s",
            start + 1, end + 1, eff_steps, _steps_src, bool(release_clip),
            float(context_noise), prebuild, sharpness_anchor,
        )
        _degrade_aimdo_malloc_graph()

    # 分段缓存（项目束，Composer 填了「项目目录」才启用）：键 = 本镜规格
    # hash + 上一镜输出 hash 的递归链，规格或上游任一变化即 miss。
    bundle_dir = plan.get("bundle_dir")
    cache_on = bool(plan.get("cache_enabled")) and bool(bundle_dir)
    if cache_on:
        # 束路径每轮必打：手动路径与自动子束（output/LK_H3_projects/<film_key>）
        # 是两套物理缓存，project_dir 摇摆 = 静默换账本—— miss 谜团的最大来源。
        logging.info("[LKH3] 项目束：%s", bundle_dir)
    cache_manifest = None
    first_entries = {}
    if cache_on:
        cache_manifest = bundle_mod.load_manifest(bundle_dir) or {}
        first_entries = cache_manifest.get(bundle_mod.PASS_FIRST) or {}

    def _sampling_key_payload():
        # 采样配方进缓存键的部分（外接原语只记 sigmas 内容与类型名）。
        return {"steps": int(steps), "shift_video": float(shift_video),
                "shift_audio": float(shift_audio), "sampler_name": sampler_name,
                "scheduler": scheduler, "cfg": float(cfg),
                "context_noise": float(context_noise), "seed_policy": seed_policy,
                # 锐度锚改变下一镜的条件化（附加参考图），必须进键——否则带缓存
                # 切换锚开关会命中旧的无锚输出（锚内容经 carry 哈希间接传递，
                # 但锚解码失败→成功的那一轮不会 miss）。
                "sharpness_anchor": bool(sharpness_anchor),
                # 模型经 io.Model 连线后检查点/外接 LoRA 变更不可见——用户以
                # model_tag 主动声明，非空才进键。
                "model_tag": str(model_tag or "") or None,
                # 外接采样原语（T8 双钟等）：sigmas 调度直接进键；noise/
                # sampler 是对象，仅记类型——更换外接采样配方请同时改任一
                # 采样参数强制 miss。
                "external": {
                    "sigmas": (bundle_mod.sha256_tensor(external_sigmas)[:16]
                               if external_sigmas is not None else None),
                    "noise": type(external_noise).__name__ if external_noise is not None else None,
                    "sampler": type(external_sampler).__name__ if external_sampler is not None else None,
                }}

    # 真值链自动回溯（2026-11-20 续接世代盲区根治）：在载入起跑续接之前，
    # 把 start 回退到最近「新鲜」上游（台账 spec 与当前一致）之后——过期上游
    # 不再被静默续接，先重采再续接（语义见 _carry_backtrack_start docstring）。
    if cache_on and start > 0 and previous_samples is None:
        _new_start = _carry_backtrack_start(
            first_entries, start, plan, seed, seed_policy, _sampling_key_payload())
        if _new_start != start:
            logging.warning(
                "[LKH3] 缓存：镜头%d 起跑续接的上游台账规格与当前不符（改过未重跑）"
                "——真值链自动回溯：本轮从镜头%d 起跑，先重采镜头%d-%d 再续接本镜"
                "（回溯区间的镜最终成片反正要重采，总账不变；快速预览逃生舱 "
                "LK_CARRY_GENERATION=loose）",
                requested_start + 1, _new_start + 1, _new_start + 1, requested_start,
            )
            start = _new_start
            if prebuilt_bundle is not None:
                # 预构建条件化属于旧起跑镜；回溯后该镜位于链中段，其锐度锚参考
                # 必须由链内构建注入（预构建无法携带上一镜尾帧参考），弃用重建。
                prebuilt_bundle = None

    # 中段起跑的接缝正确性：束内有上一镜缓存时，载入其尾部 latent 作为
    # 续接起点（与整片跑的续接逐位一致）。门禁只保留「身份/形状」两层：
    # 1) 台账条目存在且缓存文件在——身份变更（换画布等）会重开台账，条目
    #    消失即冷启动，防止共享束目录里跨画布的残量文件炸掉 _carry_latent；
    # 2) 载入后 C/H/W 与 plan 画布相符。
    # 2026-11-18 频闪根因定案后，【上游 spec 走查不再拒绝续接】（降级为告警）：
    # spec payload 含锐度锚等条件开关，开关翻转（如锚点互斥联动）会让全部
    # 上游台账失配——旧逻辑由此把起跑镜打成冷启动（无续接头、跨度全长
    # T≡2 mod 5），使其后所有镜头边界相位漂移、破坏 H3 解码网格不变量
    # （起点 ≡ 裁剪量 mod 5），整片解码出现 17 帧周期频闪（实测脉冲 4.8 倍
    # 于基线），接缝同时变成硬切。而上一镜【当前存储内容】就是成片在该位置
    # 实际播放的内容，续接它永远不错；上游真正变更后的自愈由 carry 哈希链
    # 完成（上游重跑 → 下一镜键失配 → 自动重采）。代价：曾以冷启动键
    # （carry="none"）落盘的存量镜会 miss 重采一次，之后恢复命中。
    # 2026-11-20 回溯落地后，默认路径的过期上游已在上方回溯处理——本走查仅
    # LK_CARRY_GENERATION=loose（旧行为逃生舱）可达，保留为定量告警。
    if cache_on and start > 0 and previous_samples is None:
        prev_entry = first_entries.get(str(start - 1))
        if prev_entry is None or not bundle_mod.has_segment(
                bundle_dir, bundle_mod.PASS_FIRST, start - 1, key=prev_entry.get("key")):
            logging.info(
                "[LKH3] 缓存：镜头%d 没有上一镜缓存——本镜冷启动"
                "（镜头1属正常；其余情况请检查束目录是否被清理——日志的 项目束 行可查路径）", start
            )
        else:
            # 上游 spec 走查（纯台账比对，零 IO）：只为告警定量——哪些镜在
            # 当前规格下需要重跑。不再据此拒绝续接（见上方块注释）。
            stale_upstream = []
            for back in range(start - 1, -1, -1):
                back_entry = first_entries.get(str(back))
                if back_entry is None:
                    continue  # 从未跑过 ≠ 变更，无法证伪
                back_seed = int(seed) if seed_policy == "fixed" else int(seed) + back
                back_spec = bundle_mod.spec_hash(
                    plan, back, back_seed, _sampling_key_payload(),
                    bundle_mod.PASS_FIRST,
                )
                if back_entry.get("spec_hash") != back_spec:
                    stale_upstream.append(back + 1)
            prev_data = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_FIRST, start - 1,
                                     key=prev_entry.get("key"))
            pv, pa = (prev_data or {}).get("video"), (prev_data or {}).get("audio")
            expect_h = int(plan.get("height") or 0) // 16
            expect_w = int(plan.get("width") or 0) // 16
            if pv is None or pa is None or pv.ndim != 5 or pv.shape[3] != expect_h \
                    or pv.shape[4] != expect_w or pa.ndim != 4:
                logging.warning(
                    "[LKH3] 缓存：镜头%d 的上一镜尾部形状与当前画布不符（残量缓存），"
                    "放弃续接、本镜冷启动", start
                )
            else:
                previous_samples = comfy.nested_tensor.NestedTensor((pv, pa))
                if stale_upstream:
                    logging.warning(
                        "[LKH3] 缓存：镜头%d 起跑续接保留，但上游镜头 %s 的台账规格与当前"
                        "不符（条件开关翻转或参数改动后未重跑）——本镜以上一镜当前存储"
                        "内容为上文续接（接缝与成片一致）；这些上游镜重跑后，续接哈希链"
                        "会让下游自动重采。", start, stale_upstream
                    )
                else:
                    logging.info(
                        "[LKH3] 缓存：载入镜头%d 尾部作为起跑续接（接缝与整片一致）", start
                    )
                if sharpness_anchor and plan.get("video_vae") is not None:
                    # 子集起跑的锐度锚参考：整片跑里它来自上一镜【本次采样】的
                    # 末帧；起跑时上一镜不在本次运行，解码其存储窗口末帧。命中
                    # 镜的存储窗口与整片跑的输出逐位相同 → 参考图逐位一致 →
                    # 「子集采的镜 = 整片在该位置会采的镜」（键与内容双重等价）。
                    try:
                        with torch.no_grad():
                            _ptail = pv[..., -2:, :, :] if int(pv.shape[2]) >= 2 else pv
                            _pframes = plan["video_vae"].decode(_ptail)
                            if _pframes.ndim == 5:
                                _pframes = _pframes.reshape(-1, *_pframes.shape[-3:])
                            anchor_tail_image = _pframes[-1:].clamp(0.0, 1.0).detach().to("cpu")
                        logging.info(
                            "[LKH3] 缓存：镜头%d 起跑续接——上一镜存储尾帧已解码为锐度锚"
                            "参考（与整片跑同源同值）", start
                        )
                    except Exception as _err:
                        logging.warning(
                            "[LKH3] 镜头%d 起跑锐度锚参考解码失败（跳过）: %s", start, _err
                        )
                        anchor_tail_image = None

    # 进度条在回溯定起点之后建：回溯会扩大本轮区间，总步数按实际范围计。
    progress = None
    if getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True):
        progress = comfy.utils.ProgressBar(max(1, int(steps)) * max(1, end - start + 1))
    ledger = VramLedger("一跑")
    for index in range(start, end + 1):
        segment = plan["segments"][index]
        # Absolute per-shot offset (seed + global shot index): a subset run of
        # shot N reproduces the full-film run's seed for that shot.  Full-film
        # runs (start == 0) are bit-identical to the old range-relative form.
        seg_seed = int(seed) if seed_policy == "fixed" else int(seed) + index
        if logging.getLogger().isEnabledFor(logging.INFO):
            logging.info(
                "[LKH3] 镜头%d seed=%d policy=%s", index + 1, seg_seed, seed_policy,
            )

        # 出口锚点模式（续接来源=anchor）：续接源按【编辑区间】选择——
        #   本镜规格与台账一致（未编辑）→ carry = 锚点库原始尾部 → 键与首采一致
        #     → 缓存命中，编辑区间就此截断（区间外的镜零重采）；
        #   本镜规格已变（编辑区间内）→ carry = 上一镜【本次】输出尾部
        #     → 区间内部链式流动（被编辑的相邻几镜作为一段连贯新序列）。
        # 锚点是真实首采 latent（_carry_latent 消费的同一张量形态），采样过程与
        # chained 逐位一致；锚点文件写一次即不可变，区间重采不改写锚点。
        carry_samples = previous_samples
        hit = False
        cache_key = cache_spec = cache_carry = None
        samples = None
        if cache_on:
            cache_spec = bundle_mod.spec_hash(
                plan, index, seg_seed, _sampling_key_payload(),
                bundle_mod.PASS_FIRST,
            )
            _entry = first_entries.get(str(index)) or {}
            _spec_stable = _entry.get("spec_hash") == cache_spec
            _film_key = plan.get("film_key")
            if (str(plan.get("carry_source") or "chained").startswith("anchor")
                    and index > start and _spec_stable and previous_samples is not None):
                anchor_tail = bundle_mod.load_anchor_tail(bundle_dir, index - 1, film_key=_film_key)
                if anchor_tail is not None:
                    # 形状守卫（R1-B 发现2：锚点无身份键时代/外来目录的陈旧锚点）。
                    # 期望画布从 plan 推（与起跑续接守卫同口径）——此处不能引用
                    # `video`（run_long_video 无此变量，2026-11-20 用户实测 NameError）。
                    _exp_h = int(plan.get("height") or 0) // 16
                    _exp_w = int(plan.get("width") or 0) // 16
                    if (int(anchor_tail[0].shape[3]), int(anchor_tail[0].shape[4])) != (_exp_h, _exp_w):
                        logging.warning(
                            "[LKH3] 镜头%d 锚点画布 %dx%d 与当前 %dx%d 不符——当作缺失",
                            index + 1, anchor_tail[0].shape[4], anchor_tail[0].shape[3],
                            _exp_w, _exp_h,
                        )
                    # ledger 规则（R1-B 发现3：键在锚点尾哈希与链式整窗哈希间摆动
                    # → 编辑区间第二轮全 miss 且草稿被改写）：只在本镜台账记录的
                    # carry 就是该锚点（= 草稿时代以锚点续接生成）时才锚定——
                    # 编辑区间内的镜（台账=链式哈希）保持链式命中，区间语义跨轮稳定。
                    elif bundle_mod.pair_hash(*anchor_tail) == _entry.get("carry_hash"):
                        carry_samples = comfy.nested_tensor.NestedTensor(anchor_tail)
                        if logging.getLogger().isEnabledFor(logging.INFO):
                            logging.info("[LKH3] 镜头%d 续接 = 锚点库固定上文（未编辑：区间截断）", index + 1)
            if carry_samples is not None:
                pv, pa = carry_samples.unbind()
                cache_carry = bundle_mod.pair_hash(pv, pa)
            else:
                cache_carry = "none"
            cache_key = bundle_mod.key_of(cache_spec, cache_carry)
            entry = _entry
            if entry.get("key") == cache_key:
                cached_data = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_FIRST, index,
                                                   key=cache_key)
                if cached_data is not None:
                    samples = bundle_mod.wrap_samples(cached_data, entry.get("audio_mode"))
                    hit = True
                    if logging.getLogger().isEnabledFor(logging.INFO):
                        logging.info("[LKH3] 缓存命中：镜头%d（键 %s…）", index + 1, cache_key[:8])
            elif logging.getLogger().isEnabledFor(logging.INFO):
                logging.info(
                    "[LKH3] 缓存未命中：镜头%d（%s）", index + 1,
                    bundle_mod.miss_reason(
                        cache_manifest, bundle_mod.PASS_FIRST, index,
                        cache_key, cache_spec, cache_carry,
                    ),
                )

        bundle = None
        # force-build 特例（index == start）已移除：缓存命中的首镜不再强制
        # 构建条件化——TE 只在首个 miss 时懒加载（纯重跑队列零 TE）。
        if samples is None:
            if preview.get("index") == index and preview.get("bundle") is not None:
                bundle = preview["bundle"]
            elif index == start and prebuilt_bundle is not None:
                bundle = prebuilt_bundle
            else:
                if clip is None:
                    clip = _load_clip(plan)
                # No automatic previous-tail keyframe: continuation is carried in
                # latent space below, not as a first-frame conditioning image.
                conn = dict((plan.get("connected_by_segment") or {}).get(index + 1) or {})
                # Sharpening anchor: the previous shot's decoded last frame rides
                # as an EXTRA reference image AFTER the resolved ones (non-
                # destructive channel — never displaces panel/filename refs),
                # so the temporal attention matches sharpness against the real
                # previous-frame statistics instead of drifting soft hop over
                # hop.  The 9-image H3 cap is enforced inside the builder.
                ledger.begin(f"条件化(镜头{index + 1})")
                bundle = build_segment_bundle(
                    plan, index, first_frame_override=None, clip=clip,
                    connected=conn,
                    extra_ref_images=[anchor_tail_image] if sharpness_anchor and anchor_tail_image is not None else None,
                )
                ledger.end()
        if index == start and bundle is not None:
            # The conditioning output for downstream sampler chains: the first
            # executed shot's positive bundle (prompt + reference encoding).
            first_positive = bundle["positive"]
        if not hit and prebuild and release_clip and clip is not None and index == end:
            # Hoisted mode: every shot is built by now — release once.
            _release_clip(plan, clip)
            clip = None
        elif not hit and not prebuild and release_clip and clip is not None:
            # Lazy mode: release right after this shot's build (the historical
            # per-shot cycle — reload happens before the next shot's build).
            _release_clip(plan, clip)
            clip = None

        carry_t = carry_a = 0
        if hit:
            # 命中：跳过 LoRA 应用与采样。裁剪跨度按常量复算——与原跑
            # _carry_latent 的结果一致（模板形状相同、CARRY_* 为常量）。
            carried = bool(latent_continue and carry_samples is not None)
            if carried:
                pv, pa = carry_samples.unbind()
                sv, sa = samples["samples"].unbind()
                carry_t = min(CARRY_TOKENS, int(pv.shape[2]), int(sv.shape[2]))
                carry_a = min(CARRY_AUDIO_STEPS, int(pa.shape[-1]), int(sa.shape[-1]))
                carried = carry_t > 0
            seg_model = None
        else:
            # 无人值守自愈：权重预取瞬时失败 → 清理状态重试本镜（同种子确定性
            # 重生成，最多 2 次重试）。缓存落盘只发生在成功之后。
            for _attempt in range(3):
                try:
                    seg_model = _apply_model_loras(model, segment.get("loras") or [], lora_cache)
                    carried = bool(latent_continue and carry_samples is not None)
                    if carried:
                        bundle = dict(bundle)
                        bundle["av_latent"], carry_t, carry_a = _carry_latent(
                            carry_samples, bundle["av_latent"], context_noise=float(context_noise)
                        )
                        carried = carry_t > 0
                    _seg_v = nested_av_parts(bundle["av_latent"])[0]
                    ledger.begin(
                        f"一采(镜头{index + 1})",
                        tokens=int(_seg_v.shape[2]) * int(_seg_v.shape[3]) * int(_seg_v.shape[4]),
                    )
                    samples = _sample_bundle(
                        seg_model, bundle,
                        steps=int(steps), shift_video=float(shift_video), shift_audio=float(shift_audio),
                        sampler_name=sampler_name, scheduler=scheduler, seed=seg_seed, cfg=float(cfg),
                        progress=progress,
                        external_noise=external_noise, external_sigmas=external_sigmas,
                        external_sampler=external_sampler, schedule_tag=f"(一采镜头{index + 1})",
                    )
                    ledger.end()
                    del _seg_v
                    break
                except RuntimeError as e:
                    ledger.end()
                    if _attempt >= 2 or not _is_transient_prefetch_error(e):
                        raise
                    # aimdo 编译类错误（memory compile error / malloc_graph_abort）
                    # 在该装载序列上确定性复现——重试无意义，直接降级 malloc graph
                    # （模型装载回退普通路径）后重试。
                    if "aimdo" in str(e).lower() or "malloc_graph" in str(e).lower():
                        _degrade_aimdo_malloc_graph()
                    logging.warning(
                        "[LKH3] 镜头%d 遇到瞬时权重预取失败（%s）——清理编译状态后重试 %d/2",
                        index + 1, str(e)[:100], _attempt + 1,
                    )
                    try:
                        comfy.model_prefetch.cleanup_prefetch_queues()
                    except Exception:
                        pass  # 清理自身失败不掩盖重试机会
                    model_management.soft_empty_cache()
                    gc.collect()
            if cache_on:
                sv, sa = samples["samples"].unbind()
                if bundle_mod.save_segment(bundle_dir, bundle_mod.PASS_FIRST, index, sv, sa,
                                        key=cache_key):
                    bundle_mod.note_segment(
                        cache_manifest, bundle_mod.PASS_FIRST, index,
                        key=cache_key, spec_hash=cache_spec, carry_hash=cache_carry,
                        seed=seg_seed, audio_mode=samples.get("gh_h3_audio_mode"),
                    )
                    bundle_mod.save_manifest(bundle_dir, cache_manifest)
                    first_entries = cache_manifest.get(bundle_mod.PASS_FIRST) or {}
        if latent_continue:
            # 出口锚点落盘（写一次即不可变）：本镜输出的末 7 token/36 音频步 =
            # 下一镜续接的固定上文。缓存命中/重采两条路径都写（文件已存在时
            # save_anchor_tail 幂等跳过）——锚点库始终是首采内容。
            if cache_on and str(plan.get("carry_source") or "chained").startswith("anchor"):
                _av, _aa = samples["samples"].unbind()
                bundle_mod.save_anchor_tail(
                    bundle_dir, index,
                    _av[..., -CARRY_TOKENS:], _aa[..., -CARRY_AUDIO_STEPS:],
                    film_key=plan.get("film_key"),
                )
            # ``samples`` is the segment's output dict; carry its nested latent
            # tensor into the next segment.
            previous_samples = samples["samples"]
        if sharpness_anchor and index < end:
            # Decode this shot's LAST latent frame into pixels for the next
            # shot's sharpening anchor: a single tail-slice VAE decode, so the
            # next shot's temporal attention matches sharpness against the
            # real previous-frame statistics instead of drifting soft hop
            # over hop.
            try:
                with torch.no_grad():
                    _v = samples["samples"].unbind()[0]
                    _tail = _v[..., -2:, :, :] if int(_v.shape[2]) >= 2 else _v
                    _frames = plan["video_vae"].decode(_tail)
                    if _frames.ndim == 5:
                        _frames = _frames.reshape(-1, *_frames.shape[-3:])
                    anchor_tail_image = _frames[-1:].clamp(0.0, 1.0).detach().to("cpu")
                logging.info("[LKH3] 镜头%d 末帧已解码为下一镜锐度锚", index + 1)
            except Exception as _err:
                logging.warning("[LKH3] 镜头%d 末帧解码失败（锐度锚跳过）: %s", index + 1, _err)
                anchor_tail_image = None
        seg_video, seg_audio = nested_av_parts(samples)
        seg_vmask, seg_amask = _collapse_av_mask(samples)
        absolute_start = None
        # run 首段（index==start）不裁头：裁头是为「段间拼接 1:1」服务的——
        # run 输出的第一段若裁头，成片以裁剪跨度起步（起点相位 0、内容原生
        # 相位 2），解码网格错位 → 17 帧周期频闪（2026-11-20 实测定案，单镜
        # 与区间 run 同病）。改为首段整窗输出 + layout 记录 head_trim，
        # AVDecode 解码整窗（相位对齐）后裁掉头帧/头音频。首段整窗 ≡2、后续
        # 裁剪跨度 ≡0 → 后续段起点恒 ≡2 = 裁剪段期望相位，全链对齐（归纳
        # 可证）。后续段（index>start）照旧裁头（段间拼接 1:1 语义）。
        is_first_segment = (index == start)
        if carried and not is_first_segment:
            seg_video = seg_video[..., carry_t:, :, :]
            seg_audio = seg_audio[..., carry_a:]
            if seg_vmask is not None:
                seg_vmask = seg_vmask[..., carry_t:, :, :]
            if seg_amask is not None:
                seg_amask = seg_amask[..., carry_a:]

        if logging.getLogger().isEnabledFor(logging.INFO):
            # Audio energy profile (first/mid/last thirds) of what this shot
            # contributes to the film: distinguishes a wholly quiet shot
            # (generation variance, or the soundscape prompt asking for light
            # ambience) from a seam dip right after the carried audio head -
            # the two candidate causes of "audio comes and goes".
            with torch.no_grad():
                _a = seg_audio.detach().float()
                _n = _a.shape[-1]
                _thirds = (_a[..., :_n // 3], _a[..., _n // 3: 2 * _n // 3], _a[..., 2 * _n // 3:])
                logging.info(
                    "[LKH3] 镜头%d 音频能量(前/中/后)=%.3f/%.3f/%.3f 峰值=%.3f",
                    index + 1,
                    float(_thirds[0].std()), float(_thirds[1].std()), float(_thirds[2].std()),
                    float(_a.abs().max()),
                )

        if audio_mode is None:
            audio_mode = samples.get("gh_h3_audio_mode") or plan.get("audio_mode") or "native"
        # All-ones masks carry no information (an absent mask already means
        # "denoise everywhere" downstream), so drop the trivial ones instead of
        # storing a redundant full-size mask in the whole-video latent.
        if (
            seg_vmask is not None
            and not bool(torch.any(seg_vmask < 1.0).item())
            and (seg_amask is None or not bool(torch.any(seg_amask < 1.0).item()))
        ):
            seg_vmask = seg_amask = None
        # Keep CPU copies (slicing shares storage; copies release the GPU latent
        # at ``del samples``) for the whole-video latent output.  First-pass
        # copies are already head-trimmed for carried segments, so the packed
        # latent decodes 1:1 into the concatenated frames.
        collected.append({
            "segment": index + 1,
            "video": seg_video.detach().to("cpu"),
            "audio": seg_audio.detach().to("cpu"),
            "video_mask": None if seg_vmask is None else seg_vmask.detach().to("cpu"),
            "audio_mask": None if seg_amask is None else seg_amask.detach().to("cpu"),
            "cropped": bool(carried) and not is_first_segment,
            "_head_kept": bool(carried) and is_first_segment and carry_t > 0,
        })
        # No per-segment decode here: the packed AV latent is the node's output
        # and decoding happens in the downstream AV 解码 node.
        del samples, seg_model

        if free_between_segments:
            try:
                import comfy.model_management as model_management
                model_management.soft_empty_cache()
            except Exception:
                pass

    if not collected:
        raise RuntimeError("Long video sampler produced no segments.")
    ledger.end()  # 收尾未成对的尾段（如采样后的收尾路径）
    ledger.log_summary()
    av_latent_out = _assemble_whole_av_latent(collected, audio_mode, latent_continue, start, end, plan=plan)
    return av_latent_out, first_positive




def build_empty_plan_latent(plan, start, end):
    """Whole-range empty AV template with FULL per-shot token spans (no carry
    trims - the template predates sampling, so no carry heads exist to trim).

    Feeds contract nodes (双钟采样 / T8 sampler contracts) and
    SamplerCustomAdvanced's ``latent_image`` without depending on the
    sampler's own output, so external sampling recipes stay acyclic.  When
    this template's layout rides on an honest pass-1 tensor, the refine
    pass's layout-drift guard re-derives the true carried spans.
    """
    width, height = int(plan["width"]), int(plan["height"])
    videos = []
    audios = []
    entries = []
    video_offset = 0
    audio_offset = 0
    for index in range(start, end + 1):
        segment = plan["segments"][index]
        length = int(segment.get("length") or _media().calculate_length(segment["duration"]))
        latent, _frames = empty_av_latent(width, height, length)
        video, audio = nested_av_parts(latent)
        tokens = int(video.shape[2])
        audio_steps = int(audio.shape[-1])
        videos.append(video.detach().to("cpu"))
        audios.append(audio.detach().to("cpu"))
        entries.append({
            "segment": index + 1,
            "video_offset": video_offset,
            "video_tokens": tokens,
            "audio_offset": audio_offset,
            "audio_steps": audio_steps,
            "frames": _pixel_frames_from_latent_t(tokens),
        })
        video_offset += tokens
        audio_offset += audio_steps
    video = torch.cat(videos, dim=2)
    audio = torch.cat(audios, dim=-1)
    return {
        "samples": comfy.nested_tensor.NestedTensor((video, audio)),
        "gh_h3_audio_mode": str(plan.get("audio_mode") or "native"),
        "lk_layout": {
            "version": 1,
            "pass": "template",
            "latent_continue": bool(plan.get("latent_continue", True)),
            "range": {"start": start + 1, "end": end + 1},
            "video_hw": [int(video.shape[3]), int(video.shape[4])],
            "segments": entries,
        },
    }




class _SegmentedAVGuider:
    """GUIDER object for SamplerCustomAdvanced: owns the segmented long-video
    loop (per-shot conditioning + LoRA, latent continuation, seam noise) while
    the schedule and the seed come from the surrounding standard sampling
    primitives — the T8-style decomposition of the first pass.

    ``noise``/``latent_image`` handed in by SamplerCustomAdvanced are the
    whole-template artifacts of that composition; the loop builds its own
    per-shot templates and noise. The primitives that matter are the sigmas
    and the seed.  The SAMPLER deliberately does NOT flow in: the dual-clock
    euler bakes the audio-element count of the latent it was built on, so a
    whole-film contract sampler mis-splits every per-segment packed tensor —
    each segment rebuilds its own sampler instead (exactly what the original
    pack's per-segment loop does).  The contract sampler this node emits stays
    a wiring requirement of SamplerCustomAdvanced, nothing more.
    """

    def __init__(self, model_patcher, plan, *, steps, shift_video, shift_audio,
                 sampler_name, scheduler, seed_policy, context_noise,
                 release_clip, free_between_segments, video_vae, audio_vae, prebuilt,
                 model_tag=""):
        self.model_patcher = model_patcher
        self._plan = plan
        self._steps = int(steps)
        self._shift_video = float(shift_video)
        self._shift_audio = float(shift_audio)
        self._sampler_name = sampler_name or DEFAULT_SAMPLER_NAME
        self._scheduler = scheduler or DEFAULT_SCHEDULER_NAME
        self._seed_policy = seed_policy
        self._cfg = 1.0  # H3 is distillation-trained; cfg > 1 breaks the trajectory
        self._context_noise = float(context_noise)
        self._release_clip = bool(release_clip)
        self._free_between_segments = bool(free_between_segments)
        self._video_vae = video_vae
        self._audio_vae = audio_vae
        self._prebuilt = prebuilt
        self._model_tag = str(model_tag or "")

    def sample(self, noise, latent_image, sampler, sigmas,
               denoise_mask=None, callback=None, disable_pbar=False, seed=None):
        av_latent, _first_positive = run_long_video(
            self.model_patcher, self._plan,
            steps=self._steps, shift_video=self._shift_video, shift_audio=self._shift_audio,
            sampler_name=self._sampler_name, scheduler=self._scheduler,
            seed=int(seed) if seed is not None else 0,
            seed_policy=self._seed_policy, cfg=self._cfg,
            release_clip=self._release_clip, free_between_segments=self._free_between_segments,
            context_noise=self._context_noise,
            video_vae=self._video_vae, audio_vae=self._audio_vae,
            prebuilt=self._prebuilt,
            model_tag=self._model_tag,
            # The SCA sampler is the whole-film contract object; per-segment
            # dual-clock samplers must be rebuilt against each segment's own
            # audio length (see _external_sampler_for), so only the schedule
            # flows in from the primitives.
            external_noise=None, external_sigmas=sigmas, external_sampler=None,
        )
        return av_latent["samples"]


class MiniMaxH3SegmentGuiderGH(io.ComfyNode):
    # Never serve this node from the output cache: its cached payload embeds
    # the prebuilt shot-1 conditioning bundle (and the loaded clip object),
    # and reusing those across queues is the pipeline's cross-run state
    # channel.  Lanxi's integrated sampler rebuilt conditioning on every
    # queue; NOT_IDEMPOTENT restores that fresh-per-queue guarantee.
    NOT_IDEMPOTENT = True

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3SegmentGuider",
            display_name="MiniMax-H3 分段引导（LK）",
            category="LK/MiniMax H3 Integration",
            description=(
                "T8-style GUIDER for the first pass: owns the segmented loop "
                "(per-shot conditioning + LoRA, latent continuation) and emits its own "
                "SAMPLER / SIGMAS contract from the same steps/shifts recipe — one "
                "source of truth for the first-pass sampling.  Wire its three outputs "
                "(GUIDER/SAMPLER/SIGMAS) into SamplerCustomAdvanced, plus noise from "
                "any NOISE primitive and latent_image from the 空白AV模板."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Custom(SEGMENT_TYPE).Input("segments", display_name="segments"),
                io.Int.Input("steps", default=4, min=1, max=1000,
                             tooltip="一采步数。pika 官方配方 = 6 步（配合 pika LoRA 已实测参考相似 ~90%）；4 步截断调度（末步 σ0.8→0）会因轨迹分辨率不足使人脸细节解析不出来，表现为参考不像——先确认步数≥6 与 release_clip=false，再排查其它。步数蒸馏 LoRA 只在各自训练窗口内服从 conditioning，超过蒸馏步数 LoRA 先验会逐步压过 conditioning。"),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01),
                io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, step=0.01),
                io.Combo.Input("sampler_name", options=SAMPLER_OPTIONS, default=DEFAULT_SAMPLER_NAME,
                               tooltip="dual_clock_euler = 内置双钟欧拉；选标准采样器名（如 lcm）则切 comfy 原生 FLOW_AV 采样。厂商加速 LoRA 的官方采样器（如 Pika Flex 的 lcm）选标准名即可。"),
                io.Combo.Input(
                    "scheduler", options=SCHEDULER_OPTIONS, default=DEFAULT_SCHEDULER_NAME,
                    tooltip="调度表预设，仅当下方 sigmas 未外接时生效。厂商专用调度（如 Pika Flex 的专用 Sigma）不要依赖预设——把它的 Sigma 值放进 ManualSigmas 等节点、接到 SamplerCustomAdvanced 的 sigmas 输入，本包按原样逐镜使用，未来换 LoRA 只改画布不改包。",
                ),
                io.Combo.Input("seed_policy", options=["increment", "fixed"], default="fixed",
                               tooltip="increment = 每镜种子+1；fixed = 全部镜头同一种子。基础种子来自 SamplerCustomAdvanced 的噪声原语（RandomNoise 的种子）。"),
                io.Float.Input("context_noise", default=0.1, min=0.0, max=1.0, step=0.05,
                               tooltip="接缝处对续接上下文帧轻度重加噪（推荐 0.1–0.15）：采样器对缝部轻度重净，长片不易缓慢劣化。0 完全保留上一镜尾帧。"),
                io.Boolean.Input(
                    "release_clip", default=False, advanced=True,
                    tooltip="保持关闭（默认）：卸载后重新装载 int8 量化的 32B 文本编码器，热重载的量化状态与首次不一致，参考嵌入会退化——表现为首轮参考正常、后续排队参考丢失。开启仅省显存，代价是参考稳定性。",
                ),
                io.Boolean.Input("free_between_segments", default=True, advanced=True),
                io.Custom(RUNTIME_TYPE).Input(
                    "runtime", optional=True, display_name="解码设置",
                    tooltip="CLIP + 视频/音频 VAE 捆绑 — 从 长视频编排 的 解码设置 连一根线即可。未连接时按模型设置名字加载。",
                ),
            ],
            outputs=[
                io.Guider.Output(
                    display_name="GUIDER",
                    tooltip="分段引导对象 — 接 SamplerCustomAdvanced 的 guider。",
                ),
                io.Sampler.Output(
                    "sampler", display_name="sampler",
                    tooltip="与本节点 steps/shifts 配套的一采 SAMPLER — 接 SamplerCustomAdvanced 的 sampler。",
                ),
                io.Sigmas.Output(
                    "sigmas", display_name="sigmas",
                    tooltip="与本节点 steps/shifts/scheduler 配套的一采调度表 — 接 SamplerCustomAdvanced 的 sigmas。",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, segments, steps, shift_video, shift_audio,
                sampler_name, scheduler,
                seed_policy, context_noise,
                release_clip=False, free_between_segments=True,
                runtime=None, model_tag=""):
        plan = segments
        if not isinstance(plan, dict) or not plan.get("segments"):
            raise ValueError("Connect the storyboard node's 'segments' output to the segment guider.")
        clip, video_vae, audio_vae = runtime_parts(runtime)
        if clip is not None:
            plan["clip"] = clip
        if video_vae is not None:
            plan["video_vae"] = video_vae
        if audio_vae is not None:
            plan["audio_vae"] = audio_vae
        start = int(plan["range"]["start"]) - 1
        end = int(plan["range"]["end"]) - 1
        # 首镜条件化不再在此预构建：TE（25.3GB，纯重跑队列完全用不到）的加载
        # 推迟到采样循环内首个缓存 miss 时懒加载——纯重跑/全命中队列完全不碰
        # TE。首镜命中时循环也不再强制构建（force-build 分支已放开）。
        guider = _SegmentedAVGuider(
            model, plan,
            steps=steps, shift_video=shift_video, shift_audio=shift_audio,
            sampler_name=sampler_name, scheduler=scheduler,
            seed_policy=seed_policy, context_noise=context_noise,
            release_clip=release_clip, free_between_segments=free_between_segments,
            video_vae=video_vae, audio_vae=audio_vae,
            prebuilt=None,
            model_tag=model_tag,
        )
        # The sampler contract is built HERE from the same steps/shifts recipe
        # the loop uses — one source of truth, no separate contract node whose
        # widgets could drift out of sync.
        _contract_model, contract_sampler, contract_sigmas = setup_dual_clock_sampling_gh(
            model, build_empty_plan_latent(plan, start, end),
            int(steps), float(shift_video), float(shift_audio),
            sampler_name or DEFAULT_SAMPLER_NAME, scheduler or DEFAULT_SCHEDULER_NAME,
        )
        return io.NodeOutput(guider, contract_sampler, contract_sigmas)




def run_refine_segments(model, segments, refined_latent, *, base_steps, coarse_steps,
                        shift_video, shift_audio, sampler_name, scheduler, seed,
                        seed_policy, cfg, release_clip, free_between_segments,
                        audio_policy="keep", clip=None, video_vae=None,
                        audio_vae=None, external_sigmas=None, external_noise=None,
                        external_sampler=None, carry_source="anchor",
                        context_noise=0.15, refine_entry_sigma=0.30,
                        refine_schedule="native_tail", carry_blend=0.5,
                        model_tag=""):
    """Segmented HD second pass: refine an upscaled whole-film AV latent one
    shot at a time.

    This is the long-video equivalent of the T8 two-pass HIGH stage.  The
    first pass already made the film continuous, so there is no carry here —
    each shot's span is sliced from the upscaled latent by ``lk_layout``,
    re-conditioned at the UPSCALED canvas (references re-encoded in HD, the
    HIGH-conditioning equivalent), sampled with the per-shot LoRA set and the
    refine schedule, and the spans are concatenated back.  With
    ``audio_policy="keep"`` the first pass's audio is composited back
    verbatim (the T8 ``legacy_policy`` equivalent) — audio is
    resolution-independent, so the second pass must not rewrite it.

    The refine schedule is computed internally as the tail of the full
    ``base_steps`` schedule split at ``coarse_steps`` (9/4 -> 5 refine steps,
    matching the T8 ParityPlan) when no external sigmas are wired.
    """
    plan = segments
    if not isinstance(plan, dict) or not plan.get("segments"):
        raise ValueError("Connect the storyboard node's 'segments' output to the refine node.")
    if not getattr(refined_latent.get("samples", None), "is_nested", False):
        raise ValueError("二跑精修需要放大后的嵌套 AV 潜空间（来自 AV潜空间放大 / 学习型放大器）。")
    # Combo 值守卫：旧画布按位置回填后 combo 槽可能落到别的类型的值（实测 v14
    # 存档 refine_schedule=0.5 / context_noise="native_tail"），错误值会静默改写
    # 精修调度——与浮点输入的 _finite_clamp 同款防御，非法值回退默认并告警。
    if refine_schedule not in ("native_tail", "absolute_linear"):
        logging.warning(
            "[LKH3] 精修调度收到非法值 %r（旧画布控件错位的典型症状），回退 native_tail。"
            "请在画布上重新选择一次 精修调度 以固化控件值。", refine_schedule)
        refine_schedule = "native_tail"
    if carry_source not in ("anchor", "chained", "hybrid", "none"):
        logging.warning(
            "[LKH3] 接缝来源收到非法值 %r，回退 anchor。"
            "请在画布上重新选择一次 接缝来源 以固化控件值。", carry_source)
        carry_source = "anchor"
    if audio_policy not in ("keep", "regenerate"):
        logging.warning(
            "[LKH3] 音频策略收到非法值 %r，回退 keep。"
            "请在画布上重新选择一次 音频策略 以固化控件值。", audio_policy)
        audio_policy = "keep"

    # Stale-canvas guard: misaligned widget slots can deliver NaN/garbage into
    # these floats (a NaN context_noise poisons carry masks, a NaN/1.0 entry
    # silently turns the polish into a full regeneration).  Fall back to
    # defaults instead of propagating.
    context_noise = _finite_clamp(context_noise, 0.15, 0.0, 1.0)
    refine_entry_sigma = _finite_clamp(refine_entry_sigma, 0.30, 0.02, 1.0)
    carry_blend = _finite_clamp(carry_blend, 0.5, 0.0, 1.0)
    carry_desc = (
        f"hybrid(blend={carry_blend:.2f})" if carry_source == "hybrid" else carry_source
    )
    _degrade_aimdo_malloc_graph()
    # 外接 SIGMAS 时 base/coarse 控件不参与调度（实际步数 = 外接 σ 表长度-1）
    # ——日志写实际生效值防误导（与一跑启动行同款，2026-11-20 用户反馈）。
    if external_sigmas is not None:
        _steps_desc = f"步数={len(external_sigmas) - 1}(外接调度)"
    else:
        _steps_desc = f"base={int(base_steps)} coarse={int(coarse_steps)}"
    logging.info(
        "[LKH3] 二跑精修启动: 镜头%d-%d %s denoise=%.2f 续接=%s "
        "release_clip=%s audio=%s | 潜空间形状=%s",
        int(plan["range"]["start"]), int(plan["range"]["end"]),
        _steps_desc, float(refine_entry_sigma), carry_desc,
        bool(release_clip), audio_policy,
        tuple(refined_latent["samples"].shape) if hasattr(refined_latent["samples"], "shape") else "nested",
    )
    video, audio = nested_av_parts(refined_latent)
    layout = refined_latent.get("lk_layout") or {}
    entries = layout.get("segments") or []
    start = int(plan["range"]["start"]) - 1
    end = int(plan["range"]["end"]) - 1
    span_count = end - start + 1
    if len(entries) < span_count:
        raise ValueError(
            f"放大后的潜空间布局只有 {len(entries)} 个镜头段，但计划范围需要 {span_count} 段——"
            "av_latent 必须来自同一分段计划的一采输出放大。"
        )

    # Layout sanity: full-duration per-shot token spans (missing pass-1's carry
    # trims of CARRY_TOKENS / CARRY_AUDIO_STEPS per carried shot) ride in when a
    # contract-template latent (build_empty_plan_latent) or any legacy layout
    # replaces an honest pass-1 output - the AV upscalers pass layout through
    # untouched, so the drift always originates upstream of them.  Slicing by
    # those sizes misaligns every shot after the first - the second shot's
    # window swallows the next shot's head tokens, the third loses its own -
    # which shows up as duplicated/dropped frames at every seam (the
    # "flicker") while sums drift off the actual tensor.  Detect the drift and
    # rebuild the true spans; an honest layout passes through untouched.
    if plan.get("latent_continue", True) and len(entries) > 1:
        span_sum = sum(int(e.get("video_tokens") or 0) for e in entries)
        audio_sum = sum(int(e.get("audio_steps") or 0) for e in entries)
        if span_sum != int(video.shape[2]) or audio_sum != int(audio.shape[-1]):
            rebuilt = []
            v_cursor = a_cursor = 0
            for i, e in enumerate(entries):
                v_tokens = int(e.get("video_tokens") or 0) - (CARRY_TOKENS if i > 0 else 0)
                a_steps = int(e.get("audio_steps") or 0) - (CARRY_AUDIO_STEPS if i > 0 else 0)
                v_tokens = max(1, v_tokens)
                a_steps = max(1, a_steps)
                rebuilt.append({
                    **e,
                    "video_offset": v_cursor, "video_tokens": v_tokens,
                    "audio_offset": a_cursor, "audio_steps": a_steps,
                })
                v_cursor += v_tokens
                a_cursor += a_steps
            logging.warning(
                "[LKH3] 布局跨度与实际影片不符(视频 %d vs %d / 音频 %d vs %d)——"
                "布局携带的是每镜全时长跨度（缺少一采续接裁剪），已按裁剪重推真实跨度: %s",
                span_sum, int(video.shape[2]), audio_sum, int(audio.shape[-1]),
                [e["video_tokens"] for e in rebuilt],
            )
            entries = rebuilt

    # Identity shortcut: at denoise <= 0.05 the refine re-noises ~5% and steps
    # straight back — indistinguishable from the input while still paying for
    # model loading, CLIP conditioning and per-shot sampling.  Skip all of it
    # and hand the (layout-corrected) upscaled latent through unchanged.
    # Never triggers when external sigmas are wired - a user-owned schedule
    # (e.g. a T8 ParityPlan tail) must run even at a tiny widget denoise.
    if (external_sigmas is None and refine_schedule != "native_tail"
            and float(refine_entry_sigma) <= 0.05):
        out = {
            "samples": refined_latent["samples"],
            "gh_h3_audio_mode": refined_latent.get("gh_h3_audio_mode")
            or plan.get("audio_mode") or "native",
            "lk_layout": {
                "version": 1,
                "pass": "second-identity",
                "latent_continue": bool(plan.get("latent_continue", True)),
                "range": {"start": start + 1, "end": end + 1},
                "video_hw": [int(video.shape[3]), int(video.shape[4])],
                "segments": [
                    {
                        "segment": start + 1 + i,
                        "video_offset": int(e["video_offset"]),
                        "video_tokens": int(e["video_tokens"]),
                        "audio_offset": int(e["audio_offset"]),
                        "audio_steps": int(e["audio_steps"]),
                        "frames": _pixel_frames_from_latent_t(int(e["video_tokens"])),
                    }
                    for i, e in enumerate(entries[start:end + 1])
                ],
            },
        }
        logging.info(
            "[LKH3] 精修恒等跳过: denoise=%.2f ≤ 0.05 —— 直接返回放大潜空间（布局已校正）",
            float(refine_entry_sigma),
        )
        return out, None

    # Per-shot conditioning must be built at the UPSCALED canvas so the
    # reference images re-encode in HD (the HIGH-conditioning equivalent).
    height = int(video.shape[3]) * 16
    width = int(video.shape[4]) * 16
    plan = dict(plan)
    plan["width"] = width
    plan["height"] = height
    if clip is not None:
        plan["clip"] = clip
    if video_vae is not None:
        plan["video_vae"] = video_vae
    if audio_vae is not None:
        plan["audio_vae"] = audio_vae
    if external_noise is not None:
        # comfy-core noise objects bake their own seed; honor it as the base
        # seed for the per-shot noise split instead of the widget value.
        obj_seed = getattr(external_noise, "seed", None)
        if isinstance(obj_seed, int):
            seed = obj_seed

    if external_sigmas is None:
        refine_steps = max(1, int(base_steps) - max(1, min(int(coarse_steps), int(base_steps) - 1)))
        entry = max(0.02, min(1.0, float(refine_entry_sigma)))
        if refine_schedule == "native_tail":
            # T8 验收配方（Published LBH schedule 9/4/5）：与一跑同一份 base
            # 网格从 coarse_steps 截断的尾部——精修全程落在蒸馏 LoRA 的训练
            # 网格上（网格对齐，无 OOD），入口 σ = 网格第 coarse 步
            # （9/4 → σ≈0.57 起，重雕预算充足）。此模式忽略 refine_entry_sigma。
            total_steps = max(int(base_steps), refine_steps + 1)
            model_sampling = _make_sampling(
                model, model.get_model_object("model_sampling"),
                float(shift_video), float(shift_audio), False,
            )
            full_grid = comfy.samplers.calculate_sigmas(
                model_sampling, "simple", total_steps
            ).float().cpu()
            split = max(1, min(int(coarse_steps), len(full_grid) - 2))
            external_sigmas = full_grid[split:]
            refine_steps = len(external_sigmas) - 1
        elif entry < 0.999:
            # entry IS the entrance sigma: an absolute linear ramp entry -> 0.
            # The T8 "BasicScheduler(simple, N, denoise d)" tail mapping is
            # grid-dependent — on the pika shift-12 grid a "denoise 0.30" tail
            # of a 13-step schedule silently enters at sigma ~0.84 (the high
            # shift packs sigma into the top of the schedule), turning the
            # second pass into a near-full regeneration.  That regeneration
            # sits outside a distilled/acceleration LoRA's trained grid, whose
            # prior then overrides conditioning and washes out reference
            # identity.  The absolute ramp keeps the entrance exactly where
            # the widget says (0.30 lands right at the pika grid's own
            # 0.333 low-sigma step), so the refine stays the gentle polish
            # the T8 recipe intends regardless of shift.
            external_sigmas = torch.linspace(entry, 0.0, refine_steps + 1).float().cpu()
        else:
            # 1.0 = full regeneration semantics: the legacy truncated shift
            # schedule (the pre-T8 9/4 behavior, entry at sigma ~0.94).
            total = max(refine_steps + 1, int(round(refine_steps / entry)))
            model_sampling = _make_sampling(
                model, model.get_model_object("model_sampling"),
                float(shift_video), float(shift_audio), False,
            )
            full = comfy.samplers.calculate_sigmas(model_sampling, "simple", total).float().cpu()
            external_sigmas = full[-(refine_steps + 1):]

    lora_cache = _lora_cache()
    clip_obj = plan.get("clip")
    progress = None
    if getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True):
        progress = comfy.utils.ProgressBar(max(1, int(base_steps) - max(1, int(coarse_steps))) * max(1, span_count))
    collected = []
    audio_mode = None
    first_positive = None
    previous_samples = None
    # ONE global noise field over the whole film (T8 global noise policy):
    # every window's noise is a positional slice of this same field, so
    # neighboring chunks' reconstructions stay correlated instead of being
    # independent draws that clash at the seams.
    g_video, g_audio = _make_noise(refined_latent.get("samples"), seed).unbind()

    # Conditioning builds are LAZY (the pre-4fe6157 behavior, verified for
    # reference adherence): each window builds right before it samples with
    # the historical CLIP unload/reload cycle between windows.  The template's
    # zero latent is dead weight (every window replaces its samples with the
    # upscaled slice), so drop it right after each build.

    # 二跑分段缓存（项目束，同一跑 的开关；键额外含一跑本段切片 hash）。
    bundle_dir = plan.get("bundle_dir")
    cache_on = bool(plan.get("cache_enabled")) and bool(bundle_dir)
    if cache_on:
        # 与一跑同款可见性：束路径每轮必打（防 project_dir 摇摆静默换账本）。
        logging.info("[LKH3] 精修项目束：%s", bundle_dir)
    cache_manifest = None
    second_entries = {}
    if cache_on:
        cache_manifest = bundle_mod.load_manifest(bundle_dir) or {}
        second_entries = cache_manifest.get(bundle_mod.PASS_SECOND) or {}
    ledger = VramLedger("精修")

    _t_film = time.perf_counter()

    # ── 阶段A：单次 TE 常驻，预构建全部镜头条件 ─────────────────────────────
    # 旧循环每镜 TE↔DiT 互相挤出（条件构建把 DiT 挤出显存，采样再把它换回来），
    # 每镜白付一次 20GB+ 级模型重载。两阶段化：TE 只载一次、N 镜条件一次构建
    # 完，再进入纯采样阶段（DiT 载入后不再被 TE 挤出）。预构建的 bundle 是本
    # 函数局部变量——任务结束即释放，不存在跨任务缓存。
    prebuilt = {}
    anchor_hits = {}
    anchor_keys = {}
    cond_times = {}
    _t_pre = time.perf_counter()
    if clip_obj is None:
        clip_obj = _load_clip(plan)
    # try/finally：任意镜头预构建抛错时 TE 仍被释放，量化 32B 文本编码器
    # 不得滞留显存拖垮后续节点。
    try:
        for index in range(start, end + 1):
            entry_a = entries[index - start]
            seg_seed_a = int(seed) if seed_policy == "fixed" else int(seed) + index
            if cache_on and carry_source == "anchor":
                # anchor 的 carry 哈希恒为 "anchor"，命中可在预构建前判定并跳过
                # 条件构建；chained/hybrid 的键依赖上一镜输出，只能在采样阶段判定
                #（届时该镜的预构建可能白做——接受，正确性不受影响）。
                v0a, vta = int(entry_a["video_offset"]), int(entry_a["video_tokens"])
                a0a, ata = int(entry_a["audio_offset"]), int(entry_a["audio_steps"])
                sv_a = video[..., v0a:v0a + vta, :, :]
                sa_a = audio[..., a0a:a0a + ata]
                spec_a = bundle_mod.spec_hash(
                    plan, index, seg_seed_a,
                    {"base_steps": int(base_steps), "coarse_steps": int(coarse_steps),
                     "sampler_name": sampler_name, "scheduler": DEFAULT_SCHEDULER_NAME,
                     "refine_entry_sigma": float(refine_entry_sigma),
                     "refine_schedule": refine_schedule,
                     "context_noise": float(context_noise),
                 "carry_source": carry_source, "audio_policy": audio_policy,
                 # hybrid 的混合比例影响输出，必须进键（其余模式忽略该值）。
                 "carry_blend": float(carry_blend),
                 # 模型经 io.Model 连线后检查点/外接 LoRA 变更不可见——用户以
                 # model_tag 主动声明，非空才进键。
                 "model_tag": str(model_tag or "") or None,
                 "shift_video": float(shift_video), "shift_audio": float(shift_audio)},
                    bundle_mod.PASS_SECOND,
                ) + ":" + bundle_mod.pair_hash(sv_a, sa_a)
                key_a = bundle_mod.key_of(spec_a, "anchor")
                anchor_keys[index] = (key_a, spec_a)
                centry_a = second_entries.get(str(index)) or {}
                if centry_a.get("key") == key_a:
                    cached_a = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_SECOND, index,
                                                key=key_a)
                    if cached_a is not None:
                        anchor_hits[index] = cached_a
                        if logging.getLogger().isEnabledFor(logging.INFO):
                            logging.info("[LKH3] 二跑缓存命中：镜头%d（键 %s…，预构建前判定）", index + 1, key_a[:8])
                        continue
            tb = time.perf_counter()
            ledger.begin(f"条件化(镜头{index + 1})")
            bundle = build_segment_bundle(
                plan, index, first_frame_override=None, clip=clip_obj,
                connected=(plan.get("connected_by_segment") or {}).get(index + 1),
            )
            ledger.end()
            bundle["av_latent"].pop("samples", None)
            prebuilt[index] = bundle
            cond_times[index] = time.perf_counter() - tb
            if logging.getLogger().isEnabledFor(logging.INFO):
                logging.info("[LKH3] 二跑预构建镜头%d 条件=%.1fs", index + 1, cond_times[index])
    finally:
        if release_clip and clip_obj is not None:
            _release_clip(plan, clip_obj)
            clip_obj = None
    if logging.getLogger().isEnabledFor(logging.INFO):
        logging.info(
            "[LKH3] 二跑预构建完成: %d 镜构建 + %d 镜命中 耗时=%.1fs —— 采样阶段 TE 不再载入",
            len(prebuilt), len(anchor_hits), time.perf_counter() - _t_pre,
        )

    # ── 阶段B：纯采样（DiT 常驻，无 TE 载入打断）────────────────────────────
    for index in range(start, end + 1):
        t_shot = time.perf_counter()
        entry = entries[index - start]
        v0, vt = int(entry["video_offset"]), int(entry["video_tokens"])
        a0, at = int(entry["audio_offset"]), int(entry["audio_steps"])
        seg_video = video[..., v0:v0 + vt, :, :]
        seg_audio = audio[..., a0:a0 + at]

        # Same absolute offset as the first pass (subset runs reproduce the
        # full-film seeds; policy is hardcoded "fixed" today, so this branch
        # is consistency-only).
        seg_seed = int(seed) if seed_policy == "fixed" else int(seed) + index
        t_cond = cond_times.get(index, 0.0)

        # 阶段A判定的 anchor 命中：直接回填缓存段（零采样）。
        if index in anchor_hits:
            cached_a = anchor_hits[index]
            if index == start:
                # 首镜命中时 Phase A 走 continue 分支，prebuilt 里没有它；
                # first_positive 只是伴随返回值（节点单输出口，调用方丢弃）。
                first_positive = prebuilt[start]["positive"] if start in prebuilt else None
            if logging.getLogger().isEnabledFor(logging.INFO):
                logging.info("[LKH3] 精修镜头%d: 缓存命中（预构建前判定，零采样）", index + 1)
            collected.append({
                "segment": index + 1,
                "video": cached_a["video"].detach().to("cpu"),
                "audio": cached_a["audio"].detach().to("cpu"),
            })
            previous_samples = comfy.nested_tensor.NestedTensor(
                (cached_a["video"], cached_a["audio"])
            )
            continue

        bundle = prebuilt[index]

        # chained/hybrid 的缓存键依赖上一镜精修输出——只能在采样阶段判定。
        # anchor 模式的键已在阶段A判定（anchor_keys），此处复用于保存。
        cache_key = None
        cache_spec = None
        cache_carry = "none"
        if cache_on:
            if carry_source == "anchor":
                cache_carry = "anchor"
                cache_key, cache_spec = anchor_keys[index]
            else:
                cache_carry = (
                    bundle_mod.pair_hash(*previous_samples.unbind())
                    if previous_samples is not None else "none"
                )
                cache_spec = bundle_mod.spec_hash(
                    plan, index, seg_seed,
                    {"base_steps": int(base_steps), "coarse_steps": int(coarse_steps),
                     "sampler_name": sampler_name, "scheduler": DEFAULT_SCHEDULER_NAME,
                     "refine_entry_sigma": float(refine_entry_sigma),
                     "refine_schedule": refine_schedule,
                     "context_noise": float(context_noise),
                     "carry_source": carry_source, "audio_policy": audio_policy,
                     "carry_blend": float(carry_blend),
                     "model_tag": str(model_tag or "") or None,
                     "shift_video": float(shift_video), "shift_audio": float(shift_audio)},
                    bundle_mod.PASS_SECOND,
                ) + ":" + bundle_mod.pair_hash(seg_video, seg_audio)
                cache_key = bundle_mod.key_of(cache_spec, cache_carry)
                centry = second_entries.get(str(index)) or {}
                if centry.get("key") == cache_key:
                    cached = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_SECOND, index,
                                              key=cache_key)
                    if cached is not None:
                        if logging.getLogger().isEnabledFor(logging.INFO):
                            logging.info("[LKH3] 二跑缓存命中：镜头%d（键 %s…）", index + 1, cache_key[:8])
                        collected.append({
                            "segment": index + 1,
                            "video": cached["video"].detach().to("cpu"),
                            "audio": cached["audio"].detach().to("cpu"),
                        })
                        # chained 模式的下游续接：裁剪后的输出尾部与整跑等价。
                        previous_samples = comfy.nested_tensor.NestedTensor(
                            (cached["video"], cached["audio"])
                        )
                        continue
        if index == start:
            first_positive = bundle["positive"]
        _t_samp = time.perf_counter()

        # Swap the template's samples for this shot's slice of the upscaled
        # film; the template's metadata (audio mode, keyframe bookkeeping)
        # stays so the sampler contract sees a consistent latent.
        seg_latent = dict(bundle["av_latent"])
        seg_latent["samples"] = comfy.nested_tensor.NestedTensor((seg_video, seg_audio))

        # Carry the previous shot's tail as an EXTENDED window head
        # ([prev tail | own span], head locked at denoise-mask 0).  Unlike
        # pass 1's overwrite-style carry this must not consume the shot's own
        # tokens - the upscaled layout's span sizes are fixed and the assembled
        # film has to match them 1:1.  Per-shot windows otherwise refine blind,
        # and a high refine sigma re-asserts each shot's own prompt, breaking
        # the cross-shot continuity pass 1 established.
        #
        # ``carry_source`` picks where the head comes from:
        # * "anchor"  - the previous shot's tail sliced from the UPSCALED
        #   first-pass latent (fixed quality level).  The carried CONTENT is
        #   identical in both modes - the previous shot's last frames; per-shot
        #   references never enter the carry - so multi-reference films are
        #   unaffected.  What changes is that the context quality no longer
        #   depends on how the previous REFINED shots went, so pass-2 quality
        #   cannot drift hop over hop (an 8-shot film refines every shot
        #   against the same anchor instead of a 7-link quality chain).
        # * "chained" - the previous shot's REFINED output (pre-anchor
        #   behavior): the seam continues from exactly what the final film
        #   shows there, at the cost of chaining every shot's quality to the
        #   accumulated state of all previous refine hops.
        carry_t = carry_a = 0
        head_video = head_audio = None
        tokens = audio_steps = 0
        if carry_source == "anchor" and index > start:
            prev_entry = entries[index - 1 - start]
            tokens = min(CARRY_TOKENS, int(prev_entry["video_tokens"]))
            # The audio head is carried EVEN with audio_policy="keep": H3
            # generates video and audio jointly and aligns them positionally
            # within the window, so a video head without the matching audio
            # head desyncs the streams by ~CARRY_FRAMES for every shot after
            # the first (the model then denoises video against soundtrack that
            # belongs ~1s later - lip/eye jitter and flicker).  The carried
            # audio is locked at denoise-mask 0 and the output audio is still
            # replaced by the first pass's own span below, so the film's
            # soundtrack stays verbatim.
            audio_steps = min(CARRY_AUDIO_STEPS, int(prev_entry["audio_steps"]))
            if tokens > 0:
                pv0, pvt = int(prev_entry["video_offset"]), int(prev_entry["video_tokens"])
                pa0, pat = int(prev_entry["audio_offset"]), int(prev_entry["audio_steps"])
                # video is [B, C, T, H, W] - time is dim 2, so the tail slice
                # needs the explicit trailing dims (unlike the audio part,
                # whose [B, C, F, T] layout keeps time in the LAST dim).
                head_video = video[..., pv0 + pvt - tokens:pv0 + pvt, :, :]
                head_audio = (
                    audio[..., pa0 + pat - audio_steps:pa0 + pat]
                    if audio_steps > 0 else None
                )
        elif carry_source == "chained" and previous_samples is not None:
            prev_video, prev_audio = previous_samples.unbind()
            tokens = min(CARRY_TOKENS, int(prev_video.shape[2]))
            # See the anchor branch: the audio head is required for model-side
            # A/V alignment even when the output audio is kept verbatim.
            audio_steps = min(CARRY_AUDIO_STEPS, int(prev_audio.shape[-1]))
            if tokens > 0:
                head_video = prev_video[..., -tokens:, :, :]
                head_audio = prev_audio[..., -audio_steps:] if audio_steps > 0 else None
        elif carry_source == "hybrid" and index > start and previous_samples is not None:
            # Both heads describe the SAME film region (the previous shot's
            # tail): anchor = the upscaled pass-1 latent (fixed quality, no
            # hop drift), chained = the previous REFINED output (seam
            # continuity).  Convex blend keeps partial continuity while
            # bounding generational drift to blend**N over the film
            # (blend=1.0 -> pure chained, 0.0 -> pure anchor).
            prev_entry = entries[index - 1 - start]
            tokens = min(CARRY_TOKENS, int(prev_entry["video_tokens"]))
            audio_steps = min(CARRY_AUDIO_STEPS, int(prev_entry["audio_steps"]))
            if tokens > 0:
                pv0, pvt = int(prev_entry["video_offset"]), int(prev_entry["video_tokens"])
                pa0, pat = int(prev_entry["audio_offset"]), int(prev_entry["audio_steps"])
                anchor_v = video[..., pv0 + pvt - tokens:pv0 + pvt, :, :].to(seg_video)
                anchor_a = (
                    audio[..., pa0 + pat - audio_steps:pa0 + pat].to(seg_audio)
                    if audio_steps > 0 else None
                )
                prev_video, prev_audio = previous_samples.unbind()
                chain_v = prev_video[..., -tokens:, :, :].to(seg_video)
                chain_a = (
                    prev_audio[..., -audio_steps:].to(seg_audio)
                    if audio_steps > 0 else None
                )
                _b = float(carry_blend)
                head_video = _b * chain_v + (1.0 - _b) * anchor_v
                if anchor_a is not None and chain_a is not None:
                    head_audio = _b * chain_a + (1.0 - _b) * anchor_a
                elif chain_a is not None:
                    head_audio = chain_a
                else:
                    head_audio = anchor_a
        if head_video is not None:
            window_video = torch.cat([head_video.to(seg_video), seg_video], dim=2)
            window_audio = (
                torch.cat([head_audio.to(seg_audio), seg_audio], dim=-1)
                if head_audio is not None else seg_audio
            )
            carry_t, carry_a = tokens, audio_steps
        else:
            window_video = seg_video
            window_audio = seg_audio
        video_mask = torch.ones(
            (1, 1, window_video.shape[2], window_video.shape[3], window_video.shape[4]),
            device=window_video.device, dtype=torch.float32,
        )
        if carry_t > 0:
            # The head must NOT be hard-locked at 0: the refine pass starts at
            # sigma[coarse] (mid-schedule), and a zero-noise head amid a
            # half-noisy span is an out-of-distribution input for the temporal
            # attention.  context_noise keeps the head lightly noised so it
            # stays in-distribution; the head is trimmed from the output, so
            # this only affects what the model sees.
            video_mask[..., :tokens, :, :] = max(0.0, min(1.0, float(context_noise)))
        if audio_policy == "keep":
            # Lock the ENTIRE audio stream, not just the head: the soundtrack
            # is kept verbatim anyway, so re-noising and re-denoising the audio
            # span through the refine schedule only churns the joint window's
            # conditioning - the video would be denoised against an audio
            # stream whose noise level changes every step, a frame-to-frame
            # color/texture drift suspect.  A fully locked audio latent is
            # exactly the model's trained lock_source mode.
            audio_mask = torch.zeros(
                (1, 1, window_audio.shape[2], window_audio.shape[3]),
                device=window_audio.device, dtype=torch.float32,
            )
        else:
            audio_mask = torch.ones(
                (1, 1, window_audio.shape[2], window_audio.shape[3]),
                device=window_audio.device, dtype=torch.float32,
            )
            if carry_a > 0:
                audio_mask[..., :carry_a] = 0.0
        seg_latent = dict(seg_latent)
        seg_latent["samples"] = comfy.nested_tensor.NestedTensor((window_video, window_audio))
        seg_latent["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
        bundle = dict(bundle)
        bundle["av_latent"] = seg_latent

        segment = plan["segments"][index]
        # 无人值守自愈（与一跑同款）：权重预取瞬时失败 → 清理状态重试本窗。
        samples = None
        for _attempt in range(3):
            try:
                seg_model = _apply_model_loras(model, segment.get("loras") or [], lora_cache)
                # The window's noise = this film region's slice of the global field
                # (head range included when a carry head extends the window).
                noise_video = g_video[..., v0:v0 + vt, :, :]
                noise_audio = g_audio[..., a0:a0 + at]
                if carry_t > 0:
                    noise_video = torch.cat(
                        [g_video[..., v0 - carry_t:v0, :, :], noise_video], dim=2
                    )
                    if carry_a > 0:
                        noise_audio = torch.cat(
                            [g_audio[..., a0 - carry_a:a0], noise_audio], dim=-1
                        )
                window_noise = comfy.nested_tensor.NestedTensor((noise_video, noise_audio))
                _wv = nested_av_parts(bundle["av_latent"])[0]
                ledger.begin(
                    f"精修(窗口{index + 1})",
                    tokens=int(_wv.shape[2]) * int(_wv.shape[3]) * int(_wv.shape[4]),
                )
                samples = _sample_bundle(
                    seg_model, bundle,
                    steps=int(base_steps), shift_video=float(shift_video), shift_audio=float(shift_audio),
                    sampler_name=sampler_name, scheduler=scheduler, seed=seg_seed, cfg=float(cfg),
                    progress=progress,
                    external_noise=external_noise, external_sigmas=external_sigmas,
                    external_sampler=external_sampler, external_noise_tensor=window_noise,
                    schedule_tag=f"(二跑窗口{index + 1})",
                )
                ledger.end()
                del _wv
                break
            except RuntimeError as e:
                ledger.end()
                if _attempt >= 2 or not _is_transient_prefetch_error(e):
                    raise
                if "aimdo" in str(e).lower() or "malloc_graph" in str(e).lower():
                    _degrade_aimdo_malloc_graph()
                logging.warning(
                    "[LKH3] 精修窗口%d 遇到瞬时权重预取失败（%s）——清理编译状态后重试 %d/2",
                    index + 1, str(e)[:100], _attempt + 1,
                )
                try:
                    comfy.model_prefetch.cleanup_prefetch_queues()
                except Exception:
                    pass
                model_management.soft_empty_cache()
                gc.collect()
        out_video, out_audio = nested_av_parts(samples)
        if logging.getLogger().isEnabledFor(logging.INFO):
            _now = time.perf_counter()
            logging.info(
                "[LKH3] 精修镜头%d 耗时: 采样=%.1fs 本镜=%.1fs 二采累计=%.1fs（条件在预构建阶段已计）",
                index + 1, _now - _t_samp, _now - t_shot, _now - _t_film,
            )
        if audio_mode is None:
            audio_mode = samples.get("gh_h3_audio_mode") or plan.get("audio_mode") or "native"
        if carry_t > 0:
            # Trim the duplicated carried span so the assembled film keeps the
            # upscaled layout's offsets 1:1.
            out_video = out_video[..., carry_t:, :, :]
            out_audio = out_audio[..., carry_a:]
        if logging.getLogger().isEnabledFor(logging.INFO):
            # Per-shot refinement delta: how far the sampled span moved from
            # the upscaled input.  At denoise 0.30 the span should stay close
            # to its input; a huge delta means the sampling path is not doing
            # what the schedule says (noise/mask/pack corruption), a tiny delta
            # with visible flicker points downstream of the sampler.
            with torch.no_grad():
                _in = seg_video.detach().float().cpu()
                _out = out_video.detach().float().cpu()
                if _out.shape != _in.shape:
                    logging.info(
                        "[LKH3] 精修镜头%d: 形状不一致 输入=%s 输出=%s（跳过Δ统计）",
                        index + 1, tuple(_in.shape), tuple(_out.shape),
                    )
                else:
                    _diff = (_out - _in).abs()
                    logging.info(
                        "[LKH3] 精修镜头%d: 步数=%d 入口σ=%.4f | 输出-输入 |Δ|max=%.4f mean=%.4f | 输入std=%.4f 输出std=%.4f | 窗口=%s 裁剪=%d",
                        index + 1, len(external_sigmas) - 1, float(external_sigmas[0]),
                        float(_diff.max()), float(_diff.mean()),
                        float(_in.std()), float(_out.std()),
                        tuple(window_video.shape), carry_t,
                    )
        if audio_policy == "keep":
            # Composite the first pass's audio back verbatim AFTER the trim:
            # the sampled window carries the locked previous-tail audio only
            # for model-side A/V alignment - the film's soundtrack stays the
            # first pass's own span, untouched.
            out_audio = seg_audio
        if logging.getLogger().isEnabledFor(logging.INFO):
            with torch.no_grad():
                _a = out_audio.detach().float()
                _n = _a.shape[-1]
                _thirds = (_a[..., :_n // 3], _a[..., _n // 3: 2 * _n // 3], _a[..., 2 * _n // 3:])
                logging.info(
                    "[LKH3] 精修镜头%d 回填音频(前/中/后)=%.3f/%.3f/%.3f",
                    index + 1,
                    float(_thirds[0].std()), float(_thirds[1].std()), float(_thirds[2].std()),
                )
        # 用裁剪后的输出（与缓存命中的回填物完全同物）记账下一镜的 carry——
        # 新鲜跑与缓存跑的 pair_hash 从此一致：重跑时"命中镜的下一镜"不再
        # 因哈希不对称而白白重采样一次。carry 只取尾部 7 token，而裁剪输出
        # 的尾 == 整窗输出的尾（carry 头只影响前部），内容等价。
        previous_samples = comfy.nested_tensor.NestedTensor((out_video, out_audio))
        collected.append({
            "segment": index + 1,
            "video": out_video.detach().to("cpu"),
            "audio": out_audio.detach().to("cpu"),
        })
        if cache_on:
            if bundle_mod.save_segment(bundle_dir, bundle_mod.PASS_SECOND, index, out_video,
                                        out_audio, key=cache_key):
                bundle_mod.note_segment(
                    cache_manifest, bundle_mod.PASS_SECOND, index,
                    key=cache_key, spec_hash=cache_spec, carry_hash=cache_carry,
                    seed=seg_seed,
                )
                bundle_mod.save_manifest(bundle_dir, cache_manifest)
                second_entries = cache_manifest.get(bundle_mod.PASS_SECOND) or {}
        del samples, seg_model
        if free_between_segments:
            try:
                import comfy.model_management as model_management
                model_management.soft_empty_cache()
            except Exception:
                pass

    out_video = torch.cat([item["video"] for item in collected], dim=2)
    out_audio = torch.cat([item["audio"] for item in collected], dim=-1)
    out_entries = []
    video_offset = 0
    audio_offset = 0
    for item, entry in zip(collected, entries[start:end + 1]):
        tokens = int(item["video"].shape[2])
        out_entries.append({
            "segment": item["segment"],
            "video_offset": video_offset,
            "video_tokens": tokens,
            "audio_offset": audio_offset,
            "audio_steps": int(item["audio"].shape[-1]),
            "frames": _pixel_frames_from_latent_t(tokens),
        })
        video_offset += tokens
        audio_offset += int(item["audio"].shape[-1])
    out = {
        "samples": comfy.nested_tensor.NestedTensor((out_video, out_audio)),
        "gh_h3_audio_mode": audio_mode or "native",
        "lk_layout": {
            "version": 1,
            "pass": "second",
            "latent_continue": bool(plan.get("latent_continue", True)),
            "range": {"start": start + 1, "end": end + 1},
            "video_hw": [int(out_video.shape[3]), int(out_video.shape[4])],
            "segments": out_entries,
        },
    }
    ledger.log_summary()
    return out, first_positive




class MiniMaxH3RefineSegmentsGH(io.ComfyNode):
    # Same fresh-per-queue guarantee as the segment guider: the refine embeds
    # per-shot conditioning and the upscale state in its execution; cached
    # reuse across queues is a cross-run state channel.
    NOT_IDEMPOTENT = True

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3RefineSegments",
            display_name="MiniMax-H3 二跑分段精修（LK）",
            category="LK/MiniMax H3 Integration",
            description=(
                "Segmented HD second pass: refines the upscaled whole-film AV latent one "
                "shot at a time — per-shot conditioning re-encoded at the upscaled canvas "
                "(the HIGH-conditioning equivalent), per-shot LoRA, external refine "
                "schedule, first-pass audio kept verbatim."
            ),
            inputs=[
                io.Latent.Input(
                    "av_latent",
                    tooltip="放大后的整条 AV 潜空间（含 lk_layout）— 来自 AV潜空间放大 或学习型放大器，其布局必须与分段计划一致。",
                ),
                io.Custom(SEGMENT_TYPE).Input("segments", display_name="segments"),
                io.Model.Input("model"),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01),
                io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, step=0.01),
                io.Int.Input("base_steps", default=9, min=2, max=1000,
                             tooltip="完整基础调度的步数（对应 T8 ParityPlan 的 base）。精修步数 = base - coarse。"),
                io.Int.Input("coarse_steps", default=4, min=1, max=1000,
                             tooltip="粗采 cutoff：基础调度从第 N 个 σ 起进入精修段（对应 T8 ParityPlan 的 coarse）。精修步数 = base - coarse。"),
                io.Combo.Input(
                    "sampler_name", options=SAMPLER_OPTIONS, default=DEFAULT_SAMPLER_NAME,
                    tooltip="二采采样器。lcm/标准名 = comfy 原生 FLOW_AV 路由（与一采 pika 官方路由对齐）；dual_clock_euler = 兼容路由。",
                ),
                io.Combo.Input(
                    "audio_policy", options=["keep", "regenerate"], default="keep",
                    tooltip="keep = 二跑完全保留一采生成的音频（等价 T8 的 legacy_policy）；regenerate = 音频随视频一起精修。",
                ),
                io.Boolean.Input(
                    "release_clip", default=False, advanced=True,
                    tooltip="保持关闭（默认）：卸载后重新装载 int8 量化的 32B 文本编码器，热重载的量化状态与首次不一致，参考嵌入会退化。开启仅省显存，代价是参考稳定性。",
                ),
                io.Boolean.Input("free_between_segments", default=True, advanced=True),
                io.Combo.Input(
                    "carry_source", options=["anchor", "chained", "hybrid", "none"], default="anchor",
                    tooltip="精修窗口的接缝策略（默认 锚定一采）：anchor = 每窗头取放大草稿的上一镜尾——改一跑某镜后，"
                            "二跑只重采该镜、其余全部命中，且精修质量不逐镜漂移；chained = 取上一镜精修输出尾（接缝与成片"
                            "完全连续，但改一镜后下游全部级联重采）；hybrid = 两者混合；none = 不续接（诊断用）。"
                            "与一跑编排的 续接来源 是两回事：那个管草稿重采范围，这个管精修接缝。",
                ),
                io.Float.Input(
                    "context_noise", default=0.15, min=0.0, max=1.0, step=0.05,
                    optional=True,
                    tooltip="续接头的重加噪强度（等价一采的 Context noise）。精修从中段 σ 起跑，头部若完全锁死（0）属于分布外输入，镜 2 起会闪烁；0.1-0.2 让采样器轻度重净头部。头部会被裁掉、不进成片，调它只影响模型所见。",
                ),
                io.Float.Input(
                    "refine_entry_sigma", default=0.30, min=0.02, max=1.0, step=0.05,
                    optional=True,
                    tooltip="精修入口 σ（绝对值，精确生效）：调度从该 σ 线性降到 0。0.30 恰落在 pika 官方网格的低噪区（~0.333），是蒸馏/加速 LoRA 窗口内的轻度润色；调高到 0.5+ 开始改写纹理，1.0 = 旧截断调度（接近全量重生成，会冲掉参考身份）。噪声来自全片共享的全局噪声场按位置切片，邻镜重建相互关联。",
                ),
                io.Float.Input(
                    "carry_blend", default=0.5, min=0.0, max=1.0, step=0.05,
                    optional=True,
                    tooltip="仅 续接来源=hybrid 生效：续接头 = blend×上一镜精修输出尾部 + (1-blend)×一采放大锚点尾部。1.0 = 纯 chained（接缝最连续，逐镜累积漂移），0.0 = 纯 anchor（零漂移），0.5 兼顾。",
                ),
                io.Combo.Input(
                    "refine_schedule", options=["native_tail", "absolute_linear"],
                    default="native_tail",
                    tooltip="native_tail = T8 验收配方（Published LBH 9/4/5）：与一跑同一份网格从 coarse_steps 截断的尾部，精修全程在蒸馏 LoRA 训练网格上，入口 σ 由 coarse_steps 决定（忽略 refine_entry_sigma）。absolute_linear = 旧入口 σ 线性均分（用 refine_entry_sigma）。",
                ),
                io.Custom(RUNTIME_TYPE).Input(
                    "runtime", optional=True, display_name="解码设置",
                    tooltip="CLIP + 视频/音频 VAE 捆绑 — 从 长视频编排 的 解码设置 连一根线即可。未连接时按模型设置名字加载。",
                ),
                # No external sigmas socket here ON PURPOSE: the refine is a
                # polish layer whose schedule must be a low-sigma tail.  A
                # visible socket invites wiring a vendor's FULL first-pass
                # schedule (sigma starts at 1.0), silently turning pass 2 into
                # a full regeneration and discarding the first pass's
                # continuity.  The denoise widget covers schedule tuning; the
                # engine-level external_sigmas parameter stays available for a
                # future guarded UI.
                io.Noise.Input(
                    "noise", optional=True, display_name="噪声",
                    tooltip="外接 NOISE 原语（贡献每镜种子与噪声生成）。未连接时内置生成。",
                ),
            ],
            outputs=[
                io.Latent.Output(
                    "av_latent", display_name="AV 潜空间",
                    tooltip="整条高清 AV 潜空间（含 lk_layout）— 接 AV解码 出片。",
                ),
            ],
        )

    @classmethod
    def execute(cls, av_latent, segments, model, shift_video, shift_audio,
                base_steps, coarse_steps, sampler_name, audio_policy,
                release_clip=False, free_between_segments=True,
                carry_source="anchor", context_noise=0.15,
                refine_entry_sigma=0.30, refine_schedule="native_tail",
                carry_blend=0.5,
                runtime=None, noise=None, model_tag=""):
        clip, video_vae, audio_vae = runtime_parts(runtime)
        return io.NodeOutput(*run_refine_segments(
            model, segments, av_latent,
            base_steps=base_steps, coarse_steps=coarse_steps,
            shift_video=shift_video, shift_audio=shift_audio,
            sampler_name=sampler_name, scheduler=DEFAULT_SCHEDULER_NAME,
            seed=0, seed_policy="fixed", cfg=1.0,
            release_clip=release_clip, free_between_segments=free_between_segments,
            audio_policy=audio_policy, carry_source=carry_source,
            context_noise=context_noise, refine_entry_sigma=refine_entry_sigma,
            refine_schedule=refine_schedule, carry_blend=carry_blend,
            model_tag=model_tag,
            clip=clip, video_vae=video_vae, audio_vae=audio_vae,
            external_sigmas=None, external_noise=noise, external_sampler=None,
        ))
