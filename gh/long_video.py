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

import datetime
import hashlib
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

from .conditioning import _tensor_fingerprint, assert_hybrid_layout_contract, build_conditioning
from .core import (
    CARRY_AUDIO_STEPS,
    CARRY_TOKENS,
    REHASH_SEED_STRIDE,
    RUNTIME_TYPE,
    SEGMENT_TYPE,
    VramLedger,
    empty_av_latent,
    encode_audio_once,
    fit_audio_latent,
    nested_av_parts,
    runtime_parts,
)
from .audio_ops import (
    audio_rms_db,
    decode_audio_tail,
    heal_pin_foot,
    voice_anchor_audio,
)
from . import adapter as adapter_mod
from . import bundle as bundle_mod
from .sampling import (
    DEFAULT_SAMPLER_NAME,
    DEFAULT_SCHEDULER_NAME,
    PI_FLOW_SCHEDULER_NAME,
    PI_FLOW_TRAINED_STEPS,
    SAMPLER_OPTIONS,
    SCHEDULER_OPTIONS,
    _make_sampling,
    _pixel_frames_from_latent_t,
    _scheduler_sigmas,
    piflow_sigmas,
    setup_dual_clock_sampling_gh,
    shift_sigma,
    time_shift_sigma,
)

MAX_SEGMENTS = 8
MAX_IMAGES = 6
MAX_VIDEOS = 2
MAX_AUDIOS = 3
MAX_LORAS = 4
MIN_DURATION = 1
MAX_DURATION = 15
DEFAULT_DURATION = 5
MIN_OVERLAP = 0
MAX_OVERLAP = 20
DEFAULT_OVERLAP = 20
# Latent continuation (the 'latent_continue' toggle): carry the previous
# segment's last 7 latent tokens (22 pixel frames on H3's 17n+5 grid) as
# the next segment's first tokens, held at sigma 0 via noise_mask=0.
CARRY_FRAMES = 22  # CARRY_TOKENS/CARRY_AUDIO_STEPS 从 .core 导入（单一事实来源）

# 出口音频治愈的长度门：音频步数须容得下头/尾两个 36 步钉扎窗再加一段最小
# 自由体（24 步 ≈ 0.6s，模型要在此范围内说完/续完本镜语音）。帧格 17n+5 下
# 音频步 = round(帧数/24×40)：2s 镜 = 56 帧 = 93 步（门外），73 帧 ≈ 3.0s =
# 122 步（门内）。名义时长的换算（R3 审查勘误）：时长先上对齐帧格——
# ≲2.4s 的镜对齐到 56 帧（门外），≥2.4s 对齐到 73 帧（门内）。治愈跳过并停级联。
HEAL_MIN_AUDIO_STEPS = CARRY_AUDIO_STEPS * 2 + 24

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
    # 跨重启持久化（2026-11-21 根治#1）：不写标记的话，每次重启都要重付
    # 「首镜编译失败→清理重试→再失败→降级」一轮（本工作流上确定性复现，
    # 失败窗口内队列可能死亡——队列死亡第一大来源）。标记带 aimdo/ComfyUI
    # 双版本：任一升级自动失效，重新尝试编译（上游修复后自愈恢复优化）。
    try:
        _av, _cv = _aimdo_versions()
        _mp = _aimdo_degrade_marker_path()
        os.makedirs(os.path.dirname(_mp), exist_ok=True)
        _tmp = _mp + ".tmp"
        with open(_tmp, "w", encoding="utf-8") as _fh:
            json.dump({"aimdo_version": _av, "comfyui_version": _cv,
                       "degraded_at": datetime.datetime.now().isoformat(timespec="seconds")},
                      _fh)
        os.replace(_tmp, _mp)  # 原子写（O6）：多进程撕裂最多留下无引用 .tmp
    except Exception as _exc:
        logging.debug("[LKH3] failed to write the aimdo degrade marker (degrade still holds process-wide): %s", _exc)
    logging.warning(
        "[LKH3] comfy_aimdo's malloc graph compilation kept failing in this workflow (an upstream "
        "subsystem bug, not this pack) — malloc graph compilation disabled: model loading falls back to plain malloc "
        "loading, slightly slower but no more aimdo compile/abort errors. Process-wide and persisted "
        "in a cross-restart marker (auto-invalidated on upgrades; delete the marker file to reset manually)."
    )


def _aimdo_degrade_marker_path() -> str:
    """降级标记文件：ComfyUI user 目录（跨束共享——aimdo 编译失败是进程级
    事实，不是某部片的属性；束目录可能被清理，不可作存储位）。"""
    return os.path.join(folder_paths.get_user_directory(), "lkh3",
                        "aimdo_malloc_graph_degraded.json")


def _aimdo_versions() -> tuple[str, str]:
    try:
        import importlib.metadata as _md
        _av = _md.version("comfy-aimdo")
    except Exception:
        _av = "unknown"
    try:
        import comfyui_version as _cvmod
        _cv = str(getattr(_cvmod, "__version__", "unknown"))
    except Exception:
        _cv = "unknown"
    return _av, _cv


def _restore_aimdo_degradation() -> None:
    """上次会话已判定 malloc graph 编译失败 → 本次零失败起步（根治#1）。
    双版本标记：aimdo 或 ComfyUI 任一升级即自动失效、重新尝试编译——上游
    修好后自愈恢复装载优化。删标记文件 = 手动重置（重新尝试编译）。"""
    global _AIMDO_DEGRADED
    if _AIMDO_DEGRADED:
        return
    try:
        _mp = _aimdo_degrade_marker_path()
        if not os.path.isfile(_mp):
            return
        with open(_mp, "r", encoding="utf-8") as _fh:
            _data = json.load(_fh)
        _av, _cv = _aimdo_versions()
        if _data.get("aimdo_version") == _av and _data.get("comfyui_version") == _cv:
            import comfy.cli_args as _cli
            if os.environ.get("LK_KEEP_COMPILER", "").strip().lower() in ("1", "true", "yes"):
                # 逃生舱分支独占日志（R3：两条 warning 并存=「忽略降级」与
                # 「沿用降级」互相矛盾）
                logging.warning(
                    "[LKH3] LK_KEEP_COMPILER=1 — ignoring the aimdo degrade marker this session; malloc "
                    "graph compilation retries are back on (marker file kept; drop the variable next run to restore the suppression)")
            else:
                _cli.args.disable_comfy_compiler = True
                _AIMDO_DEGRADED = True
                logging.warning(
                    "[LKH3] carrying over the previous session's aimdo malloc graph degrade (aimdo %s / comfy %s "
                    "unchanged) — this session starts failure-free; compilation retries automatically after an upgrade, delete %s to reset manually "
                    "(set LK_KEEP_COMPILER=1 to skip the suppression this session, for troubleshooting)",
                    _av, _cv, _mp,
                )
        else:
            try:
                os.remove(_mp)  # 删除失败不致命（下轮重试），import 期绝不炸
            except OSError:
                pass
            logging.info(
                "[LKH3] aimdo malloc graph degrade marker invalidated by version change (aimdo %s->%s, "
                "comfy %s->%s) — retrying compilation this run (it auto-degrades again if compilation still fails)",
                _data.get("aimdo_version"), _av, _data.get("comfyui_version"), _cv,
            )
    except json.JSONDecodeError as _exc:
        # 解析失败 = 标记真损坏：删除让下次干净重来（S4：IO 瞬时异常不得误删）
        try:
            os.remove(_aimdo_degrade_marker_path())
        except OSError:
            pass
        logging.debug("[LKH3] aimdo degrade marker corrupted (deleted, ignored): %s", _exc)
    except Exception as _exc:  # noqa: BLE001 — import 期最后防线：UnicodeDecode/
        # 非 dict JSON/未知异常一律保留标记+告警，绝不炸整包加载（复审 #4）
        logging.warning("[LKH3] aimdo degrade marker read error (marker kept, degrade not carried into this run): %s", _exc)
# ── aimdo×torch2.13 流式装载包内自愈（2026-12-04 定案）───────────────────────
# 病灶：ComfyUI 动态显存流式（aimdo）的流式分配器在显存吃紧时按 OOM 失败而
# 不逐出（torch 分配器仅占数百 MB 也复现 16MB HtoD 失败），失败位置漂移
# （illegal address / OOM 双形态）。2026-11-28 实机认证：切经典 estimate-based
# 装载（--disable-dynamic-vram 同一路径）全片 58 分钟零崩。本助手 = 该旗标的
# per-model 官方等价物（ModelPatcher/CLIP.clone(disable_dynamic=True)，comfy
# 内部同款回退通道），只作用于 LK 管线装载的模型：不碰全局 args、不碰用户
# 其他工作流。接口缺失/非高危组合 → 原样返回（升级零失效：回退路径打日志指
# 路旗标）。VAE 包装（sd.py VAE.clone 无该参数）不在此守卫：解码期若见同症
# 状，请加全局旗标 --disable-dynamic-vram。LK_DYNAMIC_VRAM=1 强制保留流式
# （诊断用 / 上游修复后用）。
_DYNAMIC_VRAM_ESCAPE_ENV = "LK_DYNAMIC_VRAM"


def _aimdo_streaming_enabled():
    """aimdo 内存机器是否在本进程激活（测试探针可替换）。"""
    try:
        import comfy.memory_management as _mm
        return bool(getattr(_mm, "aimdo_enabled", False))
    except Exception:
        return False


def _torch_version_tuple():
    """torch 主.次版本二元组（测试探针可替换）。"""
    try:
        parts = str(torch.__version__).split("+")[0].split(".")
        return (int(parts[0]), int(parts[1]))
    except Exception:
        return (0, 0)


def _aimdo_streaming_risk():
    if os.environ.get(_DYNAMIC_VRAM_ESCAPE_ENV) == "1":
        return False
    return _aimdo_streaming_enabled() and _torch_version_tuple() >= (2, 13)


_AIMDO_GLOBAL_FLIP = {"done": False}


def _maybe_disable_aimdo_streaming_global():
    """进程级翻转：aimdo×torch2.13 高危组合下全局切经典装载。

    2026-12-04 实证：混合模式不可行——aimdo 对 dynamic 模型全局征用显存池
    （TE/VAE 流式在位时，经典装载的 DiT 只分到 66MB → 20GB 全量离场 + pin
    注册全败）。本版 comfy 只有全经典/全流式两态，故守卫必须进程级。时机=LK
    包导入（早于任何模型装载）；三注入点幂等兜底。副作用=同进程非 LK 工作流
    也走经典（高危组合下那本来就是坏状态），日志大声说明；LK_DYNAMIC_VRAM=1
    保留流式（重启级）。
    """
    if _AIMDO_GLOBAL_FLIP["done"]:
        return
    if not _aimdo_streaming_risk():
        return
    _AIMDO_GLOBAL_FLIP["done"] = True
    ver = _torch_version_tuple()
    logging.warning(
        "[LKH3] detected the known-incompatible aimdo streaming load x torch%d.%d (streaming allocator OOM/crashes "
        "under VRAM pressure, position drift): this process switched globally to classic estimate-based loading "
        "(the process-level equivalent of --disable-dynamic-vram; applies to non-LK workflows too — streaming is a broken state for this "
        "combination anyway); set %s=1 and restart to keep streaming.",
        ver[0], ver[1], _DYNAMIC_VRAM_ESCAPE_ENV)
    try:
        # importlib.import_module 直读 sys.modules（`import a.b as c` 在 py3.7+
        # 走 getattr(父包) 会绕过测试注入的假模块）
        import importlib
        _mm = importlib.import_module("comfy.memory_management")
        if bool(getattr(_mm, "aimdo_enabled", False)):
            _mm.aimdo_enabled = False  # 旗标链终点（11-28 取证），全读方为运行时属性读
    except Exception:
        pass
    try:
        import importlib
        _ca = importlib.import_module("comfy.cli_args")
        _args = getattr(_ca, "args", None)
        if _args is not None:
            _args.disable_dynamic_vram = True  # 双保险：动态读 args 的路径一并覆盖
    except Exception:
        pass
    try:
        # main.py enable 时把 CoreModelPatcher 换成 ModelPatcherDynamic——只翻
        # 旗标不翻类，装载路径照旧流式（12-04 实证：翻转后 DiT 仍 19995MB
        # Staged）。换回基类（model_patcher.py:2287 原值）。
        import importlib
        _mp = importlib.import_module("comfy.model_patcher")
        _dyn = getattr(_mp, "ModelPatcherDynamic", None)
        if _dyn is not None and getattr(_mp, "CoreModelPatcher", None) is _dyn:
            _mp.CoreModelPatcher = _mp.ModelPatcher
    except Exception:
        pass


def _model_estimate_loading(obj, label):
    """高危组合下把 obj 切到经典 estimate-based 装载；返回原对象或降级对象。

    obj = ModelPatcher（DiT）或带官方 clone(disable_dynamic=) 的包装（CLIP）。
    判动用 probe：对象自身或其 .patcher 的 is_dynamic()。永不抛出、绝不挡队列。
    """
    _maybe_disable_aimdo_streaming_global()
    if obj is None:
        return obj
    try:
        risk = _aimdo_streaming_risk()
    except Exception:  # 探针异常也不外泄：契约=永不抛出
        return obj
    if not risk:
        return obj
    probe = obj if hasattr(obj, "is_dynamic") else getattr(obj, "patcher", None)
    try:
        if probe is None or not bool(probe.is_dynamic()):
            return obj
    except Exception:
        return obj
    try:
        degraded = obj.clone(disable_dynamic=True)
    except TypeError:
        ver = _torch_version_tuple()
        logging.warning(
            "[LKH3] %s: detected the known-incompatible aimdo x torch%d.%d streaming load, but this comfy build "
            "has no clone(disable_dynamic=) interface — add the --disable-dynamic-vram launch flag manually "
            "(see the README's Key Mechanisms section)", label, ver[0], ver[1])
        return obj
    except Exception as exc:  # 降级失败绝不挡队列
        logging.warning("[LKH3] %s: streaming-load degrade failed (%r), keeping the original load", label, exc)
        return obj
    ver = _torch_version_tuple()
    logging.info(
        "[LKH3] %s: aimdo streaming load x torch%d.%d is known-incompatible (OOM/crashes under VRAM pressure, "
        "position drift); switched to classic estimate-based loading (the per-model equivalent of --disable-dynamic-vram); "
        "set %s=1 to force-keep streaming", label, ver[0], ver[1],
        _DYNAMIC_VRAM_ESCAPE_ENV)
    return degraded


def _clamp_int(value, default, low, high):
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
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
        logging.warning("[LKH3] non-finite numeric input (%r) fell back to the default %s", value, default)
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


def _video_soundtrack(frames, soundtrack, muted, duration_seconds):
    if soundtrack is None or muted:
        return None
    from .core import align_frame_count_down
    reference_duration = align_frame_count_down(int(frames.shape[0])) / 24.0
    return _media()._trim_audio_to_duration(soundtrack, min(duration_seconds, reference_duration))


def _resolve_segment_media(plan, index, first_frame_override=None, connected=None,
                           extra_ref_images=None, extra_ref_audios=None):
    """解析单镜全部参考媒体与音频语义——build_segment_bundle 与条件化缓存
    探针键（cond_probe_key）的单一事实源：探针直接调用本函数，绝不复刻解析
    逻辑，键敏感度因此按构造 ⊇ 构建依赖域。纯计划数据 + 媒体文件/socket
    张量，零模型依赖（不载 TE/VAE）。"""
    segments = plan["segments"]
    segment = segments[index]
    width, height = int(plan["width"]), int(plan["height"])
    length = int(segment.get("length") or _media().calculate_length(segment["duration"]))
    effective_duration = length / 24.0
    loader = _media()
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
                    "[LKH3] shot %d already has the max 9 reference images; the extra (sharpness-anchor) reference is dropped for this shot",
                    index + 1,
                )
                break
            # 槽位取"现有最大编号+1"而非 len+1：文件名参考可含 "(none)"/加载
            # 失败的空洞（ref_image_1、ref_image_3），len+1 会撞已占用的键、
            # 静默覆盖一张真实参考。
            next_slot = max((int(k.rsplit("_", 1)[-1]) for k in refs), default=0) + 1
            refs[f"ref_image_{next_slot}"] = anchor
            logging.info("[LKH3] shot %d: extra references injected (%d total)", index + 1, len(refs))

    ref_videos = {}
    video_audio = {}
    connected_videos = connected.get("videos")
    if connected_videos:
        for video_index, video in enumerate(connected_videos, 1):
            frames, soundtrack = loader._load_video_object(video, length,
                                                           label=f"镜头{index + 1} 第{video_index}个 ")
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

    # 附加参考音频（声音锚）：必须在 drive_audio/audio_mode 定案【之后】注入——
    # 注入进 audios 再算 ordered_drive 会让声音锚变成 drive 音频（无用户音频的
    # 镜会被 lock 成锚样本原声，语义反转）。这里只骑 ref_audios 通道。H3 上限
    # 3 条独立参考音频，超出丢弃并告警（与上方 extra_ref_images 的 9 张守卫同
    # 语义——装配处才知道最终解析出几条）；ref_video_audio_N 不占此上限。
    if extra_ref_audios:
        for anchor_audio in extra_ref_audios:
            if anchor_audio is None:
                continue
            if len(audios) >= 3:
                logging.warning(
                    "[LKH3] shot %d already has the max 3 reference audios; the extra (voice-anchor) reference is dropped for this shot",
                    index + 1,
                )
                break
            # 槽位取"现有最大编号+1"：连接口参考可含空洞（ref_audio_1、
            # ref_audio_3），len+1 会撞已占用的键、静默覆盖一条真实参考。
            next_slot = max((int(k.rsplit("_", 1)[-1]) for k in audios), default=0) + 1
            audios[f"ref_audio_{next_slot}"] = anchor_audio
            logging.info("[LKH3] shot %d: extra reference audio injected (voice anchor, %d total)", index + 1, len(audios))

    return {
        "segment": segment, "width": width, "height": height,
        "length": length, "effective_duration": effective_duration,
        "first": first, "last": last, "refs": refs,
        "ref_videos": ref_videos, "video_audio": video_audio,
        "audios": audios, "drive_audio": drive_audio,
        "final_audio": final_audio, "audio_mode": audio_mode,
        "add_source_as_reference": add_source_as_reference,
    }


def build_segment_bundle(plan, index, first_frame_override=None, clip=None, connected=None,
                         extra_ref_images=None, extra_ref_audios=None):
    """Build one segment's conditioning bundle (also used for the ``>`` preview).

    ``extra_ref_images`` rides AFTER the resolved references (panel or
    connected sockets) as additional images — the sharpening anchor's
    non-destructive channel: it can never displace the plan's filename refs
    the way mutating ``connected["images"] would.

    ``extra_ref_audios`` is the same channel for standalone reference audios
    (声音锚): the previous shot's voice/ambience sample riding as an extra
    ``ref_audio_N``, never displacing user-connected audios.
    """
    m = _resolve_segment_media(plan, index, first_frame_override=first_frame_override,
                               connected=connected,
                               extra_ref_images=extra_ref_images,
                               extra_ref_audios=extra_ref_audios)
    segment = m["segment"]
    width, height = m["width"], m["height"]
    length = m["length"]
    refs, ref_videos, video_audio, audios = (m["refs"], m["ref_videos"],
                                             m["video_audio"], m["audios"])
    audio_mode = m["audio_mode"]
    if clip is None:
        clip = plan.get("clip") or _load_clip(plan)
    result = build_conditioning(
        clip, plan["video_vae"], plan["audio_vae"],
        segment.get("prompt") or "", width, height, length,
        "auto", audio_mode, 0.0, m["add_source_as_reference"],
        False, plan.get("ref_image_size") or "match",
        m["drive_audio"], m["final_audio"],
        m["first"], m["last"], refs, ref_videos, video_audio, audios,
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
        "[LKH3] shot %d conditioning packed: pictures=%d videos=%d audios=%d loras=%d audio_mode=%s | %s",
        index + 1,
        len(refs),
        len(ref_videos),
        len(audios),
        len(segment.get("loras") or []),
        audio_mode,
        " | ".join(report.splitlines()[:10]),
    )
    return bundle


def cond_probe_key(plan, index, connected=None) -> str:
    """条件化落盘缓存键（超集探针）：零模型依赖地枚举 build_segment_bundle
    条件化的全部输入域。材料经 _resolve_segment_media 单一事实源解析后哈希，
    键敏感度按构造 ⊇ 构建依赖域 ⇒ 假命中不可能（假失配=多重建一次，无害）。
    两个进程内指纹（_encode_fingerprint）的已知盲区在此显式补上：
    ①参考音频内容（ref item 无 data，指纹恒 None）；②frame_count（keyframe
    索引 / minimax_frame_count 随镜头长度变化）。模型身份三件套（clip/vae
    名）一并入键：换模型文件=换 conditioning。
    刻意不含：seed/rehash/take（只进采样 spec 键）与采样调度参数
    （base/coarse/shift——只进 _refine_spec_hash；entry_sigma/schedule 控件
    已删除、payload 冻结规范常量）——
    抽卡换种与改调度全量重跑因此逐位命中，这正是本缓存的收益场景。
    与 _ENCODE_CACHE 的进程内键互相独立，两套键无耦合。"""
    m = _resolve_segment_media(plan, index, first_frame_override=None,
                               connected=connected)
    segment = m["segment"]
    # 契约守卫可 raise（comfy 构建变更时 T8 Hybrid 路径禁用）——探针不能比
    # 构建先死：raise 降级为哨兵进键。契约结果任何变化（值或 raise 与否）都
    # 翻键 ⇒ 假命中不可能；真混合镜在构建侧照旧 raise（与升级前行为一致）。
    try:
        _hybrid_contract = str(assert_hybrid_layout_contract())
    except Exception:
        _hybrid_contract = "contract-violated"

    def _fp(t):
        # 音频走 comfy AUDIO dict 约定 {"waveform", "sample_rate"}（非裸张量）：
        # 不识别就会指纹成 None——「换参考音频仍命中」的坑①会穿透探针。
        if isinstance(t, torch.Tensor):
            return _tensor_fingerprint(t)
        if isinstance(t, dict) and "waveform" in t:
            return ("audio", int(t.get("sample_rate") or 0),
                    _tensor_fingerprint(t["waveform"]))
        return None

    material = [
        bundle_mod.COND_CACHE_VERSION,
        str(plan.get("clip_name") or ""),
        str(plan.get("video_vae_name") or ""),
        str(plan.get("audio_vae_name") or ""),
        int(m["width"]), int(m["height"]), int(m["length"]),
        float(segment["duration"]),
        str(plan.get("ref_image_size") or "match"),
        str(_hybrid_contract),
        segment.get("prompt") or "",
        m["audio_mode"],
        _fp(m["first"]), _fp(m["last"]),
        tuple(sorted((k, _fp(v)) for k, v in m["refs"].items())),
        tuple(sorted((k, _fp(v)) for k, v in m["ref_videos"].items())),
        tuple(sorted((k, _fp(v)) for k, v in m["video_audio"].items())),
        tuple(sorted((k, _fp(v)) for k, v in m["audios"].items())),
        _fp(m["drive_audio"]), _fp(m["final_audio"]),
    ]
    blob = repr(material)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _cond_cache_strip(bundle):
    """落盘前剥除 VAE 对象引用（bundle 顶层 video_vae/audio_vae + 每个
    keyframe dict 的 video_vae）：torch.save 无法序列化 comfy 模型对象；
    weights_only=True 读回也会拒绝任意对象。返回浅剥副本，不改原 bundle
    （写失败时原 bundle 照常交付）。"""
    out = dict(bundle)
    out.pop("video_vae", None)
    out.pop("audio_vae", None)
    pos = out.get("positive")
    if isinstance(pos, list):
        stripped_pos = []
        for item in pos:
            if not (isinstance(item, (list, tuple)) and len(item) >= 2):
                stripped_pos.append(item)
                continue
            cond, vals = item[0], item[1]
            if isinstance(vals, dict):
                vals = dict(vals)
                kfs = vals.get("minimax_keyframes")
                if isinstance(kfs, list):
                    vals["minimax_keyframes"] = [
                        {k: v for k, v in kf.items() if k != "video_vae"}
                        if isinstance(kf, dict) else kf
                        for kf in kfs
                    ]
            stripped_pos.append([cond, vals])
        out["positive"] = stripped_pos
    return out


def _cond_cache_reinject(bundle, plan):
    """从 plan 回注 VAE 对象引用：bundle 顶层 video_vae/audio_vae 与每个
    keyframe dict 的 video_vae（采样端 keyframe conditioning 消费该对象；
    Phase B 的段 latent 装配也读顶层引用）。原地修改并返回 bundle。"""
    vv = plan.get("video_vae")
    av = plan.get("audio_vae")
    if vv is not None:
        bundle["video_vae"] = vv
    if av is not None:
        bundle["audio_vae"] = av
    for item in (bundle.get("positive") or []):
        try:
            vals = item[1]
        except Exception:
            continue
        if not isinstance(vals, dict):
            continue
        for kf in (vals.get("minimax_keyframes") or []):
            if isinstance(kf, dict) and vv is not None:
                kf["video_vae"] = vv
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
    return the filename-keyed segment entries consumed by media loaders that
    resolve by name (``folder_paths.get_annotated_filepath``) and cannot read
    tensors.  Our own sampler ignores these entries while the tensor channel
    in ``connected_by_segment`` carries content, so both channels stay fed by
    the same sockets."""
    media = {}
    first_frame = shot.get("first_frame")
    if first_frame is not None:
        try:
            media["first_frame"] = _save_image_temp(first_frame, f"lk_shot{idx}_first.png")
        except Exception as error:
            logging.warning("[LKH3] shot %d first_frame persist failed: %s", idx, error)
    last_frame = shot.get("last_frame")
    if last_frame is not None:
        try:
            media["last_frame"] = _save_image_temp(last_frame, f"lk_shot{idx}_last.png")
        except Exception as error:
            logging.warning("[LKH3] shot %d last_frame persist failed: %s", idx, error)
    images = []
    for slot, image in enumerate(shot.get("images") or [], 1):
        try:
            images.append(_save_image_temp(image, f"lk_shot{idx}_img{slot}.png"))
        except Exception as error:
            logging.warning("[LKH3] shot %d reference image %d persist failed: %s", idx, slot, error)
    if images:
        media["images"] = images
    videos = []
    for slot, video in enumerate(shot.get("videos") or [], 1):
        source = _video_source_path(video)
        if not source:
            logging.warning(
                "[LKH3] shot %d reference video %d cannot be persisted (in-memory video has no source file); the by-filename media channel will not see it",
                idx, slot,
            )
            continue
        name = f"lk_shot{idx}_vid{slot}{os.path.splitext(source)[1] or '.mp4'}"
        try:
            shutil.copyfile(source, os.path.join(folder_paths.get_temp_directory(), name))
            videos.append({"name": f"{name} [temp]", "muted": False})
        except Exception as error:
            logging.warning("[LKH3] shot %d reference video %d copy failed: %s", idx, slot, error)
    if videos:
        media["videos"] = videos
    audios = []
    for slot, audio in enumerate(shot.get("audios") or [], 1):
        try:
            audios.append({"name": _save_audio_temp(audio, f"lk_shot{idx}_aud{slot}.wav")})
        except Exception as error:
            logging.warning("[LKH3] shot %d reference audio %d persist failed: %s", idx, slot, error)
    if audios:
        media["audios"] = audios
    return media


def _clamp_shot_audio_mode(value) -> str:
    """Per-shot audio mode from a LKH3Shot node: '' = follow the composer."""
    mode = str(value or "").strip().lower()
    return mode if mode in ("lock_source", "reference_only", "native") else ""


def _parse_shot_selection(text, count=None, strict=True) -> list:
    """镜号表解析："7,12,14-20"（单个与闭区间混合；容忍空白）。返回升序去重
    镜号列表。count 给定时裁掉越界镜号并告警；全部越界/无有效项返回空列表
    （调用方决定报错或跳过）。

    词法归一（与前端抽卡徽标 lkParseShotSelectionLoose 同一套，2026-11-22
    R1 深审对齐）：中英文逗号/分号 → 项分隔；连字符/全角连字符/en/em 破折号/
    半全角波浪线 → 区间符；全角数字 → ASCII（中英文输入法复制粘贴常客）。
    注意区间不换向（20-14 是非法项，不是 14-20）。"""
    if not text or not str(text).strip():
        return []
    raw_shots = set()
    norm = (str(text)
            .translate(str.maketrans("０１２３４５６７８９", "0123456789"))
            .replace("，", ",").replace("；", ",").replace(";", ",")
            .replace("－", "-").replace("–", "-").replace("—", "-")
            .replace("~", "-").replace("～", "-"))
    for raw in norm.split(","):
        token = raw.strip()
        if not token:
            continue
        if "-" in token:
            a_s, _, b_s = token.partition("-")
            try:
                a, b = int(a_s.strip()), int(b_s.strip())
            except ValueError:
                if strict:
                    raise ValueError(f"Invalid shot-list entry {raw!r} (ranges must be start-end)")
                logging.warning("[LKH3] shot list ignored invalid entry %r (ranges must be start-end)", raw)
                continue
            if count is not None:
                # 物化前钳上界（S2）：手滑 1-999999999 不得构造十亿级 set
                b = min(b, int(count))
            if a < 1 or b < a:
                if strict:
                    raise ValueError(f"Invalid shot-list range {raw!r} (shot numbers start at 1; start must be <= end)")
                logging.warning("[LKH3] shot list ignored invalid range %r (shot numbers start at 1; start must be <= end)", raw)
                continue
            raw_shots.update(range(a, b + 1))
        else:
            try:
                n = int(token)
            except ValueError:
                if strict:
                    raise ValueError(f"Invalid shot-list entry {raw!r} (expected a shot number or a start-end range)")
                logging.warning("[LKH3] shot list ignored invalid entry %r (expected a shot number or a start-end range)", raw)
                continue
            if n < 1:
                if strict:
                    raise ValueError(f"Invalid shot-list entry {raw!r} (shot numbers start at 1)")
                logging.warning("[LKH3] shot list ignored invalid entry %r (shot numbers start at 1)", raw)
                continue
            raw_shots.add(n)
    ordered = sorted(raw_shots)
    if count is None:
        return ordered
    kept = [n for n in ordered if 1 <= n <= int(count)]
    dropped = [n for n in ordered if n < 1 or n > int(count)]
    if dropped:
        logging.warning("[LKH3] shot list ignored out-of-range numbers (%d shots total): %s", count, dropped)
    return kept


def _seg_seed_for(base_seed: int, index: int, seed_policy: str, rehash: int) -> tuple[int, int]:
    """(基种子, 采样种子)：基种子进台账（锚点重定基判据比较它），采样种子
    = 基种子 + 镜级 take 偏移（rehash take=换该镜骰子，其余镜不受影响）。"""
    base = int(base_seed) if seed_policy == "fixed" else int(base_seed) + index
    return base, base + int(rehash) * REHASH_SEED_STRIDE


def _resolve_rehash_takes(plan, ledger_entries, allow_advance=True) -> None:
    """把重掷表（模式码，来自单镜抽卡节点）解析为本轮生效 take 并回写
    plan["rehash_map"]（原地）。

    模式：0=初稿（take 0）；1=定格当前（台账 rehash=最近服务的 take，缓存
    命中它）；2=抽卡（台账 rehash+1，每轮自动新 take——跨轮记忆走项目束
    台账，用户不管理任何数字）。台账无记录视为 0。

    幂等：plan["rehash_resolved"] 已置位时跳过——一跑解析后同队列的二跑
    直接沿用同一组 take（内容一致），refine-only 队列用二跑自己的台账解析。"""
    if plan.get("rehash_resolved"):
        return
    entries = ledger_entries or {}
    in_map = plan.get("rehash_map") or {}
    # 键位归一（R1 深审 2026-11-22）：台账键 0 基（note_segment 的
    # str(index)），rehash_map 键 1 基（镜号，全链路 str(index+1) 读回）。
    # 旧实现两域直接并集：1 基镜号去 0 基台账取值=读到邻镜 take（抽卡第二
    # 轮 spec 恒等 → 缓存命中卡死 take 1）；出表镜兜底把 0 基键原样写回
    # 1 域=下游 str(index+1) 错位读（邻镜 take 串门）。统一到 1 基镜号域
    # 再并集解析——同一镜的 in_map 键与台账键正确塌缩成一个槽位。
    led = {}
    for lk, le in entries.items():
        if str(lk).isdigit() and int(lk) >= 0:
            led[int(lk) + 1] = le
        else:
            logging.warning("[LKH3] ledger key %r is not a shot number — skipped in rehash resolution", lk)
    in_numbers = {}
    for k, m in in_map.items():
        if str(k).isdigit() and int(k) >= 1:
            in_numbers[int(k)] = m
        else:
            logging.warning("[LKH3] rehash_map key %r is not a shot number — skipped in resolution", k)
    resolved = {}
    # 全镜兜底（复审 #2）：解析覆盖台账里的【每一个】镜——在表镜按模式解析，
    # 出表镜沿用台账 take。否则清空重跑镜号表会让已抽卡的镜静默回退初稿
    # （spec 恒失配 → 重采+回溯过度扩大+走查误报，三处同病同根）。
    # 台账无条目的镜（从未采样）不入表——主循环按缺省 take 0 处理（初稿）。
    for s in sorted(in_numbers.keys() | led.keys()):
        last = max(0, int((led.get(s) or {}).get("rehash") or 0))
        if s in in_numbers:
            m = int(in_numbers[s] or 0)
            if m == 2 and not allow_advance:
                # refine-only 队列（S1）：抽卡模式不推进 take——用户审的是 take T
                # 草稿，精修必须端出同一 take；推进会让成片与过审草稿静默分叉。
                logging.warning(
                    "[LKH3] shot %s is in reroll mode on the refine arm — take stays at %d without advancing "
                    "(reroll on the first-pass arm; this notice keeps the final film from diverging from the approved draft)", s, last,
                )
                m = 1
            resolved[str(s)] = (last + 1) if m == 2 else (last if m == 1 else 0)
        else:
            resolved[str(s)] = last
    plan["rehash_map"] = resolved
    # 本轮显式重跑表（用户录入的焦点集，含定格/初稿档；R1 深审 A7）：审片
    # 解码范围据此取「本轮焦点镜」而非「历史全部 take>0」——后者会把从未
    # 在本轮动的历史抽卡镜也拖进审片解码。出表镜兜底（来自台账）不算录入。
    plan["rehash_requested"] = sorted(in_numbers.keys())
    plan["rehash_resolved"] = True


def _plan_mismatch_shots(plan, span_entries, ledger_entries):
    """匹配机制判据（2026-11-26 用户定案「B 剧本的一采 latent 不得搭配 A 剧本
    音频」）：逐镜比对【跨度自带 plan_hash】与【当前计划】的 plan_content_hash。
    返回 (失配镜号升序表, legacy 镜号升序表)。跨度/台账缺 plan_hash（旧台账
    条目）→ 计入 legacy（校验跳过，重跑草稿臂后自动武装——重采与缓存命中
    均会回填内容身份）；台账缺 seed/rehash 同按 legacy。镜号越界当前计划
    （跨束/手工陈旧布局）无法重建身份 → 同按 legacy（R1-A P3-7，宁漏判
    不误报也不裸崩）。"""
    mismatch = []
    legacy = []
    ledger_entries = ledger_entries or {}
    for e in span_entries or []:
        try:
            shot = int(e.get("segment"))
        except (TypeError, ValueError):
            continue
        if shot < 1 or shot - 1 >= len(plan["segments"]):
            if shot >= 1:
                legacy.append(shot)
            continue
        ph = e.get("plan_hash")
        if not ph:
            legacy.append(shot)
            continue
        led = ledger_entries.get(str(shot - 1)) or {}
        if "seed" not in led:
            # 台账缺基种子 = 无法重建该镜的剧本身份——按 legacy 跳过（宁漏判
            # 不误报：按 0 兜底会对任何非零基种子的条目误报失配）。
            legacy.append(shot)
            continue
        cur = bundle_mod.plan_content_hash(
            plan, shot - 1, int(led.get("seed") or 0), int(led.get("rehash") or 0))
        if ph != cur:
            mismatch.append(shot)
    return sorted(mismatch), sorted(set(legacy))


def _plan_mismatch_error(shots, arm):
    return (
        f"{arm} aborted: shots {shots} first-pass content belongs to an OLD PLAN (the segment plan changed but the draft was not rerun) — "
        "continuing would produce an A/V-divergent film (visuals pulled by the new prompts while audio still follows the old script). "
        "Rerun the draft arm first (the first pass must cover every shot), then relay/refine."
    )


def _plan_gate_decision(mismatch_shots, legacy_shots, mode, *, arm):
    """匹配闸门分派纯函数（R1 深审 2026-11-27 抽出可测——原内联分派只有
    源码字符串钉，P0/P1 级分派缺陷全靠人眼）。返回 (再生窗集合, 放行告警
    列表, 受控中止文案或 None)。

    auto（默认/未知值）：失配窗 → 计划自适应再生；legacy 镜（升级前采样，
    无法证明同源）→ 【并入再生】（R1-A P1-1：原实现被「失配存在 → 跳过
    legacy 检查」短路——升级过渡期换剧本 = legacy 镜旧代次内容静默 ship
    音画异源。再生=以当前计划满噪重画、出口按当前计划如实盖章，与「台账
    补记撒谎」不同：这是重新生成不是补记）。strict：受控中止。loose/off/
    skip：全放行 + 告警。"""
    notes = []
    regen = set()
    if mismatch_shots:
        if mode == "strict":
            return regen, notes, _plan_mismatch_error(mismatch_shots, arm)
        if mode in ("loose", "off", "skip"):
            notes.append(f"LK_PLAN_MATCH=loose —— 镜 {mismatch_shots} 计划失配，按普通精修放行（音画异源自担）")
        else:
            regen |= set(mismatch_shots)
    if legacy_shots:
        if mode == "strict":
            return regen, notes, (
                f"{arm} aborted: {len(legacy_shots)} shots' first-pass ledger entries are OLD LEDGER (sampled before the upgrade, no content-identity "
                "hash) — their content cannot be proven to match the current segment plan, the match gate refuses to pass them "
                "(guarding against the A/V-divergent film of new-script visuals with old-script audio). "
                "To arm: rerun the draft arm once (both resampling and cache hits backfill the content identity); "
                "to truly skip: environment variable LK_PLAN_MATCH=loose (at your own risk)."
            )
        if mode in ("loose", "off", "skip"):
            notes.append(f"LK_PLAN_MATCH=loose — {len(legacy_shots)} legacy entries passed unverified (A/V divergence at your own risk)")
        else:
            regen |= set(legacy_shots)
            notes.append(f"{len(legacy_shots)} old-ledger entries (pre-upgrade samples) — merged into plan-adaptive regeneration (repainted from full noise under the current plan)")
    return regen, notes, None


def _rehashed_stamp(plan, entries, sampled=None) -> list:
    """审片解码范围用「重跑镜清单」，语义（2026-11-24 R1 深审定稿）：
    1. 录入表（plan["rehash_requested"]，R1 深审 A7）∪ 本轮实际动过内容的镜
       （sampled=重采样∪治愈）——【并集】而非遮蔽：录入表非空时承接治愈的
       邻镜（音频刚变）也曾被漏掉（R1-承接降级 F2）；录入表∩装配镜为空
       （陈旧表 + 收窄的 range）也不再空章回落全片（R1-审片 P2-2 同门）；
    2. 两者皆空 → take>0 全集∩装配镜（无表直调/测试直喂的旧行为；补 ∩ 滤
       ——越界历史 take 不再刷告警/触发全片回落，R1-审片 P2-3）。"""
    seg_nos = set()
    for e in entries or []:
        try:
            seg_nos.add(int(e.get("segment")))
        except (TypeError, ValueError):
            pass
    req = (plan or {}).get("rehash_requested")
    touched = {int(s) for s in (req or []) if int(s) in seg_nos}
    touched |= {int(s) for s in (sampled or []) if int(s) in seg_nos}
    if touched:
        return sorted(touched)
    return sorted(
        int(k) for k, v in ((plan or {}).get("rehash_map") or {}).items()
        if int(v or 0) > 0 and int(k) in seg_nos
    )


def build_plan_from_shot_nodes(*, settings=None, shots, film_settings=None,
                               latent_continue=True, range_start=1, range_end=1,
                               carry_source="chained", clip=None, video_vae=None,
                               audio_vae=None, max_segments=None):
    """Assemble the long-video plan from the composer + ordered LKH3Shot
    nodes / 分镜组 chains.

    ``max_segments``: per-call shot-cap override.  None keeps the legacy
    MAX_SEGMENTS=8 behaviour (legacy callers); the composer passes
    max(MAX_SEGMENTS, len(shots)) so 分镜组 chains lift the 8-shot ceiling.

    ``settings`` (模型设置) is optional legacy fallback: it only contributes the
    CLIP name plus canvas/audio knobs when the 全片提示词设置 node is absent.
    ``film_settings`` (全片提示词设置) supplies the whole-film prompt block —
    prepended to every shot's prompt — and overrides the canvas/audio knobs.
    Linked clip/VAEs (from the 模型设置 node) are baked into the plan as
    objects, which is the only channel a sampler without link inputs can consume.
    Each shot dict carries its own media as tensors (first_frame, last_frame,
    images/videos/audios lists) which are routed through the
    ``connected_by_segment`` tensor channel for this pack's samplers; the same
    media is also materialized as temp-directory files referenced by name in
    the segment entries, which is the channel filename-based media loaders
    read (through ``folder_paths.get_annotated_filepath``).  CLIP
    stays None when no link and no name is available (this pack's samplers
    take it as a link or lazy-load it).
    """
    settings = settings if isinstance(settings, dict) else {}
    film = film_settings if isinstance(film_settings, dict) else {}
    if not isinstance(shots, (list, tuple)) or not shots:
        raise ValueError("Connect at least one MiniMaxH3 Shot / Shot Group / Matrix Storyboard SHOT SEQUENCE output to the Composer shot-sequence input.")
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
            "[LKH3] end shot %d exceeds the connected shot count; clamped to %d (shots 1-%d)",
            end, len(shots), len(shots),
        )
        end = len(shots)
    if start > end:
        logging.info(
            "[LKH3] start shot %d exceeds the connected shot count; clamped to %d",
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
        raw_duration = shot.get("duration")
        try:
            # 显式缺省判定（与矩阵分镜台同契约）：0 是合法输入钳到下界，
            # 不能被 or 当成缺省变 5；OverflowError 兜 json 扩展常量 Infinity。
            duration = max(MIN_DURATION, min(MAX_DURATION,
                        5 if raw_duration in (None, "") else int(raw_duration)))
        except (TypeError, ValueError, OverflowError):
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

    # 画布源镜：range 内首个「未静音」的镜（start 未静音时行为逐位不变）。
    # 静音 stub 零媒体会把 adaptive 画布打回 16:9 回落 → film_identity 变 →
    # 整片换束重采，直接违反静音承诺，故跳过静音镜选画布源。
    first_conn = {}
    for _canvas_idx in range(start, end + 1):
        _canvas_shot = shots[_canvas_idx - 1]
        if not (isinstance(_canvas_shot, dict) and _canvas_shot.get("muted")):
            first_conn = connected_by_segment.get(_canvas_idx) or {}
            break
    if not first_conn:
        first_conn = connected_by_segment.get(start) or {}  # 全 range 静音：回落旧行为
    source_width, source_height = _connected_source_size(first_conn)
    width, height = _media().calculate_canvas(aspect, megapixels, source_width, source_height)

    # Linked clip/VAEs win; names are the legacy fallback.  Samplers without
    # link inputs can only consume objects baked into the plan.
    video_vae = video_vae if video_vae is not None else (
        comfy_nodes.VAELoader().load_vae(video_vae_name)[0] if video_vae_name else None
    )
    audio_vae = audio_vae if audio_vae is not None else (
        comfy_nodes.VAELoader().load_vae(audio_vae_name)[0] if audio_vae_name else None
    )
    if clip is None and not clip_name:
        logging.warning(
            "[LKH3] plan carries no CLIP (model settings not wired, no direct CLIP wire either): "
            "segmented sampling will fail; connect the CLIP directly to the sampling node."
        )
    if video_vae is None or audio_vae is None:
        logging.warning(
            "[LKH3] plan carries no video/audio VAE: decoding needs them; "
            "wire the VAEs directly to the sampling node."
        )

    return {
        "version": 1,
        "segments": segments,
        "count": len(segments),
        "rehash_map": {},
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
            "CLIP not ready: connect the model-settings node's CLIP to the sampling node, or select a CLIP name in the model settings."
        )
    clip = comfy_nodes.CLIPLoader().load_clip(plan["clip_name"], "minimax")[0]
    clip = _model_estimate_loading(clip, "TE text encoder")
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
        if adapter_mod.is_h3_adapter_sd(weights):
            # pi-H3 蒸馏适配器：diffusers 键 + 整张量替换半，走专用应用器
            #（常规风格 LoRA 不路由）。可与风格 LoRA 共存，按行序应用。
            patched = adapter_mod.apply_h3_adapter(
                patched, weights, name, float(entry.get("strength_model", 1.0))
            )
            continue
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


def _tail_latent_of(video):
    """末 2 token 尾窗（锐度锚参考的来源，懒解码用）。T<2 取整窗。
    暂存是纯 CPU 切片零装载；像素解码延迟到真正构建条件化时。"""
    return (video[..., -2:, :, :] if int(video.shape[2]) >= 2 else video
            ).detach().to("cpu")


def _decode_anchor_image(plan, tail_latent, label):
    """尾窗 latent → 锐度锚参考图（主循环构建与治愈构建共用的唯一实现——
    两处各写一份会漂移：日志措辞已经分叉过一次）。解码失败返回 None（跳过
    参考不阻断构建）。调用方须已持 plan["video_vae"]，且搭本次构建的 VAE
    装载便车（解码不引入额外装载）。"""
    if tail_latent is None or plan.get("video_vae") is None:
        return None
    try:
        with torch.no_grad():
            _pframes = plan["video_vae"].decode(tail_latent)
            if _pframes.ndim == 5:
                _pframes = _pframes.reshape(-1, *_pframes.shape[-3:])
            _img = _pframes[-1:].clamp(0.0, 1.0).detach().to("cpu")
        logging.info("[LKH3] %s sharpness-anchor reference image decoded (piggybacked on the conditioning VAE load)", label)
        return _img
    except Exception as exc:
        logging.warning("[LKH3] %s sharpness-anchor reference decode failed (skipped): %s", label, exc)
        return None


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


# ── 出口音频治愈（2026-11-21 音频接缝定案）─────────────────────────────────
# 问题：锚点库「编辑区间截断、区间外零重采」对音频语义是显形的——重跑镜之后
# 的命中镜，其身体开头的韵律/语气按【旧世代上游尾巴】生成后烤进 latent，播
# 放时新内容接旧语境 = 语调语气断层。（锚点 2026-11-22 起最新写入获胜——
# 旧注「锚点不可变 → 永不自愈」失效：编辑上游后，下游本轮仍按旧代次命中
# （缓冲滞后批准窗口），缝产生于本轮；治愈的价值面 = 本轮成片与接力成片的
# 即时修复。下轮整片跑下游按新锚点代次整镜重采自然承接——治愈文件届时成为
# 孤儿（接力路径按台账键直读，不受影响），这是设计内收敛而非治愈失效。）
# 不变量：命中镜 i 的身体按「上游当时存储尾部」续写，台账 carry_hash 即该尾
# 部的哈希 → pair_hash(carry_tail(stored[i-1])) == carry_hash。破 = 缝。
# 治愈 = 音频-only 重采：视频整镜钉死（位级不变，键/下游全稳），音频头窗钉
# 上游当前存储尾（修出口缝），尾窗按静音门钉回锚点（修下游缝——钉扎保持
# carry_tail 逐位，台账/锚点/下游键全稳）。尾窗非静音（台词跨镜）不钉 →
# 不变量在下一镜仍破 → 级联治愈，遇静音尾窗/短镜/片尾收敛；治愈把实际消费
# 的上游尾哈希记进台账 audio_heal_carry，级联跨轮幂等收敛（不重复付费）。


def _audio_seam_broken(prev_samples, entry, *, anchor_tail=None) -> bool:
    """音频接缝不变量判定。

    基准选择（2026-11-28 用户拍板「音频参考视频锚点」）：
    - anchor_tail 在（紧邻上游的锚世代凭证：pending_anchors 本轮采样缓冲
      优先，锚点库文件回退）→ **锚点世代基准**：比对凭证尾 vs 台账期望。
      依赖宽度=1——上游重采推进锚 → 破（治愈紧邻镜）；上游未动或仅治愈
      （治愈不进 pending，锚文件不推进）→ 持，**链在此截断**（断点=剪辑点
      语义，与视频锚点同构）。收敛：紧邻镜治愈后键推进，第二轮键接合命中
      （锚基准持），全片两轮稳定。
    **双条件破（2026-11-28 循环根治）**：世代错位 ≠ 自动治愈——还需 prev 尾
    ≠expected（实际缝存在）。单条件会把「治愈记账世代≠锚文件世代」的剪辑点
    下游每轮重治愈（实机循环：改镜3→镜13 每轮治愈），双条件后：prev尾==
    expected ⟹ 本镜头已对齐实际播放上游尾（无缝不变量）⟹ 豁免（剪辑点保留）。
    - anchor_tail 缺（chained 模式/首跑未提交/LK_HEAL_BASIS=chain 逃生舱/
      手动目录）→ **chain 基准**（旧行为）：比对 prev_samples（上一镜当前
      存储内容）尾——治愈输出成为下一镜判定基准 → 链传播到静音门收敛
      （对话片=滚到片尾）。语义自洽但无界，保留为逃生舱。

    prev_samples 在两条触发路径都已在内存（命中=缓存载入、重采=本轮输出）。
    carry_hash 为 none（冷启动存量）无从比对，两基准同判不破。"""
    if not getattr(prev_samples, "is_nested", False):
        return False
    carry_hash = (entry or {}).get("carry_hash")
    if carry_hash in (None, "", "none"):
        return False
    expected = entry.get("audio_heal_carry") or carry_hash
    if anchor_tail is not None:
        # 双条件破（2026-11-28 循环根治）：世代错位（凭证≠expected）**且**实际
        # 缝存在（prev 尾≠expected）。第二条是无缝不变量的直接应用——carry_hash
        # 的定义=本镜采样时实际咬的上游尾哈希 → prev尾==expected ⟹ 本镜头已
        # 对齐当前实际播放的上游尾 ⟹ 无缝。只查第一条会把「治愈记账世代 ≠
        # 锚文件世代（治愈不提交锚，R1-A #2 修复后的既定语义）」的剪辑点下游
        # 每轮重治愈（实机循环：改镜3 → 镜13 每轮治愈，05:46 日志实锤）。
        anchor_broken = bundle_mod.pair_hash(*bundle_mod.carry_tail(*anchor_tail)) != expected
        if not anchor_broken:
            return False
        pv, pa = prev_samples.unbind()
        return bundle_mod.pair_hash(*bundle_mod.carry_tail(pv, pa)) != expected
    pv, pa = prev_samples.unbind()
    return bundle_mod.pair_hash(*bundle_mod.carry_tail(pv, pa)) != expected


def _anchor_generation_tail(pending_anchors, index, bundle_dir, film_key):
    """镜 index 接缝判定的锚世代凭证（2026-11-28 锚点基准）。

    取自上一镜（index-1）的锚世代：pending_anchors 本轮采样缓冲优先（本轮
    重采镜的新尾，轮末才落盘），锚点库文件回退（历史世代）。治愈镜两处都
    不在（治愈不采样、不提交锚）→ 凭证止于编辑镜 → 链截断。返回 (video,
    audio) 尾窗对；None = 无凭证（调用方回落 chain 基准）。

    已知边界（R1-C S1 / R1-A #3 2026-11-28）：①运行中断丢 pending 缓冲 →
    锚文件停旧世代、台账 expected 已被更晚治愈推进 → 恒破一次（真实修缝）后
    收敛；②反向（凭证超前：后轮推进锚、本镜存储未跟上）恒破 → 无谓治愈一次
    （内容 churn，一轮收敛）；③子集起跑锚命中镜的判定与锚定接合条件自重复
    → 恒持，真实缝漏修（chain 逃生舱可捕获）。三者均为一轮收敛的边界，凭证
    无世代新鲜度校验是有意取舍：校验需引入第三对照源，复杂度不值。"""
    pending = pending_anchors.get(str(index - 1)) if index > 0 else None
    if pending is not None:
        return pending[0], pending[1]
    if index <= 0:
        return None  # 首镜无上一镜（R1-A #5：回退与 pending 同守卫，防探测 seg000）
    tail = bundle_mod.load_anchor_tail(bundle_dir, index - 1, film_key=film_key)
    if tail is not None:
        return tail[0], tail[1]
    return None


def _anchor_advance_route(entry, *, carry_source, spec_stable) -> bool:
    """锚代次推进承接路由判定（2026-11-23 用户拍板 A，替代「下轮整镜承接」）。

    背景：锚点最新写入获胜（2026-11-22 语义）后，上游抽卡/重采推进锚点文件，
    下游 spec 稳定镜的键【必然】失配（台账 carry 还是旧锚代次的哈希）——旧
    语义让这类 miss 走整镜重采，视频连内容一起换掉（用户只批准了上游的改动），
    且一代次推进一轮、21 镜片要滚 ~10 轮才收敛（2026-11-23 实机取证：6bd8371a
    三轮日志逐镜对齐）。路由 = 音频治愈承接：视频钉死（字节逐位不变），音频
    头窗桥接当前上游，落盘写本轮计算键 + 台账键字段推进 → 下轮键接合直接
    命中，收敛一轮完成。仅锚点模式行走：chained 的键失配 = 整片推翻语义，
    整镜重采是用户本意；冷启动存量（carry=none）无从比对，照常重采一次。"""
    if not spec_stable:
        return False
    if not str(carry_source or "chained").startswith("anchor"):
        return False
    entry = entry or {}
    if entry.get("carry_hash") in (None, "", "none"):
        return False
    return bool(entry.get("key"))


def _build_heal_latent(bundle_av, cached_video, cached_audio, prev_samples, foot_audio, pin_foot):
    """出口治愈的 masked AV latent（布局与 _carry_latent 同款单通道 mask——
    通道形 mask 会被 prepare_mask/KSamplerX0Inpaint 重解释，见其内注释）。
    视频：整镜 mask 0（采样器逐步恢复 = 位级保持缓存内容）。
    音频：头窗 mask 0 = 上游当前存储尾；尾窗 mask 0 = 锚点 audio（静音门通过
    时）；中段 mask 1 = 同 prompt + 声音锚条件化下重采。
    注意：采样器对钉死行只是【语义保持】——euler 末步更新在 fp32 上留 ~4e-7
    残差（钉扎在调用局部副本上，euler 的 x 携带上一步残差，末步 (li+r)−r 往
    返不归零），pair_hash 是原始字节哈希 → 治愈输出在落盘前必须回写被钉窗口
    的源字节（见 _heal_audio_seam），位级契约才成立。"""
    video, audio = nested_av_parts(bundle_av)
    if tuple(video.shape) != tuple(cached_video.shape) or tuple(audio.shape) != tuple(cached_audio.shape):
        raise ValueError("heal template shape mismatch")
    head = min(CARRY_AUDIO_STEPS, int(audio.shape[-1]))
    video.copy_(cached_video.to(video))
    audio.zero_()
    # 头/尾钉扎窗与 _carry_latent 同款两侧钳位：上一镜/锚点音频短于窗口时取
    # 其整窗（caller 的 HEAL_MIN_AUDIO_STEPS 门保证正常路径 head 恒 = 36 且
    # 两窗不重叠）；mask 与粘贴跨度严格一致，不留「mask 0 但内容为模板零」的
    # 静音钉死行。
    if not getattr(prev_samples, "is_nested", False):
        raise ValueError("heal requires nested previous_samples for the pinned head window")
    _, prev_audio = prev_samples.unbind()
    head_prev = min(head, int(prev_audio.shape[-1]))
    audio[..., :head_prev] = prev_audio[..., -head_prev:].to(audio)
    if pin_foot and foot_audio is not None:
        head_foot = min(head, int(foot_audio.shape[-1]))
        audio[..., -head_foot:] = foot_audio[..., -head_foot:].to(audio)
    video_mask = torch.zeros((video.shape[0], 1, *tuple(video.shape[2:])),
                             device=video.device, dtype=torch.float32)
    audio_mask = torch.ones((audio.shape[0], 1, *tuple(audio.shape[2:])),
                            device=audio.device, dtype=torch.float32)
    audio_mask[..., :head_prev] = 0.0
    if pin_foot and foot_audio is not None:
        audio_mask[..., -head_foot:] = 0.0
    out = dict(bundle_av)
    out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return out


def _heal_audio_seam(plan, index, previous_samples, entry, cache_key, *, model, bundle_dir,
                     seg_seed, steps, shift_video, shift_audio, sampler_name, scheduler, cfg,
                     progress, external_noise, external_sigmas, external_sampler,
                     voice_anchor, clip, release_clip, lora_cache, ledger,
                     anchor_tail_latent=None, load_key=None):
    """治愈镜头 index 的音频（触发点：主循环命中镜 / 循环后越界级联，两处共用）。

    门禁任一不过即返回 (None, clip) 并 log 原因：音频须为模型生成
    （lock_source 预检 + is_original_audio 权威兜底，reference_only/native
    可治愈）；音频步数 ≥ HEAL_MIN_AUDIO_STEPS（短镜/静音 stub）；锚点 audio
    在（钉扎目标 = 下游已消费的状态，无锚点即无凭证）；缓存文件在。
    load_key：治愈内容的读取键（默认 = cache_key）。锚代次承接路由（2026-11-23）
    的键已随上游推进而变化——内容要按台账旧键读、落盘由调用方写本轮计算键。
    返回 (healed_samples 或 None, clip)。"""
    segments = plan["segments"]
    segment = segments[index]
    # 廉价预检：台账明记 lock_source 的直接拦（免整段 IO）；旧台账无字段 /
    # reference_only / native 的放行，由构建后的 is_original_audio 权威兜底。
    if str((entry or {}).get("audio_mode") or "") == "lock_source":
        logging.info(
            "[LKH3] shot %d audio seam heal skipped: audio_mode=lock_source (audio comes from the source file)",
            index + 1,
        )
        return None, clip
    cached = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_FIRST, index,
                                     key=load_key or cache_key)
    if cached is None:
        logging.warning("[LKH3] shot %d audio seam heal skipped: cache file missing (key %s...)",
                        index + 1, str(cache_key)[:8])
        return None, clip
    cached_video, cached_audio = cached["video"], cached["audio"]
    if int(cached_audio.shape[-1]) < HEAL_MIN_AUDIO_STEPS:
        logging.info(
            "[LKH3] shot %d audio seam heal skipped: audio span is %d steps < the minimum %d steps (short shot / muted stub) - "
            "cascade stops here", index + 1, int(cached_audio.shape[-1]), HEAL_MIN_AUDIO_STEPS,
        )
        return None, clip
    foot = bundle_mod.load_anchor_tail(bundle_dir, index, film_key=plan.get("film_key"))
    if foot is None:
        logging.warning(
            "[LKH3] shot %d audio seam heal skipped: no anchor (no proof of the downstream continuation state) - cascade stops here",
            index + 1,
        )
        return None, clip
    foot_audio = foot[1]
    pin_foot = False
    tail_db = float("-inf")
    probe_ok = False
    try:
        tail_db = audio_rms_db(
            decode_audio_tail(plan["audio_vae"], foot_audio, CARRY_AUDIO_STEPS)["waveform"])
        probe_ok = True
    except Exception as exc:
        logging.warning("[LKH3] shot %d heal tail-window mute-gate probe failed (no pinning): %s", index + 1, exc)
    # 静音门方向（R2 深审 P1）：静音才钉、响不钉——上线曾写 >=（反义），
    # 判定收敛到 audio_ops.heal_pin_foot 单点（测试钉住方向）。
    pin_foot = heal_pin_foot(tail_db, probe_ok=probe_ok)
    if pin_foot:
        logging.info("[LKH3] shot %d audio seam heal: tail window silent (%.1f dB) -> pinned back to the anchor, seam not carried downstream",
                     index + 1, tail_db)
    elif probe_ok:
        logging.warning(
            "[LKH3] shot %d audio seam heal: tail window not silent (%.1f dB, dialogue spans the cut) -> no pinning, "
            "the seam carries into the next shot and healing continues there (audio-only, per-shot convergence)", index + 1, tail_db,
        )

    if clip is None:
        clip = _load_clip(plan)
    conn = dict((plan.get("connected_by_segment") or {}).get(index + 1) or {})
    _va = None
    # audio_vae None 守卫（R1 深审 A10，与 _decode_anchor_image 的 video_vae
    # 守卫对称）：该配置下后续构建本就会失败，守卫把 AttributeError 前移成
    # 干净的锚缺席。
    if (voice_anchor and plan.get("audio_vae") is not None
            and getattr(previous_samples, "is_nested", False)):
        _va = voice_anchor_audio(plan["audio_vae"], previous_samples.unbind()[1])
    # 锐度锚参考图（2026-11-21 残余#3）：治愈重建的条件化必须与该镜正常构建
    # 同构——缺锚图会让治愈重采的视频侧偏离「整片在该位置会采的内容」。来源
    # 与主循环同款（上一镜尾窗，懒解码搭本构建的 VAE 装载便车）。
    _anchor_img = None
    if bool(plan.get("sharpness_anchor", False)):
        _anchor_img = _decode_anchor_image(plan, anchor_tail_latent, f"镜头{index + 1} 治愈条件化：")
    ledger.begin(f"条件化(出口治愈 镜头{index + 1})")
    try:
        bundle = build_segment_bundle(
            plan, index, clip=clip, connected=conn,
            extra_ref_images=[_anchor_img] if _anchor_img is not None else None,
            extra_ref_audios=[_va] if _va is not None else None,
        )
    finally:
        ledger.end()
    if release_clip and clip is not None:
        _release_clip(plan, clip)
        clip = None
    # lock_source 的音频来自源文件（非模型生成），治愈无从谈起；reference_only
    # 与 native 的音频都是模型生成 → 可治愈。is_original_audio 是装配后的权威
    # 判定（旧台账可能没有 audio_mode 字段，entry 预检不可靠）。
    if bundle.get("is_original_audio"):
        logging.info(
            "[LKH3] shot %d audio seam heal skipped: audio is source-locked (lock_source) - cascade stops here",
            index + 1,
        )
        return None, clip
    bundle = dict(bundle)
    bundle["av_latent"] = _build_heal_latent(
        bundle["av_latent"], cached_video, cached_audio, previous_samples, foot_audio, pin_foot)

    seg_model = _apply_model_loras(model, segment.get("loras") or [], lora_cache)
    _hv, _ = nested_av_parts(bundle["av_latent"])
    ledger.begin(f"出口治愈(镜头{index + 1})",
                 tokens=int(_hv.shape[2]) * int(_hv.shape[3]) * int(_hv.shape[4]))
    try:
        healed = _sample_bundle(
            seg_model, bundle,
            steps=int(steps), shift_video=float(shift_video), shift_audio=float(shift_audio),
            sampler_name=sampler_name, scheduler=scheduler, seed=seg_seed, cfg=float(cfg),
            progress=progress,
            external_noise=external_noise, external_sigmas=external_sigmas,
            external_sampler=external_sampler, schedule_tag=f"(出口治愈镜头{index + 1})",
        )
    finally:
        ledger.end()
    # 位级回写（R1 审查发现）：KSamplerX0Inpaint 的钉扎在调用局部副本上进行，
    # euler 的 x 携带上一步残差——末步 (li+r)−r 的 fp32 往返留 ~4e-7 残差，
    # 而 pair_hash 是原始字节 sha256，不回写则治愈输出的视频尾/钉扎音频尾哈希
    # 必然翻转 →「钉扎保持 carry_tail 逐位」失效 → 级联永不停在静音尾窗。
    # 被钉窗口的语义就是源张量本身：回写源字节把契约做实（视频整镜=缓存逐位；
    # 音频中段是真重采内容，不动）。回写后治愈镜的 carry_tail 与锚点逐位一致
    # → 键/台账/下游稳定，级联在静音尾窗真收敛。
    _hv, _ha = healed["samples"].unbind()
    _hv.copy_(cached_video.to(_hv))
    if getattr(previous_samples, "is_nested", False):
        _prev_a = previous_samples.unbind()[1]
        _head = min(CARRY_AUDIO_STEPS, int(_ha.shape[-1]), int(_prev_a.shape[-1]))
        _ha[..., :_head] = _prev_a[..., -_head:].to(_ha)
    if pin_foot:
        _head_f = min(CARRY_AUDIO_STEPS, int(_ha.shape[-1]), int(foot_audio.shape[-1]))
        _ha[..., -_head_f:] = foot_audio[..., -_head_f:].to(_ha)
    # 治愈的 noise_mask（视频全 0）随 _sample_bundle 的 out=dict(av_latent) 流出，
    # 会进 collected → 整片输出 latent 的公共 mask 通道（对包内消费者惰性，但对
    # 外部尊重 denoise_mask 的采样器是「整镜不可再生」的脚枪）——弹出，让治愈
    # 镜与缓存命中镜同构（装配端按缺失填 1）。
    healed.pop("noise_mask", None)
    return healed, clip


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
        # 种子口径（M2）：台账 spec 的 seed 含重掷偏移——比对必须同式，否则
        # take>0 的上游镜恒失配 → 回溯过度扩大（违反单镜工作流零扰动）。
        _bbase = int(seed) if seed_policy == "fixed" else int(seed) + k
        back_seed = _bbase + int(entry.get("rehash") or 0) * REHASH_SEED_STRIDE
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


def _assemble_whole_av_latent(collected, audio_mode, latent_continue, start, end, plan=None,
                              sampled=None):
    """Concatenate the executed segments into one whole-video AV latent.

    Carried heads are already trimmed by the caller (except single-shot runs,
    which keep the head and record it via ``lk_layout["head_trim"]`` — see the
    single-shot note in run_long_video), so the packed latent decodes into the
    concatenated output frames.  ``lk_layout`` records the per-segment token
    counts (the refine pass's slicing map).  ``sampled`` = 本轮实际动过内容的镜
    （重采样∪治愈）——审片章的第二优先级来源（空重跑表时不静默回落全片）。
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
            # 计划侧内容身份随行走（匹配机制的接力/精修校验依据）
            **({"plan_hash": item["plan_hash"]} if item.get("plan_hash") else {}),
            # 逐镜帧缓存章：本跨度内容键（缓存关闭时不盖——下游帧缓存臂停用）
            **({"key": item["key"]} if item.get("key") else {}),
        })
        video_offset += tokens
        audio_offset += audio_steps
    misaligned = _clip_grid_misaligned(
        (e["segment"], e["video_tokens"], bool(item.get("cropped")))
        for e, item in zip(entries, collected)
    )
    if misaligned:
        detail = ", ".join(f"shot{s}(start phase {p}, expected {xp})" for s, xp, p in misaligned)
        logging.warning(
            "[LKH3] decode grid misalignment: %s — the first-token phase of these shots does not satisfy start ≡ trim (mod 5); "
            "whole-film decoding will show an exposure jolt on the first frame of each 17-frame blend window (periodic flicker). "
            "Usually caused by a cold-started opening shot (no continuation head) shifting the downstream boundary phase — rerun the draft arm so the "
            "opening shot continues from the previous-shot tail (a known cost for multi-shot films with latent_continue off).", detail,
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
            # 本轮被重跑的镜——草稿审片节点据此自动解码重跑镜，无需用户二次
            # 录入镜号表（2026-11-21 审片节点定案）。三级优先：重跑表 ∩ 装配镜
            # （R1 深审 A7）> 本轮实际采样/治愈（2026-11-24：空表不再空章——
            # range 单镜重跑+清空重跑表是日常动作）> take>0 全集（旧行为）。
            "rehashed": _rehashed_stamp(plan, entries, sampled=sampled),
            # 逐镜帧缓存章：束目录随行（AV 解码的缓存文件地址）。缺省=下游
            # 帧缓存臂停用，走原整片解码（升级零失效）。
            **({"bundle_dir": plan["bundle_dir"]} if isinstance(plan, dict) and plan.get("bundle_dir") else {}),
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
            display_name="MiniMaxH3 First-Pass Relay (LK)",
            category="LK/MiniMax H3 Integration",
            description="Loads the cached first-pass draft from the project bundle as a packed AV latent.",
            inputs=[
                io.Custom(SEGMENT_TYPE).Input(
                    "segments", display_name="Segment Plan",
                    tooltip="Connect the Segment Plan output of MiniMaxH3 Composer — provides the project bundle directory, shot range and canvas identity.",
                ),
            ],
            outputs=[
                io.Latent.Output(
                    "av_latent", display_name="AV Latent",
                    tooltip="The rebuilt packed first-pass draft AV latent (with lk_layout) — connect to the learned upscale node's av_latent to start the relay.",
                ),
                io.Custom(SEGMENT_TYPE).Output(
                    display_name="Segment Plan",
                    tooltip="Segment Plan passthrough (returns the input as-is) — lets downstream nodes after the relay (learned upscale / second-pass refine) "
                            "wire up nearby instead of running a long line from the Composer node.",
                ),
            ],
        )

    @classmethod
    def execute(cls, segments):
        plan = segments if isinstance(segments, dict) else None
        if not plan or not plan.get("segments"):
            raise ValueError(
                "First-Pass Relay is missing the Segment Plan — connect the MiniMaxH3 Composer's Segment Plan output to this node."
            )
        bundle_dir = plan.get("bundle_dir")
        if not bundle_dir or not plan.get("cache_enabled"):
            raise ValueError(
                "First-pass relay needs the project bundle cache (bundle dirs are fully automatic: output/LK_H3_projects/, one bundle per film; "
                "LK_BUNDLE_ROOT relocates the root) — this node is unavailable while the cache is off via LK_SEGMENT_CACHE=0."
            )
        # plan["range"] 是 1 基闭区间（与一跑/精修消费者同口径 -1）
        rng = plan.get("range") or {}
        start = int(rng.get("start", 1)) - 1
        end = int(rng.get("end", plan.get("count", 1))) - 1
        manifest = bundle_mod.load_manifest(bundle_dir) or {}
        first_entries = manifest.get("first") or {}
        # 匹配闸门（2026-11-26 用户定案「B 剧本的一采 latent 不得搭配 A 剧本
        # 音频」）：束内内容代次 vs 当前计划逐镜比对，失配即受控中止——这是
        # 「文档换剧本后未重跑草稿直接开二采」事故的源头闸门（精修会以新计划
        # 条件化重绘旧代次画面而音频 keep 旧剧本）。legacy 条目（无 plan_hash）
        # 跳过并计数提示，重跑草稿臂后自动武装。
        _mm, _legacy = _plan_mismatch_shots(
            plan,
            [{"segment": int(k) + 1, "plan_hash": e.get("plan_hash")}
             for k, e in first_entries.items() if start <= int(k) <= end],
            first_entries,
        )
        if _mm:
            raise RuntimeError(_plan_mismatch_error(_mm, "first-pass relay"))
        if _legacy:
            logging.info(
                "[LKH3] first-pass relay: %d shots are old-ledger entries (no content-identity hash) — match check skipped; "
                "armed automatically after rerunning the draft arm once (resampling and cache hits both backfill)", len(_legacy),
            )
        collected = []
        cropped_flags = []
        audio_mode = None
        for index in range(start, end + 1):
            entry = first_entries.get(str(index))
            if not entry:
                raise RuntimeError(
                    f"Shot {index + 1} has no first-pass cache — run the draft (first pass) once first. Bundles are located automatically "
                    "by film identity (switching model/canvas/shot count switches the bundle dir; the 'project bundle' log line shows the current path)."
                )
            _entry_ph = entry.get("plan_hash")
            data = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_FIRST, index,
                                           key=entry.get("key"))
            if data is None:
                raise RuntimeError(
                    f"镜头{index + 1} 的缓存文件缺失（键 {str(entry.get('key'))[:8]}…）——"
                    "The bundle directory was swept; rerun the draft arm to backfill before relaying."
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
                raise RuntimeError(f"Shot {index + 1} is empty after trimming the continuation head — cache anomaly; rerun the draft arm.")
            collected.append({
                "segment": index + 1,
                "video": video.contiguous(),
                "audio": audio.contiguous(),
                "audio_mode": entry.get("audio_mode"),
                # 逐镜帧缓存章（2026-11-28 实机补）：接力内容=缓存跨度逐位载入，
                # 键=台账内容键（与一跑采样命中路径同口径）——缺此章下游帧缓存
                # 臂认证门拒绝、恒走整片解码（首战实机日志坐实的漏盖路径）。
                **({"key": entry.get("key")} if entry.get("key") else {}),
            })
            audio_mode = audio_mode or entry.get("audio_mode")
        video = torch.cat([item["video"] for item in collected], dim=2)
        audio = torch.cat([item["audio"] for item in collected], dim=-1)
        entries = []
        video_offset = audio_offset = 0
        for item in collected:
            tokens = int(item["video"].shape[2])
            steps = int(item["audio"].shape[-1])
            idx = item["segment"] - 1
            _entry_ph = (first_entries.get(str(idx)) or {}).get("plan_hash")
            entries.append({
                "segment": item["segment"],
                "video_offset": video_offset, "video_tokens": tokens,
                "audio_offset": audio_offset, "audio_steps": steps,
                "frames": _pixel_frames_from_latent_t(tokens),
                # 计划侧内容身份随行走（下游精修的匹配校验依据）
                **({"plan_hash": _entry_ph} if _entry_ph else {}),
                # 逐镜帧缓存章：本跨度内容键随行
                **({"key": item["key"]} if item.get("key") else {}),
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
            detail = ", ".join(f"shot{s}(start phase {p}, expected {xp})" for s, xp, p in misaligned)
            if start == 0:
                raise RuntimeError(
                    f"First-pass relay aborted: cached spans of {detail} break the H3 decode grid alignment — cold-started shots "
                    "(no continuation of the previous-shot tail at the start) shift downstream boundary phases; output shows 17-frame "
                    "periodic flicker and hard-cut seams. Rerun the draft arm once first (covering just these shots is enough; the new "
                    "first pass makes the opening shot continue the previous tail automatically and alignment recovers), then relay again."
                )
            logging.warning(
                "[LKH3] fragment relay (from shot %d) decode grid misalignment: %s — the fragment latent's decode grid restarts "
                "at its own 0: if the opening shot is a trimmed span (expected phase 2) it lands on fragment phase 0, and in-fragment "
                "cold-started spans (full length congruent 2) also drift downstream boundary phases. Neither can be fixed at load time "
                "(alignment depends on not-yet-loaded upstream content) — when the fragment delivers on its own these shots' decode "
                "blend windows show 17-frame periodic exposure jolts; whole-film relay is unaffected by the fragment restart.",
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
                # 逐镜帧缓存章：束目录随行（接力输出直连 AVDecode 的草稿预览链）
                **({"bundle_dir": bundle_dir} if bundle_dir else {}),
            },
        }
        logging.info(
            "[LKH3] first-pass relay: loaded shots %d-%d from bundle %s (%d tokens, continuation head trimmed) — the relay uses "
            "the draft-time results (the bundle's current generation); rerun the draft arm first for shots whose prompts/params changed."
            "Note: if this queue also runs the draft arm and the relay executes before it persists, this output is the older generation "
            "(classic symptom: downstream sees new visuals with old audio) — bypass this node in draft-rerun queues, "
            "or run the relay arm separately after the draft finishes",
            os.path.basename(bundle_dir), start + 1, end + 1, int(video.shape[2]),
        )
        # 分段计划直通（2026-11-26 用户定案）：下游就近接线，数据与输入同对象。
        return io.NodeOutput(out, segments)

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
            "[LKH3] external dual-clock sampler audio split (%d) does not match this shot (%d) — this shot switches to the built-in dual-clock sampler built from its own audio length",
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
            # σ 数组每个窗口复述一遍对外接调度用户是噪音——只报步数与首尾值；
            # LK_DEBUG=1 时补完整数组（排障场景：外接调度未达 SCA 的静默替换）。
            logging.info("[LKH3] sampling schedule%s: %d steps (sigma %.3f->%.3f)",
                         schedule_tag, len(_sig) - 1, _sig[0], _sig[-1])
            if os.environ.get("LK_DEBUG", "").strip():
                logging.info("[LKH3] sampling schedule%s full sigmas: %s", schedule_tag, _sig)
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
    # 步时拆分仪表（2026-11-27 装载/采样定责）：首步耗时装载+首层流式，
    # 后续步≈纯流式+计算——二者的比值直接判定「182s 里装载占多少」。
    _t_sample_start = time.perf_counter()
    _step_times = []
    if progress is not None:
        def progress_callback(step, x0, x, total):
            _step_times.append(time.perf_counter())
            preview_bytes = None
            if previewer is not None:
                try:
                    latent = x0.tensors[0] if getattr(x0, "is_nested", False) else x0
                    preview_bytes = previewer.decode_latent_to_preview_image("JPEG", latent)
                except Exception:
                    preview_bytes = None
            progress.update_absolute(progress.current + 1, progress.total, preview_bytes)
    else:
        def progress_callback(step, x0, x, total):
            _step_times.append(time.perf_counter())
    sampled = guider.sample(
        noise, samples, sampler, sigmas,
        denoise_mask=av_latent.get("noise_mask"),
        seed=int(seed), disable_pbar=disable_pbar,
        callback=progress_callback,
    )
    if logging.getLogger().isEnabledFor(logging.INFO) and _step_times:
        _t_end = time.perf_counter()
        _deltas = [_step_times[0] - _t_sample_start] + [
            _step_times[k] - _step_times[k - 1] for k in range(1, len(_step_times))]
        # 步回调在【步完成后】触发：首步增量=装载+首步；末段增量含收尾。
        _head = _deltas[0]
        _rest = _deltas[1:]
        _rest_avg = (sum(_rest) / len(_rest)) if _rest else 0.0
        logging.info(
            "[LKH3] per-step timing %s: total %.1fs | first step %.1fs (incl. load/streaming cold start) | "
            "remaining %d steps avg %.1fs (streaming + compute) %s",
            schedule_tag, _t_end - _t_sample_start, _head, len(_rest), _rest_avg,
            " | includes preview-encode overhead" if previewer is not None else "",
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
    _restore_aimdo_degradation()
    plan = segments
    if not isinstance(plan, dict) or not plan.get("segments"):
        raise ValueError("Connect the storyboard node's 'segments' output to the long video sampler.")
    # 浅拷贝（M1b 防御深度）：上游节点（rehash/composer）的输出对象会被
    # ComfyUI 队列缓存复用——本 runner 对 plan 的全部改写（rehash 解析/
    # 幂等标记/lk_layout）必须落在副本上，不得持久进缓存对象。
    plan = dict(plan)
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
    # 当前世代内容——「旧锚点续接 + 新尾帧参考混世代」在常态闭环下不会发生；
    # 唯一例外是锚定键匹配但缓存文件缺失（外部清理/并发写）回落采样：carry
    # 取锚点世代、锐度锚参考图取存储世代——仅影响锐度参考统计量，非身份键。
    # 锚点模式与锐度锚可同开（互斥守卫已删，见 2026-11-18 定案）。
    sharpness_anchor = bool(plan.get("sharpness_anchor", False))
    # 声音锚（锐度锚的音频同构）：上一镜音频最响窗解码为附加参考音频，压制
    # 重跑 take 的音色漂移。改变条件化 → 进缓存键（切开关 = 全部换代一次）。
    voice_anchor = bool(plan.get("voice_anchor", False))
    # 出口音频治愈：接缝不变量破时对命中镜做音频-only 重采。不改条件化配方
    # → 不进缓存键（切开关不换代）。LK_AUDIO_HEAL=off = 紧急逃生舱。
    audio_seam_heal = (bool(plan.get("audio_seam_heal", False))
                       and os.environ.get("LK_AUDIO_HEAL", "").strip().lower() != "off")
    # 抽卡轮顺延（2026-11-23 用户拍板候选1）：抽卡节点对「表非空+抽卡模式」盖
    # heal_defer——迭代轮下游零成本（承接路由服务旧内容+单边界硬切），治愈压制；
    # 锁版轮（表清/定格/初稿）不盖章 → 治愈恢复，承接+治愈一轮收敛全片无缝。
    # 注意：承接路由与本开关解耦（见主循环锚代次承接块）——defer 轮路由照常
    # 服务旧内容（零成本），只是不桥接音频、台账不记账（破缝如实告警）。
    heal_defer = bool(plan.get("heal_defer"))
    if heal_defer and audio_seam_heal:
        audio_seam_heal = False
        logging.warning(
            "[LKH3] reroll round: audio healing deferred (heal_defer) — downstream carries a zero-cost hard-cut seam this round; "
            "after locking, clear the reroll list or switch to Freeze and run one round to converge the whole film seamlessly",
        )
    # 上一镜输出的末窗 latent（锐度锚参考的【来源】）。2026-11-21 命中提速：
    # 像素解码从「每镜结束就地解码」改为「懒解码」——只在下一镜真正构建条件化
    # 时解码并搭该次构建的 VAE 装载便车。全命中链路（未触发音频治愈时）零 VAE
    # 装载（旧实现每镜白付 1-2 次 4965MB 的 VAE 动态装载，28 镜 ≈ 数百 GB 的
    # PCIe 流量）；治愈触发时解码是主动修复的应付出，非浪费。
    # 缓存命中的存储窗口与整片跑的输出逐位相同 → 解码时机不影响参考图数值。
    _anchor_tail_latent = None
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
    # 本轮实际动过内容的镜（重采样∪治愈）——审片章第二优先级（空重跑表陷阱，
    # 2026-11-24）：用户清空重跑表 + range 单镜重跑是日常动作，空章会让审片
    # 被静默绕过回落全片重解码。
    sampled_shots = []
    # 本轮治愈镜集合（2026-11-28 R1-A P2）：治愈不推进锚世代——pending
    # 写入排除治愈镜，否则治愈输出经轮末提交覆写锚文件、且成为下一镜
    # 判定凭证 → 锚基准在主循环退化为 chain（链不截断，实锤 R1-A）。
    _healed_shots = set()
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
        logging.info("[LKH3] sharpness anchor is on: switching back to per-shot lazy conditioning (pre-build is incompatible with the anchor)")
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
        _steps_src = "external schedule" if external_sigmas is not None else "widgets"
        logging.info(
            "[LKH3] first-pass segmented start: shots %d-%d steps=%d(%s) release_clip=%s carry re-noise=%.2f prebuild=%s sharpness_anchor=%s",
            start + 1, end + 1, eff_steps, _steps_src, bool(release_clip),
            float(context_noise), prebuild, sharpness_anchor,
        )
    # （run-start 不再无条件降级——R1 深审 P2：首调即置位+重写标记，把
    # 「升级自动重试编译 / 删标记手动重置」两条自愈路全部堵死，干净环境
    # 首跑也会在零失败下写降级标记。降级只属于瞬时失败路径（重试点）；
    # run-start 的「沿用上次降级」由函数头 _restore_aimdo_degradation 独担。）

    # 分段缓存（项目束，Composer 填了「项目目录」才启用）：键 = 本镜规格
    # hash + 上一镜输出 hash 的递归链，规格或上游任一变化即 miss。
    bundle_dir = plan.get("bundle_dir")
    cache_on = bool(plan.get("cache_enabled")) and bool(bundle_dir)
    if cache_on:
        # 束路径每轮必打：手动路径与自动子束（output/LK_H3_projects/<film_key>）
        # 是两套物理缓存，project_dir 摇摆 = 静默换账本—— miss 谜团的最大来源。
        logging.info("[LKH3] project bundle: %s", bundle_dir)
    cache_manifest = None
    first_entries = {}
    if cache_on:
        cache_manifest = bundle_mod.load_manifest(bundle_dir) or {}
        first_entries = cache_manifest.get(bundle_mod.PASS_FIRST) or {}
        # （「台账种子快照→锚点重定基判据」是未完成的半成品，已删——R1 深审：
        # 快照无任何消费者，注释声称的种子换代判据从未实现，留着误导读者。
        # 现行语义：种子变化经 spec_hash 自然换代，无需专门判据。）
    # 单镜抽卡：模式码 → 本轮生效 take（幂等；一跑解析后二跑沿用）。
    _resolve_rehash_takes(plan, first_entries)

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
                # 声音锚同理（附加参考音频改变条件化）。出口音频治愈只重采
                # 音频、不改配方语义，不进键（切开关不换代）。
                # 非零进载荷（R1 深审 P1，与 rehash 同法）：False 缺席=与旧版
                # 载荷逐字节同构——恒存 bool 键会让 9ef1c04 时代存量束升级后
                # 首轮全镜 spec 失配、整片白白重采一代（违背升级零失效承诺）。
                **({"voice_anchor": True} if voice_anchor else {}),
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
                "[LKH3] cache: shot %d start-carry upstream ledger spec does not match current (edited without rerun) - "
                "truth-chain backtracks automatically: this run starts from shot %d, resampling shots %d-%d first, then carries into this shot "
                "(the backtracked shots resample in the final film anyway, so the total is unchanged; quick-preview escape hatch: "
                "LK_CARRY_GENERATION=loose)",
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
                "[LKH3] cache: shot %d has no previous-shot cache - this shot cold-starts "
                "(normal for shot 1; otherwise check whether the bundle directory was swept - the project-bundle log line shows the path)", start
            )
        else:
            # 上游 spec 走查（纯台账比对，零 IO）：只为告警定量——哪些镜在
            # 当前规格下需要重跑。不再据此拒绝续接（见上方块注释）。
            stale_upstream = []
            for back in range(start - 1, -1, -1):
                back_entry = first_entries.get(str(back))
                if back_entry is None:
                    continue  # 从未跑过 ≠ 变更，无法证伪
                # 种子口径（M2，与 _carry_backtrack_start 同式）：台账 spec 的
                # seed 含重掷偏移——裸基种子会让 take>0 的上游镜恒误报过期。
                _bbase = int(seed) if seed_policy == "fixed" else int(seed) + back
                back_seed = _bbase + int(back_entry.get("rehash") or 0) * REHASH_SEED_STRIDE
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
                    "[LKH3] cache: shot %d's previous-shot tail shape does not match the current canvas (stale cache); "
                    "dropping the carry, this shot cold-starts", start
                )
            else:
                previous_samples = comfy.nested_tensor.NestedTensor((pv, pa))
                if stale_upstream:
                    logging.warning(
                        "[LKH3] cache: shot %d keeps its start carry, but upstream shot %s's ledger spec differs from current "
                        "(condition toggles flipped or params changed without rerun) - this shot carries from the previous shot's currently stored "
                        "content (seam matches the delivered film); once those upstream shots rerun, the carry hash chain "
                        "makes downstream resample automatically.", start, stale_upstream
                    )
                else:
                    logging.info(
                        "[LKH3] cache: loaded shot %d's tail as the start carry (seam matches the whole-film run)", start
                    )
                if sharpness_anchor:
                    # 子集起跑的锐度锚来源：整片跑里它来自上一镜【本次输出】的
                    # 末帧尾窗；起跑时上一镜不在本次运行，保留其存储窗口尾窗。命中
                    # 镜的存储窗口与整片跑的输出逐位相同 → 参考图逐位一致 →
                    # 「子集采的镜 = 整片在该位置会采的镜」（键与内容双重等价）。
                    # 尾帧像素不就地解码（懒解码——2026-11-21 命中提速）：延迟到
                    # 本镜条件化构建时随 VAE 装载一并完成。
                    _anchor_tail_latent = _tail_latent_of(pv)
                    logging.info(
                        "[LKH3] cache: shot %d start carry - the previous shot's stored tail window is kept as the sharpness-anchor "
                        "source (same source and value as the whole-film run; lazy decode)", start
                    )

    # 进度条在回溯定起点之后建：回溯会扩大本轮区间，总步数按实际范围计。
    progress = None
    if getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True):
        progress = comfy.utils.ProgressBar(max(1, int(steps)) * max(1, end - start + 1))
    ledger = VramLedger("first pass")
    # 出口锚点缓冲（锚点滞后一轮语义的写侧）：运行内的查询一律用本轮起始的
    # 锚点快照（缓冲不写盘）——本轮重采的镜不立即推进锚点代次，下游在本轮
    # 按旧上文命中（批准窗口）；跑完成功后统一提交，下一轮下游按新锚点代次
    # 重采承接（剪辑点自愈，全片一轮收敛到最新编辑）。运行中断 = 缓冲丢失 =
    # 本轮收敛顺延（重跑一次被编辑镜即可恢复提交）。
    pending_anchors = {}
    for index in range(start, end + 1):
        segment = plan["segments"][index]
        # Absolute per-shot offset (seed + global shot index): a subset run of
        # shot N reproduces the full-film run's seed for that shot.  Full-film
        # runs (start == 0) are bit-identical to the old range-relative form.
        _rehash_take = int((plan.get("rehash_map") or {}).get(str(index + 1), 0))
        seg_seed_base, seg_seed = _seg_seed_for(seed, index, seed_policy, _rehash_take)
        # 计划侧内容身份（匹配机制，2026-11-26）：写台账 + 装配盖章，供接力/
        # 精修逐镜校验「内容代次 vs 当前计划」。必须在 seg_seed_base 解绑【之后】
        # （插入顺序事故 P0：曾插在解绑前 → UnboundLocalError 一跑即崩）。
        _plan_hash = bundle_mod.plan_content_hash(plan, index, seg_seed_base, _rehash_take)
        if logging.getLogger().isEnabledFor(logging.INFO):
            logging.info(
                "[LKH3] shot %d seed=%d policy=%s take=%d", index + 1, seg_seed, seed_policy,
                _rehash_take,
            )

        # 出口锚点模式（续接来源=anchor）：续接源按【编辑区间】选择——
        #   本镜规格与台账一致（未编辑）→ carry = 锚点库原始尾部 → 键与首采一致
        #     → 缓存命中，编辑区间就此截断（区间外的镜零重采）；
        #   本镜规格已变（编辑区间内）→ carry = 上一镜【本次】输出尾部
        #     → 区间内部链式流动（被编辑的相邻几镜作为一段连贯新序列）。
        # 锚点是真实采样 latent 的尾窗（carry_tail 唯一定义，与缓存键 carry 哈希
        # 同口径），采样过程与 chained 逐位一致；锚点【最新写入获胜】（2026-11-22
        # 语义变更，原为写一次即不可变）——本轮下游按旧代次命中（批准窗口），
        # 次轮按新代次链式重采承接（完整语义见 save_anchor_tail docstring）。
        # 起跑镜（index == start）同样参与锚定：子集起跑时上一
        # 镜不在本次运行，锚点库是其「未编辑上游」的唯一见证——起跑镜未编辑而
        # 上游世代陈旧时，锚定让它命中原键而非被当前存储内容打成重采
        # （2026-11-21 补齐：此前 index > start 把起跑镜排除在区间截断之外）。
        carry_samples = previous_samples
        hit = False
        _routed = False  # 承接路由服务（非正常命中）——收敛采纳块据此识别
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
                    and index >= start and _spec_stable and previous_samples is not None):
                anchor_tail = bundle_mod.load_anchor_tail(bundle_dir, index - 1, film_key=_film_key)
                if anchor_tail is not None:
                    # 形状守卫（R1-B 发现2：锚点无身份键时代/外来目录的陈旧锚点）。
                    # 期望画布从 plan 推（与起跑续接守卫同口径）——此处不能引用
                    # `video`（run_long_video 无此变量，2026-11-20 用户实测 NameError）。
                    _exp_h = int(plan.get("height") or 0) // 16
                    _exp_w = int(plan.get("width") or 0) // 16
                    if (int(anchor_tail[0].shape[3]), int(anchor_tail[0].shape[4])) != (_exp_h, _exp_w):
                        logging.warning(
                            "[LKH3] shot %d anchor canvas %dx%d does not match current %dx%d - treated as missing",
                            index + 1, anchor_tail[0].shape[4], anchor_tail[0].shape[3],
                            _exp_w, _exp_h,
                        )
                        # 陈旧画布锚点永远过不了守卫，而损坏/画布不符文件已被
                        # load_anchor_tail 自愈删除——删除自愈（同损坏自愈语义）。
                        # 时序：index>start 时被删的
                        # anchor[index-1] 是本轮刚写的（必过守卫，走不到这里），
                        # 故删除只发生在起跑镜（index==start，上一镜不在本轮）——
                        # 本轮不会重建，本镜退回链式 carry（至多多采一次），下一轮
                        # 上一镜落盘时按新口径重建。exp 为 0（plan 尺寸异常）时只
                        # 告警不删，防误伤。
                        if _exp_h > 0 and _exp_w > 0:
                            try:
                                _rm_dir = bundle_mod.guarded_bundle_dir(bundle_dir)
                                if _rm_dir:
                                    os.remove(bundle_mod.anchor_path(
                                        _rm_dir, index - 1, film_key=_film_key))
                            except OSError:
                                pass
                    # ledger 规则（R1-B 发现3：键在锚点尾哈希与链式整窗哈希间摆动
                    # → 编辑区间第二轮全 miss 且草稿被改写）：只在本镜台账记录的
                    # carry 就是该锚点（= 草稿时代以锚点续接生成）时才锚定——
                    # 编辑区间内的镜（台账=链式哈希）保持链式命中，区间语义跨轮稳定。
                    elif bundle_mod.pair_hash(*anchor_tail) == _entry.get("carry_hash"):
                        carry_samples = comfy.nested_tensor.NestedTensor(anchor_tail)
                        if logging.getLogger().isEnabledFor(logging.INFO):
                            logging.info("[LKH3] shot %d continuation = anchor-store pinned context (unedited: range truncation)", index + 1)
            if carry_samples is not None:
                pv, pa = carry_samples.unbind()
                # carry 哈希只盖【尾窗】（_carry_latent 实际消费的内容），与锚点
                # 落盘同口径（carry_tail 唯一定义）。2026-11-21 根治：旧实现按
                # 整窗哈希，锚点只能提供尾窗哈希 → ledger 规则永假 → 锚点分支
                # 死锁，编辑任意分镜级联重采下游全部镜头。
                cache_carry = bundle_mod.pair_hash(*bundle_mod.carry_tail(pv, pa))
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
                    # 内容身份回填（R1-A P2-3 2026-11-27）：spec 命中 ⟹ 当前计划
                    # 的全部内容维度与采样时逐字节同源（外壳在计划构建期已嵌入
                    # 逐镜 prompt，spec 载荷覆盖 plan 身份的全部内容字段）——
                    # 此刻补记 plan_hash 是【有凭证的确权】而非撒谎；闸门处的
                    # legacy 拒绝针对的是无凭证场景。不回填则存量条目永远
                    # legacy，精修闸门「重跑草稿臂」的补救在纯命中路径上死循环。
                    # 写失败不掀翻 run（下轮重补）。
                    if entry.get("plan_hash") != _plan_hash:
                        entry["plan_hash"] = _plan_hash
                        try:
                            bundle_mod.save_manifest(bundle_dir, cache_manifest)
                        except Exception as _exc:
                            logging.warning("[LKH3] shot %d plan identity backfill failed (re-filled next run): %s",
                                            index + 1, _exc)
                    if logging.getLogger().isEnabledFor(logging.INFO):
                        logging.info("[LKH3] cache hit: shot %d (key %s...)", index + 1, cache_key[:8])
            elif logging.getLogger().isEnabledFor(logging.INFO):
                # miss 日志必须打（2026-11-28 定案：旧 elif 挂在 if cache_on 上，
                # cache_on=True 且键失配时整行静默——用户「全片为何重采」零线索，
                # 22 镜导入换代事故的取证盲区）。归因文案走 miss_reason。
                logging.info(
                    "[LKH3] cache miss: shot %d (%s)", index + 1,
                    bundle_mod.miss_reason(
                        cache_manifest, bundle_mod.PASS_FIRST, index,
                        cache_key, cache_spec, cache_carry,
                    ),
                )
        # 锚代次推进承接（2026-11-23 用户拍板 A）：键失配但规格未变 = 上游锚点
        # 最新写入获胜推进的必然结果——整镜重采会连视频一起换掉（用户未批准的
        # 内容变更），降级为音频治愈承接：按台账旧键读内容、视频钉死，触发点1
        # 的治愈路径接管（音频头窗桥接当前上游，落盘写本轮计算键）。下轮键
        # 接合直接命中——收敛一轮完成，视频内容零损伤。
        # 抽卡顺延（2026-11-23 候选1）：本路由与治愈开关【解耦】——defer 轮
        # 治愈被压制，但承接照常（服务旧内容零成本，不桥接音频、台账不记账=
        # 不撒谎，破缝每轮如实告警）；锁版轮治愈恢复，承接+治愈一轮收敛。
        # 承接服务=旧内容原样 → 不进审片章（治愈镜除外，见 sampled_shots
        # 追加处）——审「内容变更」不审「已知坏缝」，R2 N8 声明。
        # 子集起跑（previous_samples=None，如 range=[6,6]）时本路由不可达 →
        # 边界镜整镜重采：有意保守（起跑镜 route×治愈×carry_samples 组合未
        # 实测，R1-A/D 2026-11-27 记录；同编辑序列「整片跑保旧视频 vs 子集跑
        # 换视频」的收敛差异属已知取舍）。
        if (cache_on and not hit and latent_continue
                and previous_samples is not None
                and _anchor_advance_route(
                    entry, carry_source=plan.get("carry_source"),
                    spec_stable=_spec_stable)):
            _prev_cached = bundle_mod.load_segment(
                bundle_dir, bundle_mod.PASS_FIRST, index, key=entry.get("key"))
            if _prev_cached is not None:
                samples = bundle_mod.wrap_samples(_prev_cached, entry.get("audio_mode"))
                hit = True
                _routed = True
                # 内容身份回填（R2 N5 2026-11-27）：spec_stable 已证明该镜内容
                # 与当前计划同源（台账旧键只是上游代次差异，plan 身份不含上文）
                # ——与命中回填同凭证逻辑；不回填则路由镜台账恒 legacy，接力
                # 闸门每轮重复计数。写失败不掀翻 run（下轮重补）。
                if entry.get("plan_hash") != _plan_hash:
                    entry["plan_hash"] = _plan_hash
                    try:
                        bundle_mod.save_manifest(bundle_dir, cache_manifest)
                    except Exception as _exc:
                        logging.warning("[LKH3] shot %d plan identity backfill failed (re-filled next run): %s",
                                        index + 1, _exc)
                logging.warning(
                    "[LKH3] cache: shot %d key mismatch but spec unchanged (upstream anchor generation advanced) - carrying %s "
                    "(video pinned, whole-shot resample avoided; the old-key file is kept and can be switched back)",
                    index + 1,
                    "heal" if audio_seam_heal else "stale content (reroll round defers healing; hard-cut seam)",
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
                # Sharpening anchor: the previous shot's last frame rides
                # as an EXTRA reference image AFTER the resolved ones (non-
                # destructive channel — never displaces panel/filename refs),
                # so the temporal attention matches sharpness against the real
                # previous-frame statistics instead of drifting soft hop over
                # hop.  The 9-image H3 cap is enforced inside the builder.
                # 参考图在此处【懒解码】（2026-11-21 命中提速）：只有真正构建
                # 条件化的镜才解码上一镜尾窗，搭本次构建的 VAE 装载便车——构建
                # 本就要为参考图编码装载 VAE，解码不引入额外装载；全命中链路
                # 走不到这里，VAE 装载为零。
                ledger.begin(f"条件化(镜头{index + 1})")
                _anchor_img = None
                if sharpness_anchor:
                    _anchor_img = _decode_anchor_image(
                        plan, _anchor_tail_latent, f"镜头{index + 1} 条件化：")
                _va = None
                if (voice_anchor and plan.get("audio_vae") is not None
                        and getattr(previous_samples, "is_nested", False)):
                    _va = voice_anchor_audio(plan["audio_vae"], previous_samples.unbind()[1])
                bundle = build_segment_bundle(
                    plan, index, first_frame_override=None, clip=clip,
                    connected=conn,
                    extra_ref_images=[_anchor_img] if _anchor_img is not None else None,
                    extra_ref_audios=[_va] if _va is not None else None,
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
                        "[LKH3] shot %d hit a transient weight-prefetch failure (%s) - clearing compile state and retrying %d/2",
                        index + 1, str(e)[:100], _attempt + 1,
                    )
                    try:
                        comfy.model_prefetch.cleanup_prefetch_queues()
                    except Exception:
                        pass  # 清理自身失败不掩盖重试机会
                    model_management.soft_empty_cache()
                    gc.collect()
            sampled_shots.append(index + 1)  # 本轮实际重采样——审片章来源之二
            if cache_on:
                sv, sa = samples["samples"].unbind()
                if bundle_mod.save_segment(bundle_dir, bundle_mod.PASS_FIRST, index, sv, sa,
                                        key=cache_key):
                    bundle_mod.note_segment(
                        cache_manifest, bundle_mod.PASS_FIRST, index,
                        key=cache_key, spec_hash=cache_spec, carry_hash=cache_carry,
                        seed=seg_seed_base, rehash=int((plan.get("rehash_map") or {}).get(str(index + 1), 0)),
                        audio_mode=samples.get("gh_h3_audio_mode"),
                        plan_hash=_plan_hash,
                    )
                    bundle_mod.save_manifest(bundle_dir, cache_manifest)
                    first_entries = cache_manifest.get(bundle_mod.PASS_FIRST) or {}
        # 出口音频治愈·触发点1（主循环）：命中镜的不变量检查——上游【当前存储
        # 尾部】是否仍是台账记录的续写上文。上游本轮重采过（编辑区间出口）或
        # 早期轮次重采过而下游未跟上（迟到检测）都在此落网；重采镜走正常续接
        # 链，天然不破。previous_samples 两条命中路径都已在内存，检查零 IO。
        # （无需触发点2 的 startswith("anchor") 门控：纯 chained 历史下键公式
        # 本身=缝不变量，命中⟹不破，本触发点不可达；混合历史（anchor 时代
        # 记下的 heal_carry）切回 chained 后键失配先重采、note_segment 重建
        # 条目清账——自愈，孤儿文件面不存在。）
        if hit and audio_seam_heal and latent_continue and previous_samples is not None:
            # 锚点世代凭证（2026-11-28 锚点基准）：仅锚定模式启用；pending 本轮
            # 缓冲优先（本轮重采镜的新尾——使紧邻镜在锚点轮末提交前即可判定），
            # 锚点文件回退（历史世代——治愈镜不推进锚 → 链截断）。
            # LK_HEAL_BASIS=chain 逃生舱 → 全局旧基准（链传播到静音收敛）。
            _basis_tail = None
            if (str(plan.get("carry_source") or "chained").startswith("anchor")
                    and os.environ.get("LK_HEAL_BASIS", "").strip().lower() != "chain"):
                _basis_tail = _anchor_generation_tail(
                    pending_anchors, index, bundle_dir, plan.get("film_key"))
            if _audio_seam_broken(previous_samples, entry, anchor_tail=_basis_tail):
                # 治愈是可选修复：任何异常只跳过本镜（级联停），绝不掀翻整片
                # run——与本函数其余门禁的「log-and-skip」姿态一致。clip 失败时
                # 已被 _load_clip 停进 plan["clip"]，不泄漏。progress 传入 =
                # 治愈期间保留实时预览；代价是进度条越过 steps×range 的名义
                # 总量（短时 >100%，下一镜回落）——接受的化妆性问题（R3 注记）。
                try:
                    healed, clip = _heal_audio_seam(
                        plan, index, previous_samples, entry, cache_key,
                        load_key=entry.get("key"),
                        model=model, bundle_dir=bundle_dir, seg_seed=seg_seed,
                        steps=steps, shift_video=shift_video, shift_audio=shift_audio,
                        sampler_name=sampler_name, scheduler=scheduler, cfg=cfg,
                        progress=progress, external_noise=external_noise,
                        external_sigmas=external_sigmas, external_sampler=external_sampler,
                        voice_anchor=voice_anchor, clip=clip, release_clip=release_clip,
                        lora_cache=lora_cache, ledger=ledger,
                        anchor_tail_latent=_anchor_tail_latent,
                    )
                except Exception as exc:
                    logging.warning("[LKH3] shot %d audio seam heal error (skipped, cascade stops): %s",
                                    index + 1, exc)
                    healed = None
                    # TE 回收（R1 深审 A9）：heal 内部 _load_clip 载入的 TE 停在
                    # plan["clip"]，异常时元组赋值不执行、caller 的 clip 仍是
                    # None——下一镜再 _load_clip 会双载一个实例（_load_clip 无
                    # 记忆化）。从 plan 收回，下镜复用。
                    if clip is None and plan.get("clip") is not None:
                        clip = plan["clip"]
                if healed is not None:
                    samples = healed
                    sampled_shots.append(index + 1)  # 治愈=本轮动过内容（音频），审片应覆盖
                    _healed_shots.add(index)
                    sv, sa = samples["samples"].unbind()
                    # 落盘门（R1 审查发现）：治愈写失败时不记账——台账若先记
                    # audio_heal_carry，下轮不变量即「持」，坏缝被永久锁死。
                    # 本轮内存中的成片仍取治愈内容（自洽），下轮重治愈收敛。
                    if bundle_mod.save_segment(bundle_dir, bundle_mod.PASS_FIRST, index,
                                               sv, sa, key=cache_key):
                        # 实际消费的上游尾哈希记入台账 audio_heal_carry：级联跨轮幂
                        # 等收敛的依据（上游存储尾不变 → 下轮检查即持，不重复付费）。
                        # 键/spec/carry_hash 原样保留（治愈不换代），锚点库规则不受
                        # 影响。同键覆写是 segment_path「最后写入者获胜」哲学的
                        # 显式延伸：键寻址的是【规格+续接上文】，文件是最新演绎。
                        # 台账写失败同样不掀翻 run（R2 审查）：entry 内存态已记账
                        # （本轮自洽），盘面缺账 → 下轮不变量重破 → 重治愈收敛。
                        _pv, _pa = previous_samples.unbind()
                        entry["audio_heal_carry"] = bundle_mod.pair_hash(
                            *bundle_mod.carry_tail(_pv, _pa))
                        # 锚代次承接（2026-11-23）：治愈消费的上游尾即本轮计算键
                        # 的 carry——键字段推进到本轮计算键，下轮键接合直接命中
                        # （收敛一轮完成）。旧键文件保留在盘（版本档案语义，
                        # content-addressed 永不覆盖，可随时按旧代次切回）。
                        if entry.get("key") != cache_key:
                            entry["key"] = cache_key
                            entry["carry_hash"] = cache_carry
                        try:
                            bundle_mod.save_manifest(bundle_dir, cache_manifest)
                        except Exception as _exc:
                            logging.warning("[LKH3] shot %d heal ledger write failed (re-healed next run): %s",
                                            index + 1, _exc)
                    else:
                        logging.warning(
                            "[LKH3] shot %d heal persist failed - ledger not updated; re-heal next round", index + 1,
                        )
        # 路由收敛采纳（R1-承接降级 F3，2026-11-24）：承接服务的旧内容若头窗
        # 早已桥接当前上游（audio_heal_carry 与本轮 carry 一致——典型来自更早
        # 「键匹配命中上的同键治愈」轮），台账 key 却仍停旧键——把服务内容按
        # 本轮键重落盘 + 推进键/carry：字节与键语义从此对齐，下轮正常命中，
        # 「键失配+承接」告警每轮重演的死循环就此收敛。defer 轮（未桥接）不变
        # 量破 → 本块自然跳过，不撒谎；治愈已推进的（heal 分支内同款键推进）
        # key 相等，本块不再触发。
        if (hit and _routed and cache_on and latent_continue
                and previous_samples is not None
                and entry.get("key") != cache_key
                # 收敛采纳刻意用 chain 基准（不传 anchor_tail）：它要证明的是
                # 「服务内容的头窗已对齐本轮 carry（=prev 尾）」——prev 对齐语义
                # 本身，与接缝治愈的世代判定是两个问题（2026-11-28 锚点基准分派）。
                and not _audio_seam_broken(previous_samples, entry)):
            _rv, _ra = samples["samples"].unbind()
            if bundle_mod.save_segment(bundle_dir, bundle_mod.PASS_FIRST, index, _rv, _ra,
                                       key=cache_key):
                entry["key"] = cache_key
                entry["carry_hash"] = cache_carry
                try:
                    bundle_mod.save_manifest(bundle_dir, cache_manifest)
                    logging.info(
                        "[LKH3] cache: shot %d carry converged - key advanced to %s... (content aligned to this run's context; direct hit next round)",
                        index + 1, str(cache_key)[:8],
                    )
                except Exception as _exc:
                    logging.warning("[LKH3] shot %d carry-convergence ledger write failed (re-converged next run): %s",
                                    index + 1, _exc)
            else:
                logging.warning("[LKH3] shot %d carry-convergence persist failed — retried next run", index + 1)
        if latent_continue:
            # 出口锚点落盘（缓冲进 pending_anchors，跑完成功后统一提交）：
            # 本镜输出的末 7 token/36 音频步 = 下一镜续接的固定上文。
            # 切片必须走 carry_tail：视频 latent 时间维是 dim2（[..., -7:] 会切
            # 到宽度维——2026-11-21 实锤的死锁根源），且与缓存键的 carry 哈希
            # 同口径（锚点哈希 = 键的 carry 分量，ledger 规则靠它成立）。
            if (cache_on and index not in _healed_shots
                    and str(plan.get("carry_source") or "chained").startswith("anchor")):
                # 治愈镜排除（R1-A P2）：治愈是修缝不是新内容——其输出若进
                # pending 会 ①轮末覆写锚文件（锚世代被治愈推进）②成为下一镜
                # 判定凭证（锚基准退化为 chain，链不截断）。治愈镜的锚世代
                # 保持编辑链语义（文件不动）。
                _av, _aa = samples["samples"].unbind()
                _tv, _ta = bundle_mod.carry_tail(_av, _aa)
                pending_anchors[str(index)] = (_tv, _ta)
            # ``samples`` is the segment's output dict; carry its nested latent
            # tensor into the next segment.
            previous_samples = samples["samples"]
        if sharpness_anchor:
            # Keep this shot's LAST latent window (2 tokens) for the next
            # shot's sharpening anchor.  The pixel decode is LAZY
            # (2026-11-21 命中提速——全命中链路零 VAE 装载)：只在下一镜真正构建
            # 条件化时解码并搭该次构建的 VAE 装载便车；缓存命中的存储窗口与整片
            # 跑的输出逐位相同，解码时机不影响参考图数值。
            # 不设 index < end 门（2026-11-21 残余#3）：出口治愈的越界级联会为
            # 镜 end+1 重建条件化，其锚参考 = 镜 end 的尾窗——末镜也必须暂存。
            _anchor_tail_latent = _tail_latent_of(samples["samples"].unbind()[0])
            logging.info("[LKH3] shot %d tail window staged as the next-shot sharpness-anchor source (lazy decode)", index + 1)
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
                    "[LKH3] shot %d audio energy (head/mid/tail)=%.3f/%.3f/%.3f peak=%.3f",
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
            "plan_hash": _plan_hash,
            # 逐镜帧缓存章（2026-11-27）：本窗内容键随行——AV 解码按
            # (own|prev|next|画布|head_trim) 键命中帧缓存跳过 VAE 解码
            # （tools/exp_slice_decode_equiv.py v4/v5 逐位认证的协议）。
            # 缓存关闭（cache_key=None）时不盖章 → 下游帧缓存臂自然停用。
            **({"key": cache_key} if cache_key else {}),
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

    # 出口音频治愈·触发点2（越界级联）：单镜重跑（range 收在编辑镜）时编辑区
    # 间的出口镜不在本轮——沿台账向片尾走，凡「下游身体 ≠ 上游当前存储尾部」
    # 的命中镜就地音频治愈（视频钉死，音频-only）。落盘不改键字段，
    # audio_heal_carry 记录实际消费的上游尾 → 级联跨轮幂等收敛；遇不破的镜/
    # 台账缺条目/门禁跳过即停。越界镜不在本轮输出里，成片由接力/整片跑取用。
    # 仅锚点模式行走：chained 模式下出口镜的键天然失配、下轮整片跑自会链式
    # 重采——治愈它只会产出被下一轮覆盖的孤儿文件。
    if (cache_on and audio_seam_heal and latent_continue and previous_samples is not None
            and str(plan.get("carry_source") or "chained").startswith("anchor")):
        _walk = end + 1
        # 级联锚链：镜 _walk 的锚参考 = 镜 _walk-1 的尾窗。初值 = 主循环末镜
        # 尾窗（末镜暂存门已去掉）；治愈后更新为治愈输出的尾窗（治愈视频钉死
        # 并回写源字节 = 缓存视频逐位一致，两个来源等价）。
        _walk_anchor_latent = _anchor_tail_latent
        # 锚点世代基准（2026-11-28）：与触发点1 同分派——锚定模式默认启用，
        # chain 逃生舱回落。截断点取决于锚文件世代：walk=end+1 用 pending
        # （≡chain），walk≥end+2 用锚文件——end+1 治愈未钉尾时 end+1/end+2
        # 的缝按剪辑点语义截断到下次整片跑收敛（R1-A #4 如实记录）。
        _walk_basis_on = (os.environ.get("LK_HEAL_BASIS", "").strip().lower() != "chain")
        while _walk < len(plan["segments"]):
            _entry_j = first_entries.get(str(_walk))
            if _entry_j is None:
                break  # 从未跑过：无凭证，级联到此为止
            _walk_tail = None
            if _walk_basis_on:
                _walk_tail = _anchor_generation_tail(
                    pending_anchors, _walk, bundle_dir, plan.get("film_key"))
            if not _audio_seam_broken(previous_samples, _entry_j, anchor_tail=_walk_tail):
                break  # 含 carry_hash none（冷启动存量，_audio_seam_broken 视为不破）
            if _entry_j.get("rehash") is None and _entry_j.get("carry_hash") not in (None, "none")                     and _entry_j.get("carry_hash") == bundle_mod.pair_hash(*previous_samples.unbind()):
                # 旧码未迁移条目甄别（R1 深审 A4）：rehash 字段是本次新增
                # （note_segment 恒写），carry_hash == 上游【整窗】哈希 = 旧口径
                # 未迁移条目——_audio_seam_broken 对它恒判破（尾窗≠整窗），
                # 治愈纯浪费（产物下轮整片跑仍整镜重采）。已迁移条目的 carry
                # 是尾窗哈希≠整窗哈希，不受此门影响，照常走治愈门。
                logging.info(
                    "[LKH3] shot %d is a legacy-ledger entry (whole-window carry) - audio heal cascade skipped "
                    "(converges after one whole-film fresh-code resample, or run tools/migrate_carry_tail_hash.py)",
                    _walk + 1)
                break
            # 规格新鲜度门（R1 审查发现）：规格过期（改过未重跑）的镜下轮 miss
            # 自会整镜重采——治愈它要么纯浪费、要么产出「旧视频身体 × 新 prompt
            # 音频」的混世代文件，且编辑回退后会经锚定命中被永久锁死。spec 纯
            # 哈希比对，零 IO。种子用【当前 run】的逐镜种子（R2 自审）：seed 进
            # spec——基础种子变过时按台账种子算 spec 恒匹配台账、门恒放行，治愈
            # 会被下轮换种子重采整个覆盖掉；门通过后当前种子必然与台账种子一致
            # （seed 在 spec 内，新鲜 spec 蕴含两者相等），治愈确定性不受影响。
            # 重掷偏移必须进规格门的种子（2026-11-21 R2 审计）：被抽卡镜的台账
            # spec 含 take 偏移——越界治愈的规格比对若用裸基种子会恒失配，
            # 级联在重跑镜处提前停。
            _wtake = int((plan.get("rehash_map") or {}).get(str(_walk + 1), 0))
            # 与主循环同一推导点（R1 深审：内联复刻公式=双式漂移风险，M2 类
            # 口径错误的历史教训正是双式各写一份）。
            _wseed = _seg_seed_for(seed, _walk, seed_policy, _wtake)[1]
            _wspec = bundle_mod.spec_hash(plan, _walk, _wseed, _sampling_key_payload(),
                                          bundle_mod.PASS_FIRST)
            if _entry_j.get("spec_hash") != _wspec:
                break
            _hkey = _entry_j.get("key")
            # 本轮计算键（2026-11-28 R1-B P2 修复，与主循环锚代次承接同构）：
            # 治愈桥接的上游尾=previous_samples 尾 → 治愈内容的正确键=spec+该
            # 尾哈希。落盘写新键（旧键文件保留=版本档案可切回——旧行为写 _hkey
            # 会覆写旧键文件，破坏「每个 take 一个内容寻址文件永不覆盖」语义），
            # 台账键字段推进 → 下轮键接合直接命中（少一轮承接/采纳路径）。
            _pwk, _pak = previous_samples.unbind()
            _wcarry = bundle_mod.pair_hash(*bundle_mod.carry_tail(_pwk, _pak))
            _wkey = bundle_mod.key_of(_wspec, _wcarry)
            # 治愈是可选修复：异常只停级联不掀翻 run（与触发点1同一姿态）。
            try:
                healed, clip = _heal_audio_seam(
                    plan, _walk, previous_samples, _entry_j, _wkey,
                    load_key=_hkey,
                    model=model, bundle_dir=bundle_dir, seg_seed=_wseed,
                    steps=steps, shift_video=shift_video, shift_audio=shift_audio,
                    sampler_name=sampler_name, scheduler=scheduler, cfg=cfg,
                    progress=None, external_noise=external_noise,
                    external_sigmas=external_sigmas, external_sampler=external_sampler,
                    voice_anchor=voice_anchor, clip=clip, release_clip=release_clip,
                    lora_cache=lora_cache, ledger=ledger,
                    anchor_tail_latent=_walk_anchor_latent,
                )
            except Exception as exc:
                logging.warning("[LKH3] out-of-range cascade: shot %d heal error (cascade stops): %s",
                                _walk + 1, exc)
                break
            if healed is None:
                break
            _hv, _ha = healed["samples"].unbind()
            # 落盘门（R1 审查发现）：写失败不记账、且【停止级联】——级联继续
            # 会基于未落盘的内存内容推进，内存/盘面分叉。
            if not bundle_mod.save_segment(bundle_dir, bundle_mod.PASS_FIRST, _walk,
                                           _hv, _ha, key=_wkey):
                logging.warning("[LKH3] shot %d heal persist failed — cascade stops, re-healed next run",
                                _walk + 1)
                break
            _entry_j["audio_heal_carry"] = _wcarry
            if _entry_j.get("key") != _wkey:
                _entry_j["key"] = _wkey
                _entry_j["carry_hash"] = _wcarry
            # 台账写失败不掀翻 run（R2 审查，与触发点1同款）：缺账 → 下轮不变量
            # 重破 → 重治愈收敛；级联的内存链已自洽，继续走。
            try:
                bundle_mod.save_manifest(bundle_dir, cache_manifest)
            except Exception as _exc:
                logging.warning("[LKH3] shot %d heal ledger write failed (re-healed next run): %s",
                                _walk + 1, _exc)
            logging.info("[LKH3] out-of-range cascade: shot %d audio healed (key %s... advanced)",
                         _walk + 1, str(_wkey)[:8])
            previous_samples = healed["samples"]
            _walk_anchor_latent = _tail_latent_of(healed["samples"].unbind()[0])
            _walk += 1

    if not collected:
        raise RuntimeError("Long video sampler produced no segments.")
    ledger.end()  # 收尾未成对的尾段（如采样后的收尾路径）
    ledger.log_summary()
    # 锚点提交（本轮缓冲统一落盘——锚点滞后一轮语义的写侧）：运行中断 =
    # 缓冲丢失 = 本轮收敛顺延（重跑一次被编辑镜即可恢复提交）。
    for _pa_idx, (_pa_tv, _pa_ta) in pending_anchors.items():
        bundle_mod.save_anchor_tail(
            bundle_dir, int(_pa_idx), _pa_tv, _pa_ta,
            film_key=plan.get("film_key"),
        )
    if pending_anchors:
        logging.info("[LKH3] anchor commit: %d shot tail windows persisted (downstream picks them up via the new anchor generation next run)",
                     len(pending_anchors))
    av_latent_out = _assemble_whole_av_latent(collected, audio_mode, latent_continue, start, end, plan=plan,
                                              sampled=sampled_shots)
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
                 model_tag="", runtime=None):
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
        # 解码设置 dict（guider↔AV解码 的共享引用通道）：真实装配 layout 经它
        # 随行到出片节点——见 sample() 内注释。
        self._runtime = runtime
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
        # 真实装配 layout 回填（2026-12-03 T8 契约补章）：本方法只能交出裸张量
        # ——SamplerCustomAdvanced 的输出 dict = 输入【空白模板】copy + 换
        # samples（nodes_custom_sampler.py latent.copy()），真实章（逐镜键/束
        # 目录/重跑章/裁头跨度）到不了出片节点；模板章（无键、未裁 carry 的
        # 满跨度）会让 AV 解码的帧缓存臂按「缺键」拒绝（恒整片解码 ~8 分钟）、
        # 审片章恒空（审片解码静默回落全片）。runtime dict 本就是 guider↔解码
        # 的共享引用通道，章随对象直达；SCA 每队列必重跑（guider
        # NOT_IDEMPOTENT），章与张量恒同代次。
        if isinstance(self._runtime, dict) and isinstance(av_latent.get("lk_layout"), dict):
            self._runtime["lk_layout"] = av_latent["lk_layout"]
            self._runtime["gh_h3_audio_mode"] = av_latent.get("gh_h3_audio_mode")
        return av_latent["samples"]


class MiniMaxH3SegmentGuiderGH(io.ComfyNode):
    # Never serve this node from the output cache: its cached payload embeds
    # the prebuilt shot-1 conditioning bundle (and the loaded clip object),
    # and reusing those across queues is the pipeline's cross-run state
    # channel.  Conditioning must rebuild on every queue; NOT_IDEMPOTENT
    # keeps that fresh-per-queue guarantee.
    NOT_IDEMPOTENT = True

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3SegmentGuider",
            display_name="MiniMax-H3 Segment Guider (LK)",
            category="LK/MiniMax H3 Integration",
            description=(
                "T8-style GUIDER for the first pass: owns the segmented loop "
                "(per-shot conditioning + LoRA, latent continuation) and emits its own "
                "SAMPLER / SIGMAS contract from the same steps/shifts recipe — one "
                "source of truth for the first-pass sampling.  Wire its three outputs "
                "(GUIDER/SAMPLER/SIGMAS) into SamplerCustomAdvanced, plus noise from "
                "any NOISE primitive and latent_image from the Blank AV Template."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Custom(SEGMENT_TYPE).Input("segments", display_name="Segment Plan"),
                io.Int.Input("steps", default=4, min=1, max=1000,
                             tooltip="First-pass sampling steps. The official pika recipe = 6 steps (with the pika LoRA, measured reference similarity ~90%); the 4-step truncated schedule (last step σ0.8→0) lacks trajectory resolution, so facial details fail to resolve and it looks like the reference is not being followed — confirm steps>=6 and release_clip=false first, then debug other causes. Step-distilled LoRAs only obey conditioning within their own training window; beyond the distilled step count the LoRA prior gradually overwhelms the conditioning."),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01),
                io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, step=0.01),
                io.Combo.Input("sampler_name", options=SAMPLER_OPTIONS, default=DEFAULT_SAMPLER_NAME,
                               tooltip="dual_clock_euler = built-in dual-clock Euler; picking a standard sampler name (e.g. lcm) switches to comfy's native FLOW_AV sampling. For vendor accelerated LoRAs, just pick the standard name of their official sampler (e.g. Pika Flex's lcm)."),
                io.Combo.Input(
                    "scheduler", options=SCHEDULER_OPTIONS, default=DEFAULT_SCHEDULER_NAME,
                    tooltip="Schedule preset; only takes effect when the sigmas input below is not wired. Do not rely on presets for vendor-specific schedules (e.g. Pika Flex's dedicated Sigma) — put its Sigma values into a node like ManualSigmas and wire it to SamplerCustomAdvanced's sigmas input; this package uses them verbatim shot by shot, so swapping LoRAs later only changes the canvas, not the package.",
                ),
                io.Combo.Input("seed_policy", options=["increment", "fixed"], default="fixed",
                               tooltip="increment = seed +1 per shot; fixed = the same seed for all shots. The base seed comes from the noise primitive at SamplerCustomAdvanced (RandomNoise's seed)."),
                io.Float.Input("context_noise", default=0.1, min=0.0, max=1.0, step=0.05,
                               tooltip="Lightly re-noises the continuation context frames at seams (recommended 0.1–0.15): gives the sampler a light re-clean at the seam so long films do not slowly degrade. 0 fully preserves the previous shot's tail frame."),
                io.Boolean.Input(
                    "release_clip", default=False, advanced=True,
                    tooltip="Keep this off (default): after unload the int8-quantized 32B text encoder is reloaded, and the hot-reloaded quantization state differs from the first load, degrading the reference embeddings — the first queued run's references look right, later queued runs lose them. Enabling this only saves VRAM, at the cost of reference stability.",
                ),
                io.Boolean.Input("free_between_segments", default=True, advanced=True),
                io.Custom(RUNTIME_TYPE).Input(
                    "runtime", optional=True, display_name="Decode Settings",
                    tooltip="CLIP + video/audio VAE bundle — just one wire from the Composer's Decode Settings. When not connected, models are loaded by the names in the model settings.",
                ),
            ],
            outputs=[
                io.Guider.Output(
                    display_name="GUIDER",
                    tooltip="The Segment Guider object — connect to SamplerCustomAdvanced's guider.",
                ),
                io.Sampler.Output(
                    "sampler", display_name="sampler",
                    tooltip="The first-pass SAMPLER matched to this node's steps/shifts — connect to SamplerCustomAdvanced's sampler.",
                ),
                io.Sigmas.Output(
                    "sigmas", display_name="sigmas",
                    tooltip="The first-pass schedule matched to this node's steps/shifts/scheduler — connect to SamplerCustomAdvanced's sigmas.",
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
        model = _model_estimate_loading(model, "first-pass guider (DiT)")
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
            runtime=runtime,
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




def _regen_lock_source_window_audio(audio_vae, mux_audio, window_audio, carry_a):
    """lock_source 再生窗的窗音频修正（R1-B P2 修复 2026-11-27）：窗 latent 的
    音频是【旧代次源】——源音频经 composer lock 注入一跑 latent（只在那一轮
    进入），当前源只进条件化；mask 0 直通会把旧人声送进出片（「换源音频触发
    失配」组合下输出 = 新画面 × 旧人声）。

    修复 = 编码当前 mux 音频（build_conditioning output_audio = 源按镜时长
    裁剪版，resample/通道由 encode/fit 对齐）替换窗音频非 carry 区（carry 头
    保留作 A/V 对齐）→ mask 0 直通即输出当前源，音画同源。编码失败返回 None
    （调用方回落 mask-0 旧行为 + 告警）。"""
    try:
        encoded = encode_audio_once(audio_vae, mux_audio)
        encoded = fit_audio_latent(encoded, window_audio)
        steps_total = int(window_audio.shape[-1])
        keep = min(max(0, int(carry_a)), steps_total)
        need = steps_total - keep
        if need <= 0:
            return window_audio.clone()
        body = encoded[..., :need]
        if int(body.shape[-1]) < need:
            body = torch.nn.functional.pad(body, (0, need - int(body.shape[-1])))
        out = window_audio.clone()
        out[..., keep:] = body.to(device=out.device, dtype=out.dtype)[..., :need]
        return out
    except Exception as exc:
        logging.warning("[LKH3] regen-window source audio encode failed (falling back to legacy mask-0 behavior): %s", exc)
        return None


# ── 二跑精修：键口径与回放工具（2026-11-24 时间审查）───────────────────────
# 头号发现：PASS_SECOND 键内嵌整窗 AV 内容哈希，而 keep（默认）下精修输出的
# 音频=一跑音频原样拼回——音频变化既不影响输出又打掉键 → 每次音频治愈/承接
# 降级（audio-only）白付该窗 5 步视频精修。keep 时指纹只取视频半。

def _refine_content_fp(video_slice, audio_slice, audio_locked):
    """精修内容指纹。keep 语义边界（R1 深审勘误后定稿）：H3 联合注意力下锁
    定音频行仍作为条件化参与视频去噪——治愈回放（新音频 × 旧精修视频）是
    本拆分【新开】的耦合通道，不是 keep 既有容差的同类（草稿臂视频对的是
    播放中的同一份音频，自洽）。接受它的依据：治愈保对话逐字、只重排韵律
    且头尾钉扎（R1 定性=受治愈幅度约束的口型微差风险，词边界级、小而真实）；
    不接受者走 LK_REFINE_AUDIO_KEY=strict（回旧整窗口径，代价=音频变化重精
    修）。regenerate 音频参与重绘，指纹取整窗（键不变，升级零失效）。"""
    if audio_locked:
        return bundle_mod.sha256_tensor(video_slice)[:16] + ":keep"
    return bundle_mod.pair_hash(video_slice, audio_slice)


def _refine_content_fp_legacy(video_slice, audio_slice):
    """旧口径（音频参与哈希）——升级迁移通道：存量台账键由此复算命中。"""
    return bundle_mod.pair_hash(video_slice, audio_slice)


def _refine_hit_audio(cached_audio, current_audio, audio_locked):
    """命中回放的音频口径：keep 下输出音频=【当前】一跑音频（与新鲜采样路径
    的回填完全同物）——缓存里的音频只是写入时的快照，治愈后过期；regenerate
    音频属于精修产物本身，回放缓存原样。"""
    return current_audio if audio_locked else cached_audio


def _refine_head_trim_out(layout, start):
    """精修输出布局的 head_trim 透传判据（时间审查 #2，正确性）：一跑把 run
    首段的续接头（22 帧+36 音频步）留在跨度里并用 head_trim 标注「解码后裁
    掉」——放大原样透传、精修此前重建布局时丢失 → 放大→精修→解码臂的成片
    头部多 22 帧 ghost 内容（草稿臂有标记会裁）。透传条件：输入布局带标记且
    本轮从影片首个存储跨度开始精修（start>0 的输出不含影片头，无从裁起）。"""
    if start != 0:
        return None
    ht = (layout or {}).get("head_trim")
    return dict(ht) if isinstance(ht, dict) and ht else None


def _migrate_refine_entry(bundle_dir, manifest, index, cached, *, key, spec_hash,
                          carry_hash, seed, rehash):
    """旧口径命中 → 新口径键落盘+台账推进（零采样迁移）。写失败返回 False：
    命中照用（本轮内存自洽），台账留旧键下轮重迁移——失败方向永远安全。"""
    try:
        if not bundle_mod.save_segment(bundle_dir, bundle_mod.PASS_SECOND, index,
                                       cached["video"], cached["audio"], key=key):
            return False
        bundle_mod.note_segment(
            manifest, bundle_mod.PASS_SECOND, index,
            key=key, spec_hash=spec_hash, carry_hash=carry_hash,
            seed=int(seed), rehash=int(rehash),
        )
        bundle_mod.save_manifest(bundle_dir, manifest)
        return True
    except Exception:
        return False


def run_refine_segments(model, segments, refined_latent, *, base_steps, coarse_steps,
                        shift_video, shift_audio, sampler_name, scheduler, seed,
                        seed_policy, cfg, release_clip, free_between_segments,
                        audio_policy="keep", clip=None, video_vae=None,
                        audio_vae=None, external_sigmas=None, external_noise=None,
                        external_sampler=None, carry_source="anchor",
                        context_noise=0.15, carry_blend=0.5,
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
    _restore_aimdo_degradation()
    plan = segments
    if not isinstance(plan, dict) or not plan.get("segments"):
        raise ValueError("Connect the storyboard node's 'segments' output to the refine node.")
    plan = dict(plan)  # M1b 防御深度：同一跑（缓存对象不得被 runner 改写污染）
    if not getattr(refined_latent.get("samples", None), "is_nested", False):
        raise ValueError("Second-pass refine needs an upscaled nested AV latent (from AV Latent Upscale / Learned Upscaler).")
    # Combo 值守卫：旧画布按位置回填后 combo 槽可能落到别的类型的值。与浮点
    # 输入的 _finite_clamp 同款防御，非法值回退默认并告警。
    if carry_source not in ("anchor", "chained", "hybrid", "none"):
        logging.warning(
            "[LKH3] carry_source got an illegal value %r, falling back to anchor."
            "Re-pick Carry Source on the canvas to pin the widget value.", carry_source)
        carry_source = "anchor"
    if audio_policy not in ("keep", "regenerate"):
        logging.warning(
            "[LKH3] audio_policy got an illegal value %r, falling back to keep."
            "Re-pick Audio Policy on the canvas to pin the widget value.", audio_policy)
        audio_policy = "keep"
    if scheduler not in (DEFAULT_SCHEDULER_NAME, PI_FLOW_SCHEDULER_NAME):
        logging.warning(
            "[LKH3] refine schedule got an illegal value %r, falling back to %s."
            "Re-pick Schedule on the canvas to pin the widget value.",
            scheduler, DEFAULT_SCHEDULER_NAME)
        scheduler = DEFAULT_SCHEDULER_NAME
    if scheduler == PI_FLOW_SCHEDULER_NAME and int(base_steps) not in PI_FLOW_TRAINED_STEPS:
        logging.info(
            "[LKH3] pi_flow refine: base_steps=%s is outside the pi-H3 distillation training steps %s - the schedule runs, "
            "but adapter quality is only guaranteed at the trained step positions.", base_steps, list(PI_FLOW_TRAINED_STEPS))

    # Stale-canvas guard: misaligned widget slots can deliver NaN/garbage into
    # these floats (a NaN context_noise poisons carry masks).  Fall back to
    # defaults instead of propagating.
    context_noise = _finite_clamp(context_noise, 0.15, 0.0, 1.0)
    carry_blend = _finite_clamp(carry_blend, 0.5, 0.0, 1.0)
    carry_desc = (
        f"hybrid(blend={carry_blend:.2f})" if carry_source == "hybrid" else carry_source
    )
    # （run-start 不再无条件降级——理由同 run_long_video 一跑启动行注记；
    # 瞬时失败路径的降级调用在本函数编译失败重试点。）
    # 外接 SIGMAS 时 base/coarse 控件不参与调度（实际步数 = 外接 σ 表长度-1）
    # ——日志写实际生效值防误导（与一跑启动行同款，2026-11-20 用户反馈）。
    if external_sigmas is not None:
        _steps_desc = f"steps={len(external_sigmas) - 1}(external schedule)"
    else:
        _steps_desc = f"base={int(base_steps)} coarse={int(coarse_steps)}"
    logging.info(
        "[LKH3] refine start: shots %d-%d %s carry=%s "
        "release_clip=%s audio=%s | latent shape=%s",
        int(plan["range"]["start"]), int(plan["range"]["end"]),
        _steps_desc, carry_desc,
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
            "av_latent must come from a first-pass output of the same segment plan, upscaled."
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
                "[LKH3] layout spans do not match the actual film (video %d vs %d / audio %d vs %d) - "
                "the layout carries per-shot full-duration spans (missing the first-pass carry trim); real spans re-derived from the trim: %s",
                span_sum, int(video.shape[2]), audio_sum, int(audio.shape[-1]),
                [e["video_tokens"] for e in rebuilt],
            )
            entries = rebuilt

    # 二跑分段缓存（项目束，同一跑 的开关；键额外含一跑本段切片 hash）+ 单镜
    # 抽卡解析——整块置于 identity 捷径【之前】（R3 深审 P2：原在捷径之后，
    # 捷径的审片章走 take>0 回落口径，初稿（mode 0）条目被剔除、与常规路径
    # 分叉。resolve 幂等，此前一跑臂的解析只改一跑副本（M1b），这里对精修
    # 副本重算才是权威态）。take 权威=【一跑台账】——refine 的 latent 派生
    # 自一跑草稿，无论整队列还是 refine-only，一跑台账都是正确权威（二跑台账
    # 的 rehash 自锁恒 0，曾致精修臂音频分叉/审片章恒空）。allow_advance=False：
    # 精修端出已过审 take，不推进（抽卡回一跑臂）。
    bundle_dir = plan.get("bundle_dir")
    cache_on = bool(plan.get("cache_enabled")) and bool(bundle_dir)
    # 条件化落盘缓存总门（2026-12-04）：与采样缓存同域（cache_enabled+束目录），
    # LK_COND_CACHE=0 一键停用读写。
    cond_cache_on = cache_on and bundle_mod.cond_cache_enabled()
    # 精修键音频口径（2026-11-24 时间审查 #1）：keep 语义下输出音频=一跑音频
    # 原样拼回，内容/carry 指纹只取视频半——音频治愈/承接降级不再打掉精修键
    # （该窗视频未变就应当命中）。LK_REFINE_AUDIO_KEY=strict 回退旧整窗口径：
    # anchor 模式（默认）下旧键逐字节复原零失效；chained/hybrid 的新 carry
    # 已是尾窗口径（2026-11-21 与一跑统一），strict 只复原内容半——chained
    # 存量键仍换代一次。regenerate 不受影响（键零变化）。
    audio_locked = (audio_policy == "keep") and (
        os.environ.get("LK_REFINE_AUDIO_KEY", "").strip().lower() != "strict")

    def _refine_spec_hash(index, seg_seed):
        # 阶段A/阶段B/迁移通道共用同一份采样配方 payload（原两处内联字典本就
        # 逐字段相同——三写漂移风险收拢为一处）。
        return bundle_mod.spec_hash(
            plan, index, seg_seed,
            {"base_steps": int(base_steps), "coarse_steps": int(coarse_steps),
             # scheduler 实值进键（native_flow 为历史默认值——默认画布字节零
             # 失效；切 pi_flow 档即换键，与一跑 payload 同口径）。
             "sampler_name": sampler_name, "scheduler": scheduler,
             # 调度精简（2026-12-04）：refine_schedule/refine_entry_sigma 控件已
             # 删除，重绘幅度唯一由 base_steps/coarse_steps（native_tail 网格截
             # 尾）决定。payload 两字段冻结为规范常量——native_tail 本就忽略
             # entry 值，冻结=同输出语义同键：默认 0.30 画布键零失效；非默认
             # 画布升级首轮全量重采一次（死旋钮值的一次性代价）；absolute_
             # linear 画布行为真变键应变。字段名保留=哈希输入形状稳定。
             "refine_entry_sigma": 0.30,
             "refine_schedule": "native_tail",
             "context_noise": float(context_noise),
             "carry_source": carry_source, "audio_policy": audio_policy,
             # hybrid 的混合比例影响输出，必须进键（其余模式忽略该值）。
             "carry_blend": float(carry_blend),
             # 模型经 io.Model 连线后检查点/外接 LoRA 变更不可见——用户以
             # model_tag 主动声明，非空才进键。
             "model_tag": str(model_tag or "") or None,
             "shift_video": float(shift_video), "shift_audio": float(shift_audio)},
            bundle_mod.PASS_SECOND,
        )

    if cache_on:
        # 与一跑同款可见性：束路径每轮必打（防 project_dir 摇摆静默换账本）。
        logging.info("[LKH3] refine project bundle: %s", bundle_dir)
    cache_manifest = None
    second_entries = {}
    if cache_on:
        cache_manifest = bundle_mod.load_manifest(bundle_dir) or {}
        second_entries = cache_manifest.get(bundle_mod.PASS_SECOND) or {}
    _first_ledger = (cache_manifest.get(bundle_mod.PASS_FIRST) or {}) if cache_manifest else {}
    _resolve_rehash_takes(plan, _first_ledger, allow_advance=False)

    # 匹配闸门 + 计划自适应再生（2026-11-26 用户定案「二采本质是生成」）：
    # 失配窗（armed：layout plan_hash ≠ 当前计划）不再一票拒绝——默认 auto 档
    # 就地【完整再生】（满噪起点 + 全网格调度 + 音频再生，与普通精修同算力只
    # 换起点），二采升级为「任何代次的一跑 latent + 当前计划 → 当前计划成片」
    # 的自适应生成器；strict 档拒绝（强制走 草稿→放大→精修 正统链，质量纯粹
    # 主义）；loose 档原样精修放行（自担音画异源）。legacy 条目（无 plan_hash
    # = 升级前采样，无法证明同源）：auto/strict 拒绝（武装 = 重跑一次草稿；
    # 内容代次无法事后补记，补记即撒谎），loose 放行。relay 已有同款源头闸门。
    _plan_match_mode = os.environ.get("LK_PLAN_MATCH", "").strip().lower()
    _regen_shots = set()
    if not cache_on:
        # 无台账 = 无校验凭据（R1-A P1-2）：LK_SEGMENT_CACHE=0 / 束不可用是
        # 明确支持的工作流——闸门跳过（宁放行不误杀），告警留痕。
        logging.warning(
            "[LKH3] second-pass refine: segment cache unavailable (off or no bundle dir) — no ledger to verify content identity, match gate skipped (A/V divergence at your own risk)")
    else:
        # 闸门域 = 本轮输出窗（R1-A P2-4）：与接力闸门、精修输出域三方对齐
        # ——range 外旧代次镜不归本轮管，不劫持 identity 捷径/再生调度。
        _mm, _legacy = _plan_mismatch_shots(
            plan, entries[start:end + 1], _first_ledger)
        _regen_shots, _gate_notes, _gate_fatal = _plan_gate_decision(
            _mm, _legacy, _plan_match_mode, arm="second-pass refine")
        for _note in _gate_notes:
            logging.warning("[LKH3] second-pass refine: %s", _note)
        if _gate_fatal:
            raise RuntimeError(_gate_fatal)

    # （恒等捷径已随 refine_schedule/refine_entry_sigma 控件删除而移除，
    # 2026-12-04：旧触发条件为 absolute_linear 且 entry≤0.05——控件删除后
    # 不可达。native_tail 下「近似直通」由 coarse_steps≈base_steps 的网格
    # 尾步自然表达，保持网格对齐语义。）

    # Per-shot conditioning must be built at the UPSCALED canvas so the
    # reference images re-encode in HD (the HIGH-conditioning equivalent).
    height = int(video.shape[3]) * 16
    width = int(video.shape[4]) * 16
    # 闸门时画布（R1-B P2）：出口 provenance 重算须与闸门重建同口径——此刻
    # 之后 plan 画布被改写为放大尺寸，再生/曾再生窗的身份哈希须按【本值】算。
    _gate_canvas = (int(plan.get("width") or 0), int(plan.get("height") or 0))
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

    # 用户接线态必须在此处（内部调度块）之前捕获（R1-B P0 2026-11-27）：
    # 内接块会无条件把算得的调度写进 external_sigmas——旧守卫测的是覆写后的
    # 变量（恒真）→ 再生整簇死代码 + auto 档失配静默 ship 音画异源。
    _sigmas_user_wired = external_sigmas is not None
    if external_sigmas is None:
        refine_steps = max(1, int(base_steps) - max(1, min(int(coarse_steps), int(base_steps) - 1)))
        # native_tail（T8 验收配方，Published LBH schedule 9/4/5）：与一跑同一
        # 份 base 网格从 coarse_steps 截断的尾部——精修全程落在蒸馏 LoRA 的训
        # 练网格上（网格对齐，无 OOD），入口 σ = 网格第 coarse 步（9/4 →
        # σ≈0.57 起，重雕预算充足）。重绘幅度唯一由 base_steps/coarse_steps
        # 控制——absolute_linear 线性爬坡分支已删除（2026-12-04 用户蒸馏模型
        # 实测离网格劣化画质）。
        total_steps = max(int(base_steps), refine_steps + 1)
        if scheduler == PI_FLOW_SCHEDULER_NAME:
            # pi-H3 档：同一「与一跑同网格截尾」哲学，网格族换 piflow_sigmas
            # ——4 步格的每个锚点都是蒸馏适配器自己的训练步位，从第 coarse
            # 锚点入场 = 其训练子轨迹，同样零 OOD（4/2 → 尾 [0.9, 0.666667, 0]）。
            full_grid = piflow_sigmas(max(int(base_steps), 2), float(shift_video))
        else:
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

    # 计划自适应再生的调度（2026-11-26）：失配窗需要【全网格】入场（σ≈1.0
    # 满噪 = 完整生成，与普通精修同算力只换起点）；普通窗继续用尾部。内部
    # 调度按 simple/base_steps 现算全网格；外接调度（用户自有）无法保证满噪
    # 入场 → 失配窗降级为普通精修并响亮告警（不做用户调度无法满噪的猜测）。
    _regen_sigmas = None
    if _regen_shots:
        if _sigmas_user_wired:
            logging.warning(
                "[LKH3] refine: under an external schedule, mismatched/legacy shots %s cannot be regenerated from full noise - handled as plain refine"
                "(A/V-divergence risk is yours; to regenerate, disconnect the external schedule and use the built-in schedule)", sorted(_regen_shots),
            )
            _regen_shots = set()
        else:
            if scheduler == PI_FLOW_SCHEDULER_NAME:
                _regen_sigmas = piflow_sigmas(max(2, int(base_steps)), float(shift_video))
            else:
                _regen_ms = _make_sampling(
                    model, model.get_model_object("model_sampling"),
                    float(shift_video), float(shift_audio), False,
                )
                _regen_sigmas = comfy.samplers.calculate_sigmas(
                    _regen_ms, "simple", max(2, int(base_steps))
                ).float().cpu()
            logging.warning(
                "[LKH3] refine: shots %s fail the plan match - plan-adaptive regeneration takes over (full-noise start + full-grid "
                "%d steps + audio regeneration; output follows the current plan)",
                sorted(_regen_shots), len(_regen_sigmas) - 1,
            )

    lora_cache = _lora_cache()
    clip_obj = plan.get("clip")
    progress = None
    # 进度条 total 按尾窗步数计（R2 N3 2026-11-27 留痕）：再生窗实跑全网格
    # max(2, base_steps) 步 → 有再生窗时进度瞬时 >100% 后回落（化妆性，
    # 修 = total 按窗分派求和，不值当）。
    if getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True):
        progress = comfy.utils.ProgressBar(max(1, int(base_steps) - max(1, int(coarse_steps))) * max(1, span_count))
    collected = []
    # 本轮实际重采样的窗（缓存命中不记）——审片章第二优先级（空重跑表陷阱，
    # 2026-11-24）：精修臂的 rehashed 章与一跑同语义，空表不再空章回落全片。
    sampled_windows = []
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

    ledger = VramLedger("refine")

    # 进度分母（2026-11-27 日志可读性定案）：镜头编号恒为全片绝对序号——
    # 「窗口N」是滑窗实现泄漏，用户无从对照；「精修镜头N/M」M=全片镜数。
    _total_shots = len(plan.get("segments") or [])

    _t_film = time.perf_counter()

    # ── 阶段A：单次 TE 常驻，预构建全部镜头条件 ─────────────────────────────
    # 旧循环每镜 TE↔DiT 互相挤出（条件构建把 DiT 挤出显存，采样再把它换回来），
    # 每镜白付一次 20GB+ 级模型重载。两阶段化：TE 只载一次、N 镜条件一次构建
    # 完，再进入纯采样阶段（DiT 载入后不再被 TE 挤出）。bundle 本体仍是本函
    # 数局部变量，但条件化内容自 2026-12-04 起按内容键落盘束目录（cond cache，
    # 见 cond_probe_key：键不含种子/调度）——抽卡/改调度轮命中即零 TE/VAE
    # 装载，写读双臂见下方循环。
    prebuilt = {}
    anchor_hits = {}
    anchor_keys = {}
    cond_times = {}
    cond_hits = 0
    _t_pre = time.perf_counter()
    # TE 懒载（R1 深审 P2，2026-11-24）：键拆分后全命中精修成为常态队列——
    # 无条件预载会让 100% 命中的整片精修也白付 32B TE 装载。改为首个真正要
    # 构建条件化的镜才载（与一跑懒载同设计）；release 语义不变（finally 兜底）。
    # try/finally：任意镜头预构建抛错时 TE 仍被释放，量化 32B 文本编码器
    # 不得滞留显存拖垮后续节点。
    try:
        for index in range(start, end + 1):
            entry_a = entries[index - start]
            # 与阶段B同口径（S5）：种子含重掷偏移——台账 spec 的 seed 字段
            # 才能与真实采样种子一致，跨口径走查不恒失配。
            seg_seed_base_a, seg_seed_a = _seg_seed_for(
                seed, index, seed_policy,
                int((plan.get("rehash_map") or {}).get(str(index + 1), 0)))
            if cache_on and carry_source == "anchor":
                # anchor 的 carry 哈希恒为 "anchor"，命中可在预构建前判定并跳过
                # 条件构建；chained/hybrid 的键依赖上一镜输出，只能在采样阶段判定
                #（届时该镜的预构建可能白做——接受，正确性不受影响）。
                v0a, vta = int(entry_a["video_offset"]), int(entry_a["video_tokens"])
                a0a, ata = int(entry_a["audio_offset"]), int(entry_a["audio_steps"])
                sv_a = video[..., v0a:v0a + vta, :, :]
                sa_a = audio[..., a0a:a0a + ata]
                spec_a = _refine_spec_hash(index, seg_seed_a) + ":" + _refine_content_fp(
                    sv_a, sa_a, audio_locked)
                key_a = bundle_mod.key_of(spec_a, "anchor")
                anchor_keys[index] = (key_a, spec_a)
                centry_a = second_entries.get(str(index)) or {}
                if centry_a.get("key") == key_a:
                    cached_a = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_SECOND, index,
                                                key=key_a)
                    if cached_a is not None:
                        anchor_hits[index] = cached_a
                        if logging.getLogger().isEnabledFor(logging.INFO):
                            logging.info("[LKH3] refine cache hit: shot %d (key %s..., decided before pre-build)", index + 1, key_a[:8])
                        continue
                if audio_locked and centry_a.get("key"):
                    # 升级迁移（零采样）：旧口径键=音频参与哈希——音频未变的存量
                    # 镜由此命中并按新口径落盘+台账推进，下轮直接新键命中；音频
                    # 已变的镜旧键复算不出（旧音频哈希不可知），正常重精修一次
                    # 后落新键。迁移失败不阻断（命中照用，台账留旧键下轮重试）。
                    legacy_a = bundle_mod.key_of(
                        _refine_spec_hash(index, seg_seed_a) + ":" + _refine_content_fp_legacy(sv_a, sa_a),
                        "anchor")
                    if centry_a.get("key") == legacy_a:
                        cached_a = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_SECOND, index,
                                                    key=legacy_a)
                        if cached_a is not None:
                            if _migrate_refine_entry(
                                    bundle_dir, cache_manifest, index, cached_a,
                                    key=key_a, spec_hash=spec_a, carry_hash="anchor",
                                    seed=seg_seed_base_a,
                                    rehash=int((plan.get("rehash_map") or {}).get(str(index + 1), 0))):
                                second_entries = cache_manifest.get(bundle_mod.PASS_SECOND) or {}
                                logging.info(
                                    "[LKH3] refine cache hit (legacy-key migration %s...->%s...): shot %d",
                                    str(legacy_a)[:8], str(key_a)[:8], index + 1,
                                )
                            else:
                                logging.info(
                                    "[LKH3] refine cache hit (legacy key; migration persist failed, retried next round): shot %d",
                                    index + 1,
                                )
                            anchor_hits[index] = cached_a
                            continue
            tb = time.perf_counter()
            conn_a = (plan.get("connected_by_segment") or {}).get(index + 1)
            cond_key_a = None
            if cond_cache_on:
                # 条件化落盘缓存读臂（2026-12-04）：键=媒体/prompt/长度超集探针
                # （cond_probe_key），不含种子/世代/采样调度——抽卡换种、改调度
                # 全量重跑在此零 TE/VAE 装载交付；chained 镜采样期判定命中导致
                # 的「白预构建」同样变成廉价盘读。必须在 _load_clip 之前：命中
                # 轮 TE 永不进场（wiring 钉在 tests/test_cond_cache_wiring.py）。
                cond_key_a = cond_probe_key(plan, index, conn_a)
                cached_cond = bundle_mod.load_cond_cache(bundle_dir, index, cond_key_a)
                if cached_cond is not None:
                    _cond_cache_reinject(cached_cond, plan)
                    prebuilt[index] = cached_cond
                    cond_hits += 1
                    cond_times[index] = time.perf_counter() - tb
                    if logging.getLogger().isEnabledFor(logging.INFO):
                        logging.info("[LKH3] refine conditioning cache hit: shot %d (key %s..., %.1fs)",
                                     index + 1, cond_key_a[:8], cond_times[index])
                    continue
            if clip_obj is None:
                clip_obj = _load_clip(plan)  # TE 懒载：首个构建镜才付装载
            ledger.begin(f"条件化(镜头{index + 1})")
            bundle = build_segment_bundle(
                plan, index, first_frame_override=None, clip=clip_obj,
                connected=conn_a,
            )
            ledger.end()
            bundle["av_latent"].pop("samples", None)
            prebuilt[index] = bundle
            if cond_cache_on and cond_key_a is not None:
                bundle_mod.save_cond_cache(bundle_dir, index, cond_key_a,
                                           _cond_cache_strip(bundle))
            cond_times[index] = time.perf_counter() - tb
            if logging.getLogger().isEnabledFor(logging.INFO):
                logging.info("[LKH3] refine pre-build shot %d conditioning=%.1fs", index + 1, cond_times[index])
    finally:
        if release_clip and clip_obj is not None:
            _release_clip(plan, clip_obj)
            clip_obj = None
    if logging.getLogger().isEnabledFor(logging.INFO):
        logging.info(
            "[LKH3] refine pre-build done: %d shots built + %d conditioning-cache hits + %d anchor hits in %.1fs - the sampling stage no longer loads the TE",
            len(prebuilt) - cond_hits, cond_hits, len(anchor_hits), time.perf_counter() - _t_pre,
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
        seg_seed_base, seg_seed = _seg_seed_for(
            seed, index, seed_policy,
            int((plan.get("rehash_map") or {}).get(str(index + 1), 0)))
        # 计划自适应再生窗标记（2026-11-26）：is_regen=本轮要满噪再生；was_regen=
        # 缓存条目本身就是上轮再生产物（命中回放音频必须取缓存而非合成）。
        is_regen = (index + 1) in _regen_shots
        was_regen = int((second_entries.get(str(index)) or {}).get("regen") or 0)

        # 阶段A判定的 anchor 命中：直接回填缓存段（零采样）。keep 下音频取
        # 【当前】一跑跨度（缓存音频是写入时快照，治愈后过期——与新鲜采样的
        # 回填同物）；下游 chained 续接也因此拿到成片实际播放的音频。
        if index in anchor_hits:
            cached_a = anchor_hits[index]
            if index == start:
                # 首镜命中时 Phase A 走 continue 分支，prebuilt 里没有它；
                # first_positive 只是伴随返回值（节点单输出口，调用方丢弃）。
                first_positive = prebuilt[start]["positive"] if start in prebuilt else None
            if logging.getLogger().isEnabledFor(logging.INFO):
                logging.info("[LKH3] refine shot %d: cache hit (decided before pre-build, zero sampling)", index + 1)
            # 再生条目（regen=1）的音频是【再生产物】= 当前剧本——回放取缓存；
            # 非再生条目才走 keep 合成（当前一跑音频）。
            hit_audio = (cached_a["audio"] if was_regen
                         else _refine_hit_audio(cached_a["audio"], seg_audio, audio_locked))
            collected.append({
                "segment": index + 1,
                "video": cached_a["video"].detach().to("cpu"),
                "audio": hit_audio.detach().to("cpu"),
            })
            previous_samples = comfy.nested_tensor.NestedTensor(
                (cached_a["video"], hit_audio)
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
                # 与一跑同口径：carry 指纹只盖尾窗（实际消费的内容），锚点/链式
                # 两套键因此可以相遇（2026-11-21 一跑死锁根治的同款修复）。
                # keep 下 carry 指纹同样只取视频半：锁定头音频在窗内仅供模型端
                # A/V 对齐、输出音频被回填覆盖——上游音频变化不影响本窗输出。
                _pt = (bundle_mod.carry_tail(*previous_samples.unbind())
                       if previous_samples is not None else None)
                cache_carry = (
                    _refine_content_fp(*_pt, audio_locked) if _pt is not None else "none"
                )
                cache_spec = _refine_spec_hash(index, seg_seed) + ":" + _refine_content_fp(
                    seg_video, seg_audio, audio_locked)
                cache_key = bundle_mod.key_of(cache_spec, cache_carry)
                centry = second_entries.get(str(index)) or {}
                cached = None
                if centry.get("key") == cache_key:
                    cached = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_SECOND, index,
                                              key=cache_key)
                elif audio_locked and centry.get("key"):
                    # 升级迁移（零采样，语义与 Phase A anchor 通道一致）。旧口径
                    # 的 carry = 【整窗对】哈希（HEAD 时代精修还没有 carry_tail
                    # 尾窗口径，R1 深审 P1 实证：尾窗复算对非首 chained 镜恒
                    # 失配、迁移通道整段死路）——必须按整窗对复算。
                    legacy_carry = (
                        bundle_mod.pair_hash(*previous_samples.unbind())
                        if previous_samples is not None else "none"
                    )
                    legacy_key = bundle_mod.key_of(
                        _refine_spec_hash(index, seg_seed) + ":" + _refine_content_fp_legacy(
                            seg_video, seg_audio),
                        legacy_carry)
                    if centry.get("key") == legacy_key:
                        cached = bundle_mod.load_segment(bundle_dir, bundle_mod.PASS_SECOND, index,
                                                  key=legacy_key)
                        if cached is not None:
                            if _migrate_refine_entry(
                                    bundle_dir, cache_manifest, index, cached,
                                    key=cache_key, spec_hash=cache_spec, carry_hash=cache_carry,
                                    seed=seg_seed_base,
                                    rehash=int((plan.get("rehash_map") or {}).get(str(index + 1), 0))):
                                second_entries = cache_manifest.get(bundle_mod.PASS_SECOND) or {}
                                logging.info(
                                    "[LKH3] refine cache hit (legacy-key migration %s...->%s...): shot %d",
                                    str(legacy_key)[:8], str(cache_key)[:8], index + 1,
                                )
                            else:
                                logging.info(
                                    "[LKH3] refine cache hit (legacy key; migration persist failed, retried next round): shot %d",
                                    index + 1,
                                )
                if cached is not None:
                    if logging.getLogger().isEnabledFor(logging.INFO):
                        logging.info("[LKH3] refine cache hit: shot %d (key %s...)", index + 1, cache_key[:8])
                    # 再生条目（regen=1）音频 = 再生产物（当前剧本），回放取缓存。
                    hit_audio = (cached["audio"] if was_regen
                                 else _refine_hit_audio(cached["audio"], seg_audio, audio_locked))
                    collected.append({
                        "segment": index + 1,
                        "video": cached["video"].detach().to("cpu"),
                        "audio": hit_audio.detach().to("cpu"),
                    })
                    # chained 模式的下游续接：裁剪后的输出尾部与整跑等价。
                    previous_samples = comfy.nested_tensor.NestedTensor(
                        (cached["video"], hit_audio)
                    )
                    continue
        if index == start:
            first_positive = bundle["positive"]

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
        if is_regen and carry_source != "none" and previous_samples is not None:
            # 再生窗的 carry 头取【影片至今】的尾窗（前窗精修/保留输出）——
            # 与成片连续，而非放大 latent 的旧代次尾巴（anchor 源）。
            # carry_source="none"（诊断隔离档）优先：显式不续接不被再生覆盖。
            prev_video, prev_audio = previous_samples.unbind()
            tokens = min(CARRY_TOKENS, int(prev_video.shape[2]))
            audio_steps = min(CARRY_AUDIO_STEPS, int(prev_audio.shape[-1]))
            if tokens > 0:
                head_video = prev_video[..., -tokens:, :, :]
                head_audio = prev_audio[..., -audio_steps:] if audio_steps > 0 else None
        elif carry_source == "anchor" and index > start:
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
        _lock_fix_applied = False
        if is_regen and bundle.get("is_original_audio") and bundle.get("mux_audio") is not None:
            # lock_source 再生窗音频修正（R1-B P2 修复 2026-11-27，见 helper）：
            # 当前 mux 源编码替换窗音频非 carry 区——在 mask 构造前完成，下方
            # mask 0 直通即输出当前源。
            _fixed = _regen_lock_source_window_audio(
                plan.get("audio_vae"), bundle["mux_audio"], window_audio, carry_a)
            if _fixed is not None:
                window_audio = _fixed
                _lock_fix_applied = True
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
        if is_regen:
            # 再生窗（2026-11-26）：视频全 1（x 从噪声起，stale 内容被掩码完全
            # 隔离）。音频分派：非 lock 模式 mask 1（carry 头锁定保 A/V 对齐，
            # 采样在当前条件化下再生音频 = 当前剧本音频）；lock_source 见下
            # （窗音频已被上方修正为当前 mux 源 → mask 0 直通 = 输出当前源，
            # 音画同源；修正不可用时回落旧内容并告警披露）。
            _lock_regen = bool(bundle.get("is_original_audio"))
            audio_mask = torch.zeros(
                (1, 1, window_audio.shape[2], window_audio.shape[3]),
                device=window_audio.device, dtype=torch.float32,
            ) if _lock_regen else torch.ones(
                (1, 1, window_audio.shape[2], window_audio.shape[3]),
                device=window_audio.device, dtype=torch.float32,
            )
            if not _lock_regen and carry_a > 0:
                audio_mask[..., :carry_a] = 0.0
            if _lock_regen and not _lock_fix_applied:
                logging.warning(
                    "[LKH3] refine shot %d: lock_source regen-window audio fix unavailable (no mux / encode failed)"
                    "——直通旧代次源音频（若本次失配源于换源音频，输出音画不同源）", index + 1,
                )
        elif audio_policy == "keep":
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
                    f"精修(镜头{index + 1})",
                    tokens=int(_wv.shape[2]) * int(_wv.shape[3]) * int(_wv.shape[4]),
                )
                samples = _sample_bundle(
                    seg_model, bundle,
                    steps=int(base_steps), shift_video=float(shift_video), shift_audio=float(shift_audio),
                    sampler_name=sampler_name, scheduler=scheduler, seed=seg_seed, cfg=float(cfg),
                    progress=progress,
                    external_noise=external_noise,
                    # 再生窗用全网格（满噪入场）；普通窗用尾部调度
                    external_sigmas=(_regen_sigmas if is_regen else external_sigmas),
                    external_sampler=external_sampler, external_noise_tensor=window_noise,
                    schedule_tag=f"(二跑镜头{index + 1}/{_total_shots})",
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
                    "[LKH3] 精修镜头%d 遇到瞬时权重预取失败（%s）——清理编译状态后重试 %d/2",
                    index + 1, str(e)[:100], _attempt + 1,
                )
                try:
                    comfy.model_prefetch.cleanup_prefetch_queues()
                except Exception:
                    pass
                model_management.soft_empty_cache()
                gc.collect()
        out_video, out_audio = nested_av_parts(samples)
        sampled_windows.append(index + 1)  # 本轮实际重采样窗——审片章来源之二
        if logging.getLogger().isEnabledFor(logging.INFO):
            _now = time.perf_counter()
            # 日志可读性（2026-11-27 用户反馈）：旧行「采样= 本镜= 双等值 +
            # 窗口编号 + σ 数组」全是实现泄漏——用户读不懂累计口径与窗口映射。
            # 新行=进度制 + 单一时长（本镜墙钟，含模型装载/重试）+ 累计 +
            # 条件化口径短注（预构建阶段已单列每镜条件耗时）。
            logging.info(
                "[LKH3] 精修镜头%d/%d 完成：本镜 %.1fs（含模型装载与重试）"
                "｜ 二采累计 %.1fs｜ 条件化已另计（预构建阶段）",
                index + 1, _total_shots, _now - t_shot, _now - _t_film,
            )
        if audio_mode is None:
            audio_mode = samples.get("gh_h3_audio_mode") or plan.get("audio_mode") or "native"
        if carry_t > 0:
            # Trim the duplicated carried span so the assembled film keeps the
            # upscaled layout's offsets 1:1.
            out_video = out_video[..., carry_t:, :, :]
            out_audio = out_audio[..., carry_a:]
        # Δ统计与音频三分量日志（2026-11-24 时间审查 #5）：每窗做两次整窗视频
        # 的 fp32 CPU 拷贝 + 同步 D2H——排障数据搬 LK_DEBUG 门后，日常队列零付。
        if os.environ.get("LK_DEBUG", "").strip() and logging.getLogger().isEnabledFor(logging.INFO):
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
                    # 再生窗实际跑 _regen_sigmas 全网格（R1-B P3：旧实现报尾部
                    # 调度步数/入口σ，排障遥测在最需要排障的窗失真）。
                    _use_sigmas = _regen_sigmas if is_regen else external_sigmas
                    logging.info(
                        "[LKH3] 精修镜头%d: 步数=%d 入口σ=%.4f | 输出-输入 |Δ|max=%.4f mean=%.4f | 输入std=%.4f 输出std=%.4f | 窗口=%s 裁剪=%d",
                        index + 1, len(_use_sigmas) - 1, float(_use_sigmas[0]),
                        float(_diff.max()), float(_diff.mean()),
                        float(_in.std()), float(_out.std()),
                        tuple(window_video.shape), carry_t,
                    )
        if audio_policy == "keep" and not is_regen:
            # Composite the first pass's audio back verbatim AFTER the trim:
            # the sampled window carries the locked previous-tail audio only
            # for model-side A/V alignment - the film's soundtrack stays the
            # first pass's own span, untouched.
            # 再生窗例外（2026-11-26）：采样出的音频就是当前剧本音频——合成
            # 旧输入音频等于把换剧本事故原样 ship 出去。
            out_audio = seg_audio
        if os.environ.get("LK_DEBUG", "").strip() and logging.getLogger().isEnabledFor(logging.INFO):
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
            # 逐镜帧缓存章：本窗二跑内容键（命中/新鲜/锚路由三路都在此收敛，
            # cache 关闭时为 None → 不盖章 → 下游帧缓存臂停用）
            **({"key": cache_key} if cache_key else {}),
        })
        if cache_on:
            if bundle_mod.save_segment(bundle_dir, bundle_mod.PASS_SECOND, index, out_video,
                                        out_audio, key=cache_key):
                try:
                    bundle_mod.note_segment(
                        cache_manifest, bundle_mod.PASS_SECOND, index,
                        key=cache_key, spec_hash=cache_spec, carry_hash=cache_carry,
                        seed=seg_seed_base, rehash=int((plan.get("rehash_map") or {}).get(str(index + 1), 0)),
                        regen=(1 if is_regen else 0),
                    )
                    bundle_mod.save_manifest(bundle_dir, cache_manifest)
                    second_entries = cache_manifest.get(bundle_mod.PASS_SECOND) or {}
                except Exception as _exc:
                    # 台账写失败不掀翻 run（与迁移通道同款失败哲学）：本轮内存
                    # 自洽，下轮该窗按 miss 重采收敛（R1-B P3：原实现裸抛会把
                    # 已采完的窗口全部损失）。
                    logging.warning("[LKH3] refine shot %d ledger write failed (this window resamples next run): %s",
                                    index + 1, _exc)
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
    _out_ph_by_shot = {}
    # 再生/曾再生窗 provenance 与【闸门权威】同口径（R1-B P2）：台账种子基 +
    # 闸门时画布。旧实现用精修种子基（execute 恒 seed=0）+ 放大画布双重不一致
    # → 下游闸门重建恒失配 → 再生窗永不缓存收敛。
    _ph_plan = dict(plan)
    _ph_plan["width"], _ph_plan["height"] = _gate_canvas
    for _idx in range(start, end + 1):
        _shot = _idx + 1
        _e = entries[_idx - start]
        _is_r = _shot in _regen_shots
        _was_r = int((second_entries.get(str(_idx)) or {}).get("regen") or 0)
        if _is_r or _was_r:
            _led1 = _first_ledger.get(str(_idx)) or {}
            if "seed" in _led1:
                _out_ph_by_shot[_shot] = bundle_mod.plan_content_hash(
                    _ph_plan, _idx, int(_led1["seed"]), int(_led1.get("rehash") or 0))
            else:
                # legacy 并入再生窗：台账无种子基可重建（下游按 legacy 跳过，
                # 值仅作 provenance 留痕）——按精修种子基 + 闸门画布盖章。
                _sb = _seg_seed_for(seed, _idx, seed_policy,
                                    int((plan.get("rehash_map") or {}).get(str(_shot), 0)))[0]
                _out_ph_by_shot[_shot] = bundle_mod.plan_content_hash(
                    _ph_plan, _idx, _sb, int((plan.get("rehash_map") or {}).get(str(_shot), 0)))
        elif _e.get("plan_hash"):
            _out_ph_by_shot[_shot] = _e["plan_hash"]
    for item, entry in zip(collected, entries[start:end + 1]):
        tokens = int(item["video"].shape[2])
        out_entries.append({
            "segment": item["segment"],
            "video_offset": video_offset,
            "video_tokens": tokens,
            "audio_offset": audio_offset,
            "audio_steps": int(item["audio"].shape[-1]),
            "frames": _pixel_frames_from_latent_t(tokens),
            # 计划侧内容身份（按窗重算）：再生/再生死拿当前计划哈希（provenance
            # 随再生更新），普通窗透传输入 layout 的。
            **({"plan_hash": _out_ph_by_shot[item["segment"]]}
               if item["segment"] in _out_ph_by_shot else {}),
            # 逐镜帧缓存章：本窗二跑内容键随行（AV 解码缓存键的 own 分量）
            **({"key": item["key"]} if item.get("key") else {}),
        })
        video_offset += tokens
        audio_offset += int(item["audio"].shape[-1])
    _out_head_trim = _refine_head_trim_out(layout, start)
    # 逐镜帧缓存章的束目录：优先输入 layout（放大 hop 已透传），回落 plan 同口径
    _frame_bundle_dir = ((layout.get("bundle_dir") if isinstance(layout, dict) else None)
                         or (plan.get("bundle_dir") if isinstance(plan, dict) else None))
    out = {
        "samples": comfy.nested_tensor.NestedTensor((out_video, out_audio)),
        # 音频模式：采样窗逐镜采集（首窗定调）；全命中轮无人采集 → 回落输入
        # latent / plan（R1 深审 P2：lock_source 全命中曾被误标 native，解码端
        # 对源音频误跑起始清理——键拆分让全命中常态化后暴露面大增）。
        "gh_h3_audio_mode": (audio_mode or refined_latent.get("gh_h3_audio_mode")
                             or plan.get("audio_mode") or "native"),
        "lk_layout": {
            "version": 1,
            "pass": "second",
            "latent_continue": bool(plan.get("latent_continue", True)),
            "range": {"start": start + 1, "end": end + 1},
            "video_hw": [int(out_video.shape[3]), int(out_video.shape[4])],
            "segments": out_entries,
            # 本轮重跑镜清单——与一跑装配同款三级优先（R1 深审 A7 录入表 >
            # 本轮实际采样窗（2026-11-24：空表不再空章）> take>0 全集）。
            "rehashed": _rehashed_stamp(plan, out_entries, sampled=sampled_windows),
            # 逐镜帧缓存章：束目录随行（优先输入 layout 的——放大 hop 已透传；
            # 回落 plan 的同口径）。缺省=下游帧缓存臂停用，走原整片解码。
            **({"bundle_dir": _frame_bundle_dir}
               if _frame_bundle_dir else {}),
            # run 首段续接头标记透传（2026-11-24 时间审查 #2，正确性）：精修
            # 不裁一跑的续接头（它留在首段跨度里），解码端裁剪依据必须随行，
            # 否则放大→精修→解码臂的成片头部多 22 帧 ghost 内容。
            **({"head_trim": _out_head_trim} if _out_head_trim else {}),
        },
    }
    # 条件化缓存容量清扫（2026-12-04）：成功出口才清（镜像帧缓存的失败路径
    # 哲学——本轮写失败的 cond 文件留给下轮命中，不因本轮失败而误删）。
    if cond_cache_on:
        bundle_mod.gc_cond_cache(bundle_dir)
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
            display_name="MiniMax-H3 Second-Pass Segment Refine (LK)",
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
                    tooltip="The entire upscaled AV latent (with lk_layout) — from AV Latent Upscale or a learned upscaler; its layout must match the Segment Plan.",
                ),
                io.Custom(SEGMENT_TYPE).Input("segments", display_name="Segment Plan"),
                io.Model.Input("model"),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01),
                io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, step=0.01),
                io.Int.Input("base_steps", default=9, min=2, max=1000,
                             tooltip="Steps of the full base schedule (corresponds to T8 ParityPlan's base). Refine steps = base - coarse."),
                io.Int.Input("coarse_steps", default=4, min=1, max=1000,
                             tooltip="Coarse-pass cutoff: the base schedule enters the refine segment from the Nth sigma on (corresponds to T8 ParityPlan's coarse). Refine steps = base - coarse."),
                io.Combo.Input(
                    "sampler_name", options=SAMPLER_OPTIONS, default=DEFAULT_SAMPLER_NAME,
                    tooltip="Second-pass sampler. lcm/standard names = comfy's native FLOW_AV routing (aligned with the first pass's official pika routing); dual_clock_euler = compatibility routing.",
                ),
                io.Combo.Input(
                    "audio_policy", options=["keep", "regenerate"], default="keep",
                    tooltip="keep = the second pass fully preserves the audio generated in the first pass (equivalent to T8's legacy_policy); regenerate = the audio is refined together with the video.",
                ),
                io.Boolean.Input(
                    "release_clip", default=False, advanced=True,
                    tooltip="Keep this off (default): after unload the int8-quantized 32B text encoder is reloaded, and the hot-reloaded quantization state differs from the first load, degrading the reference embeddings. Enabling this only saves VRAM, at the cost of reference stability.",
                ),
                io.Boolean.Input("free_between_segments", default=True, advanced=True),
                io.Combo.Input(
                    "carry_source", options=["anchor", "chained", "hybrid", "none"], default="anchor",
                    tooltip="Seam strategy for the refine windows (default: anchor to the first pass): anchor = each window head takes the previous shot's tail from the upscaled draft — after changing one first-pass shot, "
                            "the second pass resamples only that shot while everything else is a cache hit, and refine quality does not drift shot by shot; chained = takes the previous shot's refined output tail (seams are fully continuous with the final cut, "
                            "but changing one shot cascades a resample of everything downstream); hybrid = a mix of both; none = no continuation (for diagnostics). "
                            "This is not the same as the first-pass Composer's Continuation Source: that one governs the draft resample range, this one governs refine seams.",
                ),
                io.Float.Input(
                    "context_noise", default=0.15, min=0.0, max=1.0, step=0.05,
                    optional=True,
                    tooltip="Re-noise strength at the continuation head (equivalent to the first pass's Context noise). The refine starts from mid-schedule sigmas; a fully locked head (0) is an out-of-distribution input and flickers from shot 2 on; 0.1-0.2 lets the sampler lightly re-clean the head. The head is cropped and never reaches the final cut — tuning this only affects what the model sees.",
                ),
                io.Float.Input(
                    "carry_blend", default=0.5, min=0.0, max=1.0, step=0.05,
                    optional=True,
                    tooltip="Only takes effect when Continuation Source = hybrid: the continuation head = blend × the previous shot's refined output tail + (1-blend) × the first pass's upscaled anchor tail. 1.0 = pure chained (most continuous seams, drift accumulates shot by shot), 0.0 = pure anchor (zero drift), 0.5 balances both.",
                ),
                # 尾插（真尾位=widgets_values[-1]，旧画布缺位=默认值）：精修网
                # 格族选择。native_flow = 现「simple 网格截尾」；pi_flow = pi-H3
                # 蒸馏适配器的训练网格截尾（须与一跑调度同档，且 base/coarse
                # 换算语义不变）。无外接调度 socket——refine 是抛光层，此 combo
                # 是唯一的网格族入口。**必须 optional=True 且排在 carry_blend
                # 之后**：object_info 按 required/optional 分桶序列化——required
                # 桶会把本控件顶到 carry_source 之后、context_noise/carry_blend
                # 之前，前端按桶序映射 widgets_values → 旧画布两浮点各错一位
                # （carry_blend→context_noise 静默错位，v3.1.0 同款事故）。
                io.Combo.Input(
                    "scheduler", options=[DEFAULT_SCHEDULER_NAME, PI_FLOW_SCHEDULER_NAME],
                    default=DEFAULT_SCHEDULER_NAME,
                    optional=True,
                    tooltip="Refine grid family. native_flow = the classic tail of a 'simple' full schedule (T8 recipe); pi_flow = the tail of the pi-H3 trained schedule — pair with scheduler=pi_flow on the first-pass guider, recommended base_steps/coarse_steps = 4/2.",
                ),
                io.Custom(RUNTIME_TYPE).Input(
                    "runtime", optional=True, display_name="Decode Settings",
                    tooltip="CLIP + video/audio VAE bundle — just one wire from the Composer's Decode Settings. When not connected, models are loaded by the names in the model settings.",
                ),
                # No external sigmas socket here ON PURPOSE: the refine is a
                # polish layer whose schedule must be a low-sigma tail.  A
                # visible socket invites wiring a vendor's FULL first-pass
                # schedule (sigma starts at 1.0), silently turning pass 2 into
                # a full regeneration and discarding the first pass's
                # continuity.  Redraw strength is controlled ONLY by
                # base_steps/coarse_steps (the native_tail grid tail — always
                # on the distilled LoRA's training grid); the entry-sigma
                # widget and the schedule combo were removed (2026-12-04:
                # off-grid linear ramps measurably degrade distilled models).
                # The engine-level external_sigmas parameter stays available
                # for a future guarded UI.
                io.Noise.Input(
                    "noise", optional=True, display_name="Noise",
                    tooltip="An external NOISE primitive (contributes per-shot seeds and noise generation). When not connected, noise is generated internally.",
                ),
            ],
            outputs=[
                io.Latent.Output(
                    "av_latent", display_name="AV Latent",
                    tooltip="The entire HD AV latent (with lk_layout) — connect to AV Decode & Save to render the mp4.",
                ),
            ],
        )

    @classmethod
    def execute(cls, av_latent, segments, model, shift_video, shift_audio,
                base_steps, coarse_steps, sampler_name, audio_policy,
                release_clip=False, free_between_segments=True,
                carry_source="anchor", context_noise=0.15,
                carry_blend=0.5,
                runtime=None, noise=None, model_tag="",
                scheduler=DEFAULT_SCHEDULER_NAME):
        clip, video_vae, audio_vae = runtime_parts(runtime)
        model = _model_estimate_loading(model, "二跑精修(DiT)")
        return io.NodeOutput(*run_refine_segments(
            model, segments, av_latent,
            base_steps=base_steps, coarse_steps=coarse_steps,
            shift_video=shift_video, shift_audio=shift_audio,
            sampler_name=sampler_name, scheduler=scheduler,
            seed=0, seed_policy="fixed", cfg=1.0,
            release_clip=release_clip, free_between_segments=free_between_segments,
            audio_policy=audio_policy, carry_source=carry_source,
            context_noise=context_noise, carry_blend=carry_blend,
            model_tag=model_tag,
            clip=clip, video_vae=video_vae, audio_vae=audio_vae,
            external_sigmas=None, external_noise=noise, external_sampler=None,
        ))
