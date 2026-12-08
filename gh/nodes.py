from __future__ import annotations

import math
import os
import re
import json
import logging
import gc
import shutil
import subprocess
import tempfile
import threading
import time

import folder_paths
import nodes
import torch
import comfy.model_management as model_management
from comfy_api.latest import io
from comfy_api.latest._input_impl import VideoFromFile
from comfy_extras import nodes_audio

from .conditioning import build_conditioning
from .core import RUNTIME_TYPE, align_frame_count_down
from . import bundle as gh_bundle
from . import doc_import
from .long_video import (
    MAX_DURATION,
    MAX_SEGMENTS,
    MIN_DURATION,
    SEGMENT_TYPE,
    _parse_shot_selection,
    build_empty_plan_latent,
    build_plan_from_shot_nodes,
)


NODE_CATEGORY = "LK/MiniMax H3 Integration"
MAX_RESOLUTION = 16384
ASPECTS = {
    "adaptive": None,
    "16:9": 16 / 9,
    "9:16": 9 / 16,
    "3:2": 3 / 2,
    "2:3": 2 / 3,
    "4:3": 4 / 3,
    "3:4": 3 / 4,
    "1:1": 1.0,
    "21:9": 21 / 9,
}
DEFAULT_CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"


def _uploaded_media(name, tooltip=None, hidden=False):
    """Store a custom-uploaded filename without Combo enum validation.

    The DOM panel owns the upload control.  A fixed upload Combo cannot
    represent an unused slot: ComfyUI validates every submitted Combo value,
    so the old ``(none)`` sentinel made the last empty media slots invalid.
    Empty strings are valid optional STRING values and are converted to None
    by the existing file loaders.
    """
    return io.String.Input(
        name,
        default="",
        optional=True,
        tooltip=tooltip,
        extra_dict={"hidden": True} if hidden else None,
    )


def _hidden_combo(name, options, default=None):
    return io.Combo.Input(
        name,
        options=options,
        default=default,
        extra_dict={"hidden": True},
    )


def _hidden_boolean(name, default):
    return io.Boolean.Input(name, default=default, extra_dict={"hidden": True})


def _hidden_float(name, default, minimum, maximum, step, round_value=None):
    return io.Float.Input(
        name,
        default=default,
        min=minimum,
        max=maximum,
        step=step,
        round=round_value,
        extra_dict={"hidden": True},
    )


def _hidden_int(name, default, minimum, maximum, step=1):
    return io.Int.Input(
        name,
        default=default,
        min=minimum,
        max=maximum,
        step=step,
        extra_dict={"hidden": True},
    )


def _default_model(options, preferred):
    return preferred if preferred in options else (options[0] if options else None)


def _release_text_encoder(clip) -> None:
    """Best-effort CLIP-only VRAM release across ComfyUI versions."""
    patcher = getattr(clip, "patcher", None)
    unloaded = False
    try:
        if patcher is not None:
            unload = getattr(model_management, "unload_model_and_clones", None)
            if not callable(unload):
                # Compatibility with ComfyUI builds that used the older name.
                unload = getattr(model_management, "unload_model_clones", None)
            if callable(unload):
                unload(patcher)
                unloaded = True
    except Exception as exc:
        logging.warning("MiniMax H3 could not explicitly unload the text encoder: %s", exc)
    finally:
        if patcher is not None and not unloaded:
            try:
                # Last-resort targeted offload. Never unload every model here:
                # both VAEs are still required by downstream nodes.
                detach = getattr(patcher, "detach", None)
                if callable(detach):
                    detach()
            except Exception as exc:
                logging.warning("MiniMax H3 could not detach the text encoder: %s", exc)
        try:
            empty_cache = getattr(model_management, "soft_empty_cache", None)
            if callable(empty_cache):
                empty_cache()
        except Exception as exc:
            logging.warning("MiniMax H3 could not clear released text-encoder cache: %s", exc)


def _round32(value: float) -> int:
    return max(32, int(value / 32 + 0.5) * 32)


def calculate_canvas(aspect: str, megapixels: float, source_width=None, source_height=None):
    ratio = ASPECTS.get(aspect, ASPECTS["16:9"])
    if ratio is None:
        try:
            ratio = float(source_width) / float(source_height)
        except (TypeError, ValueError, ZeroDivisionError):
            ratio = ASPECTS["16:9"]
    area = max(0.05, float(megapixels)) * 1024 * 1024
    # Round both axes independently from the requested aspect ratio. Using
    # area / rounded_width makes even 1:1 drift after the second rounding.
    width = _round32((area * ratio) ** 0.5)
    height = _round32((area / ratio) ** 0.5)
    if ratio == 1.0:
        height = width
    return min(MAX_RESOLUTION, width), min(MAX_RESOLUTION, height)


def calculate_length(duration_seconds: float) -> int:
    requested_frames = max(5, round(float(duration_seconds) * 24))
    return requested_frames + (5 - (requested_frames % 17)) % 17


def calculate_length(duration_seconds: float) -> int:
    requested_frames = max(5, round(float(duration_seconds) * 24))
    return requested_frames + (5 - (requested_frames % 17)) % 17


def _guard_media_file_path(value):
    """Manager PR #3478 重审#2（媒体文件名路径门）：视频/音频文件名来自工作
    流输入（shot_json / 上传控件），/prompt 请求可注入任意路径——此前仅有
    存在性检查，解码或逐字节拷贝（Composer 落盘 temp 后 core /view 可服务）
    能读账号可读的任何文件。字符串层拒 UNC/盘符/绝对路径/``..``；再经
    get_annotated_filepath 解析，按注记标签把 realpath+commonpath 钉到对应
    的 ComfyUI 托管根：裸名与 [input]→input（重审判据），[temp]→temp
    （Composer 内部媒体落盘通道），[output]→output。返回校验后 realpath，
    违规返回 None（调用方告警并跳过该槽位）。"""
    value = str(value or "").strip()
    if not value or value == "(none)":
        return None
    if value.startswith(("\\\\", "//")) or os.path.splitdrive(value)[0]:
        logging.warning("[LKH3] media filename illegal (network path/drive letter) — skipped: %r", value)
        return None
    if os.path.isabs(value) or ".." in value.replace("\\", "/").split("/"):
        logging.warning("[LKH3] media filename illegal (absolute path/parent traversal) — skipped: %r", value)
        return None
    low = value.lower()
    if low.endswith("[temp]"):
        root = folder_paths.get_temp_directory()
    elif low.endswith("[output]"):
        root = folder_paths.get_output_directory()
    else:
        root = folder_paths.get_input_directory()
    annotated = folder_paths.get_annotated_filepath(value)
    path = annotated if annotated else os.path.join(root, value)
    try:
        resolved = os.path.realpath(path)
        root_real = os.path.realpath(root)
        if os.path.commonpath((resolved, root_real)) != root_real:
            logging.warning("[LKH3] media filename resolves outside the managed root — skipped: %r", value)
            return None
    except (ValueError, OSError) as exc:
        logging.warning("[LKH3] media filename resolution failed — skipped: %r (%s)", value, exc)
        return None
    if not os.path.isfile(resolved):
        return None
    return resolved


def _load_image_file(value):
    if not value or value == "(none)":
        return None
    if _guard_media_file_path(value) is None:
        logging.warning("[LKH3] reference image %s not inside the managed root or missing (skipped)", value)
        return None
    image, _mask = nodes.LoadImage().load_image(value)
    return image


def _load_audio_file(value):
    if not value or value == "(none)":
        return None
    if _guard_media_file_path(value) is None:
        logging.warning("[LKH3] reference audio %s not inside the managed root or missing (skipped)", value)
        return None
    try:
        return nodes_audio.LoadAudio.load(value)[0]
    except Exception as primary_error:
        # ComfyUI's PyAV loader can reject otherwise usable files (notably
        # some FLAC encoders or files containing a damaged metadata/frame
        # block).  Decode through FFmpeg to a plain PCM WAV as a compatibility
        # fallback.  This also broadens support to common formats such as
        # M4A/AAC, OGG/Opus, WMA and AIFF without changing H3's AUDIO contract.
        source_path = folder_paths.get_annotated_filepath(value)
        try:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                import imageio_ffmpeg
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

            with tempfile.TemporaryDirectory(prefix="minimax_h3_audio_") as temp_dir:
                wav_path = os.path.join(temp_dir, "decoded.wav")
                process = subprocess.run(
                    [
                        ffmpeg,
                        "-hide_banner", "-loglevel", "error", "-y",
                        "-fflags", "+discardcorrupt", "-err_detect", "ignore_err",
                        "-i", source_path,
                        "-vn", "-map", "0:a:0",
                        "-c:a", "pcm_s16le", wav_path,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if process.returncode != 0 or not os.path.isfile(wav_path):
                    details = (process.stderr or "").strip()[-1200:]
                    raise RuntimeError(details or f"FFmpeg exited with code {process.returncode}")
                waveform, sample_rate = nodes_audio.load(wav_path)
                logging.info(
                    "MiniMax H3 decoded audio through FFmpeg compatibility fallback: %s",
                    os.path.basename(source_path),
                )
                return {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}
        except Exception as fallback_error:
            raise RuntimeError(
                f"Failed to decode audio {os.path.basename(str(source_path))}."
                "The node supports common audio formats, but the file may be corrupt, its extension may not match the actual encoding, "
                "or this environment has no usable FFmpeg."
                f"\nComfyUI/PyAV: {primary_error}"
                f"\nFFmpeg fallback: {fallback_error}"
            ) from fallback_error


def _trim_audio_to_duration(audio, duration_seconds):
    """Return a same-rate AUDIO value exactly matching the requested duration."""
    if audio is None:
        return None
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    sample_count = max(1, round(float(duration_seconds) * sample_rate))
    trimmed = waveform[..., :sample_count]
    if trimmed.shape[-1] < sample_count:
        trimmed = torch.nn.functional.pad(trimmed, (0, sample_count - trimmed.shape[-1]))
    return {"waveform": trimmed, "sample_rate": sample_rate}


def _apply_audio_selection(audio, selection):
    """Slice an AUDIO value by a saved UI range without changing its rate."""
    if audio is None or not selection:
        return audio
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    start_seconds, end_seconds = selection
    start_sample = max(0, min(waveform.shape[-1], round(float(start_seconds) * sample_rate)))
    end_sample = max(start_sample + 1, min(waveform.shape[-1], round(float(end_seconds) * sample_rate)))
    return {"waveform": waveform[..., start_sample:end_sample], "sample_rate": sample_rate}


def _sample_video_frames(frames, source_fps, target_frames):
    """Convert the source to 24fps without changing playback speed.

    The caller supplies H3's maximum target frame count. Longer references are
    clipped to that window, while shorter references keep their own duration
    instead of repeating their final frame to fill the generated-video length.
    """
    if frames is None or frames.shape[0] <= 1:
        return frames
    source_fps = float(source_fps or 0)
    requested = max(1, int(target_frames))
    # Keep the old helper contract for direct callers that pass a legacy FPS
    # value. The node itself passes the calculated target frame count.
    if requested <= 30:
        target_fps = requested
        duration = min(frames.shape[0] / source_fps, 360 / 24) if source_fps > 0 else 0
        target_frames = min(360, max(48, round(duration * target_fps)))
        if source_fps <= 0:
            sampled = frames[:target_frames]
        else:
            source_end = min(frames.shape[0] - 1, max(0, math.ceil(duration * source_fps) - 1))
            indices = torch.linspace(0, source_end, target_frames).round().long()
            return frames[indices]
    else:
        if source_fps > 0:
            source_duration_frames = max(1, round(frames.shape[0] * 24 / source_fps))
            target_frames = min(requested, source_duration_frames)
        else:
            target_frames = min(requested, frames.shape[0])
    if source_fps <= 0:
        source_indices = torch.arange(target_frames, dtype=torch.long)
    else:
        # Preserve source playback rate: 60fps -> 24fps drops frames at the
        # 24fps cadence; 12fps -> 24fps repeats source frames at that cadence.
        source_indices = torch.floor(torch.arange(target_frames, dtype=torch.float32) * source_fps / 24).long()
    source_indices = source_indices.clamp(max=frames.shape[0] - 1)
    return frames[source_indices][:target_frames]


def _load_video_frames(value, target_frames):
    if not value or value == "(none)":
        return None, None
    path = _guard_media_file_path(value)
    if path is None:
        logging.warning("[LKH3] reference video %s not inside the managed root or missing (skipped)", value)
        return None, None
    components = VideoFromFile(path).get_components()
    frames = components.images
    frames = _sample_video_frames(frames, components.frame_rate, target_frames)
    return frames, components.audio


def _load_video_object(video, target_frames, label=""):
    """Decode a connected io.Video socket object into (frames, soundtrack)."""
    if video is None:
        return None, None
    try:
        components = video.get_components()
    except Exception as exc:
        # VideoFromFile 惰性：损坏文件能通过存在性预检在这里才炸——静默吞掉
        # 会让参考视频无声缺席条件化，必须留痕（label 带镜号/槽位归属）。
        logging.warning("[LKH3] %s reference video decode failed (skipped): %s", label, exc)
        return None, None
    frames = components.images
    if frames is None:
        return None, None
    frames = _sample_video_frames(frames, components.frame_rate, target_frames)
    return frames, components.audio


def _as_audio_value(audio):
    """Normalize an io.Audio socket value into the internal dict shape."""
    if audio is None:
        return None
    if isinstance(audio, dict):
        return audio if audio.get("waveform") is not None else None
    waveform = getattr(audio, "waveform", None)
    if waveform is None:
        return None
    return {"waveform": waveform, "sample_rate": getattr(audio, "sample_rate", None)}


_CONNECTED_MEDIA_KINDS = ("first_frame", "last_frame", "image", "video", "audio")
_CONNECTED_APPLY_MODES = ("all segments", "per segment (in order)")


def _connected_media_inputs():
    """Native connectable media sockets (V3 Autogrow).

    Five socket groups — first/last frame, images, videos, audios — rendered
    by ComfyUI as regular input sockets: native drag, snap and serialization.
    A connected socket OVERRIDES the panel's same-kind upload.  Declared after
    every legacy widget so existing workflow widget positions remain unchanged.
    """
    inputs = [
        io.Combo.Input(
            "conn_apply",
            options=list(_CONNECTED_APPLY_MODES),
            default="all segments",
            tooltip=(
                "How connected media map to segments: 'all segments' applies the "
                "same references to every segment in range; 'per segment (in "
                "order)' gives the first/last frame to the range's first/last "
                "segment and distributes images, videos and audios one segment "
                "each in order."
            ),
        ),
    ]
    for group_id, factory, label, count in (
        ("conn_first_frame", io.Image.Input, "First frame (connected)", 1),
        ("conn_last_frame", io.Image.Input, "Last frame (connected)", 1),
        # Per-segment groups follow the segment count: the frontend materializes
        # one slot per segment, so the pool must cover every possible segment.
        ("conn_image", io.Image.Input, "Ref image (connected)", MAX_SEGMENTS),
        ("conn_video", io.Video.Input, "Ref video (connected)", MAX_SEGMENTS),
        ("conn_audio", io.Audio.Input, "Ref audio (connected)", MAX_SEGMENTS),
    ):
        inputs.append(io.Autogrow.Input(
            group_id,
            optional=True,
            template=io.Autogrow.TemplatePrefix(
                input=factory(
                    group_id,
                    optional=True,
                    display_name=label,
                    tooltip=f"{label}: when connected, overrides the panel-uploaded media in the same slot.",
                ),
                prefix=f"{group_id}_", min=0, max=count),
            tooltip=f"{label}: when connected, overrides the panel-uploaded media in the same slot.",
        ))
    return inputs


def _collect_connected_media(conn_media):
    """Flatten the Autogrow socket values into one media set.

    Each Autogrow input arrives as a dict keyed by its socket names
    (``conn_image_0`` ...), ordered by ordinal.  Image batches are split into
    one reference per frame.  The result is distributed across segments by
    ``build_multi_plan`` according to the ``conn_apply`` mode.  The pool holds
    one reference per segment (MAX_SEGMENTS); per-segment kind limits are
    enforced downstream when each segment bundle is built.
    """
    collected = {"first_frame": None, "last_frame": None, "images": [], "videos": [], "audios": []}
    for key, bundle in (conn_media or {}).items():
        if not isinstance(bundle, dict):
            continue
        kind = key[5:] if key.startswith("conn_") else None
        if kind not in _CONNECTED_MEDIA_KINDS:
            continue
        values = []
        for slot in sorted(bundle, key=lambda name: int(name.rsplit("_", 1)[-1]) if name.rsplit("_", 1)[-1].isdigit() else 0):
            value = bundle.get(slot)
            if value is None:
                continue
            if kind == "audio":
                value = _as_audio_value(value)
            if value is None:
                continue
            values.append(value)
        if not values:
            continue
        if kind in ("first_frame", "last_frame"):
            collected[kind] = values[0]
        elif kind == "image":
            for tensor in values:
                for frame_index in range(int(tensor.shape[0])):
                    if len(collected["images"]) >= MAX_SEGMENTS:
                        break
                    collected["images"].append(tensor[frame_index:frame_index + 1])
        elif kind == "video":
            collected["videos"].extend(values[:MAX_SEGMENTS])
        elif kind == "audio":
            collected["audios"].extend(values[:MAX_SEGMENTS])
    collected["images"] = collected["images"][:MAX_SEGMENTS]
    collected["videos"] = collected["videos"][:MAX_SEGMENTS]
    collected["audios"] = collected["audios"][:MAX_SEGMENTS]
    return collected


class MiniMaxH3ComposerGH(io.ComfyNode):
    # The composer bakes the loaded CLIP/VAE objects and the shot plan into
    # its outputs; downstream conditioning embeds those objects.  Re-execute
    # every queue so the conditioning chain can never ride a stale cached
    # bundle across runs.
    NOT_IDEMPOTENT = True
    """One-stop film composer: whole-film prompt + model selection + shot
    collection + the empty-AV template, merged into a single node.

    Everything downstream (分段引导 / 分段采样 / 二跑分段精修 / T8 contract
    nodes / AV 解码) pulls from this node's outputs; the template output also
    removes the cycle-breaker node from T8-style primitive chains.  The older
    LKH3Settings / LKH3FilmPrompt / LKH3Shots / LKH3AVTemplate nodes stay
    registered for existing workflows.
    """

    @classmethod
    def define_schema(cls):
        schema_inputs = [
            io.String.Input(
                "film_prompt",
                multiline=True,
                dynamic_prompts=True,
                default="",
                tooltip="Whole-film content prepended to every shot's prompt (subject definitions, style blocks, <Picture n> tags). Leave empty to append nothing.",
            ),
            io.Combo.Input(
                "clip_name",
                options=folder_paths.get_filename_list("text_encoders"),
                default=_default_model(folder_paths.get_filename_list("text_encoders"), DEFAULT_CLIP),
            ),
            io.Combo.Input(
                "video_vae_name",
                options=folder_paths.get_filename_list("vae"),
                default=_default_model(folder_paths.get_filename_list("vae"), DEFAULT_VIDEO_VAE),
            ),
            io.Combo.Input(
                "audio_vae_name",
                options=folder_paths.get_filename_list("vae"),
                default=_default_model(folder_paths.get_filename_list("vae"), DEFAULT_AUDIO_VAE),
            ),
            io.Combo.Input("aspect", options=list(ASPECTS), default="adaptive"),
            io.Float.Input("megapixels", default=0.5, min=0.05, max=2.0, step=0.05, round=0.05,
                tooltip="Canvas megapixels: lower is faster and saves VRAM (H3 tokens scale linearly with pixels, and low MP stays away from the window cap)."
                    + " For drafts use 0.05-0.1; once satisfied, raise the MP and rerun to render the final film (an MP change = a new film_identity = a whole-film resample, which is expected)."
                    + " Below 0.05 the returns diminish: the fixed cost of temporal/audio tokens starts to dominate."),
            io.Combo.Input(
                "ref_image_size",
                options=["match", "1.2x", "1.5x", "2x", "max"],
                default="match",
            ),
            io.Combo.Input(
                "audio_mode",
                options=["lock_source", "reference_only", "native"],
                default="lock_source",
            ),
            io.Boolean.Input(
                "latent_continue",
                default=True,
                tooltip="Carry the previous shot's latent tail into the next shot.",
            ),
            io.Int.Input(
                "range_start", default=1, min=1, max=256, step=1,
                tooltip="First shot to run (1-based, in connection order: shots expand along the chain in sequence).",
            ),
            io.Int.Input(
                "range_end", default=1, min=1, max=256, step=1,
                tooltip="Last shot to run (inclusive). Automatically clamped to the actual shot count.",
            ),

            io.Combo.Input(
                "carry_source",
                options=["anchor (anchor store: only edited shots resample)", "chained (cascade: edited shot resamples all later shots)"],
                default="anchor (anchor store: only edited shots resample)",
                tooltip="For daily workflows pick anchor: set range to a single-shot rerun for whichever shot you edit; later whole-film runs only backfill the edited shots and everything else hits the cache in seconds"
                        " (the first whole-film run backfills each edited shot once to converge the cache key, with content identical to the single-shot result)."
                        " chained: each shot continues from the previous shot's output this run — editing any shot cascades a resample of every shot after it (best when restarting the whole film from scratch)."
                        " The cost of anchor: there is effectively a cut point between the edited shot and the next one (motion may not connect)."
                        " To rebuild anchors: delete the seg*_anchor.safetensors files in the project bundle.",
            ),
            io.Boolean.Input(
                "sharpness_anchor",
                default=True,
                tooltip="Sharpness anchor (prevents per-shot softening; recommended on): each shot decodes the previous shot's last frame as an extra reference image; available in both anchor and chained continuation modes."
                        " Toggling this switch = the whole shot cache is regenerated and resampled once.",
            ),
            io.Boolean.Input(
                "voice_anchor",
                default=True,
                tooltip="Voice anchor (the audio counterpart of the sharpness anchor): each shot decodes the loudest window of the previous shot's audio into an extra reference audio (a voice identity sample) to suppress timbre/tone drift between a rerolled take and the shots that continue after it."
                        " Shots whose references already hold 3 audios yield automatically (the audio is dropped with a warning)."
                        " Toggling this switch = the whole shot cache is regenerated and resampled once.",
            ),
            io.Boolean.Input(
                "audio_seam_heal",
                default=True,
                tooltip="Exit-audio heal (fixes the intonation/tone seam after single-shot reruns): for edited shots re-sampled via an exit cache hit, it pins the video and resamples the audio —"
                        " the audio head continues from the new upstream and the tail is pinned back to the anchor by a silence gate, so the seam no longer propagates downstream; when the tail window carries speech (non-silent), the seam defers to the next shot"
                        " and heals shot by shot, converging at a silent tail window / a short shot (duration ≲2.4s, under 73 frames after grid alignment) / a muted shot / a lock-audio shot / the film's end."
                        " Each heal = one full sampling pass for that shot (the video stays pinned, but the model still runs a full forward) + one extra refine pass on that shot in the second pass."
                        " Toggling this switch does not regenerate the cache. Set LK_AUDIO_HEAL=off to disable it entirely.",
            ),
        ]
        # v3 起：散点/组的接入统一走 分镜序列（链式串联），原 分镜 1-8 口
        # 已移除。旧工作流请改用各节点的 分镜序列 输出串接后接入此口。
        schema_inputs.append(io.Custom("LK_H3_SHOT_GROUP").Input(
            "shot_group_chain",
            display_name="Shot Sequence",
            optional=True,
            tooltip="Shot sequence: connect the 'shot sequence' output of Shot Groups / standalone Shot nodes / the Shot Matrix (multiple nodes chained end to end). Order = shots expand along the chain in sequence; no limit on the shot count.",
        ))

        return io.Schema(
            node_id="LKH3Composer",
            display_name="MiniMaxH3 Composer (LK)",
            category=NODE_CATEGORY,
            description=(
                "One-stop long-video composer: whole-film prompt, model selection, "
                "shot collection, and the empty-AV template in one node.  Feed its "
                "outputs to the samplers / Segment Guider / second-pass refine / AV decode."
            ),
            inputs=schema_inputs,
            outputs=[
                io.Custom(SEGMENT_TYPE).Output(
                    display_name="Segment Plan",
                    tooltip="Segment plan — connects to the segment-plan input of Segment Guider / second-pass refine / learned upscale.",
                ),
                io.Latent.Output(
                    "av_template", display_name="Empty AV template",
                    tooltip="Whole-film empty AV template (with lk_layout) — connects to the dual-clock sampler / T8 contract av_latent and to SamplerCustomAdvanced's latent_image.",
                ),
                # Appended LAST so pre-bundle canvases keep every bare wire on
                # its original slot - the bundle is purely additive.
                io.Custom(RUNTIME_TYPE).Output(
                    "runtime", display_name="Decode Settings",
                    tooltip="CLIP + video VAE + audio VAE bundle — one wire into the decode-settings input of this pack's Segment Guider / second-pass refine / learned upscale / AV decode.",
                ),
            ],
        )

    @classmethod
    def execute(cls, film_prompt, clip_name, video_vae_name, audio_vae_name,
                aspect, megapixels, ref_image_size, audio_mode,
                latent_continue=True, range_start=1, range_end=1,
                shot_group_chain=None,
                carry_source="anchor (anchor store: only edited shots resample)", sharpness_anchor=True,
                voice_anchor=True, audio_seam_heal=True):
        # Loaders cache by name — the same objects the samplers would load.
        clip = nodes.CLIPLoader().load_clip(clip_name, "minimax")[0] if clip_name else None
        video_vae = nodes.VAELoader().load_vae(video_vae_name)[0] if video_vae_name else None
        audio_vae = nodes.VAELoader().load_vae(audio_vae_name)[0] if audio_vae_name else None
        # 分镜序列展平：链值本身就是有序 shot dict 列表（前序分镜 + 各组
        # 依序累积），即全片顺序；参考上下文补全在此之后执行。
        # is_input_list 下 shot_group_chain 是"链的列表"（每条连线一个有序
        # shot dict 列表）；多分支全部展平，连线顺序即片内顺序。兼容单连线
        # 旧形态（list of shot dicts）。
        chain_shots = []
        if shot_group_chain is not None:
            if not isinstance(shot_group_chain, list):
                raise ValueError("The shot sequence input must be the SHOT SEQUENCE output of a shot group / standalone shot node.")
            if any(isinstance(item, list) for item in shot_group_chain):
                for chain in shot_group_chain:
                    if isinstance(chain, list):
                        chain_shots.extend(s for s in chain if isinstance(s, dict))
            else:
                chain_shots = [shot for shot in shot_group_chain if isinstance(shot, dict)]
        shots = [shot for shot in chain_shots if isinstance(shot, dict)]
        fill_inherited_refs(shots)
        if shots:
            logging.info("[LKH3] shot sequence: %d shots in the film", len(shots))
        plan = build_plan_from_shot_nodes(
            settings={"clip_name": clip_name, "video_vae_name": video_vae_name,
                      "audio_vae_name": audio_vae_name},
            film_settings={"film_prompt": film_prompt, "aspect": aspect,
                           "megapixels": megapixels, "ref_image_size": ref_image_size,
                           "audio_mode": audio_mode},
            shots=shots, latent_continue=latent_continue,
            carry_source=carry_source,
            range_start=range_start, range_end=range_end,
            clip=clip, video_vae=video_vae, audio_vae=audio_vae,
            max_segments=max(MAX_SEGMENTS, len(shots)),
        )
        # 锐度锚 = 片级开关随 plan 下行（一跑执行器从 plan 读取）。键名保持
        # sharpness_anchor——存量缓存条目按同名键比对，不受控件搬家影响。
        plan["sharpness_anchor"] = bool(sharpness_anchor)
        # 声音锚 / 出口音频治愈 = 同款片级开关（执行器从 plan 读取；前者进
        # 缓存键规格，后者不进——只重采音频不改配方语义）。
        plan["voice_anchor"] = bool(voice_anchor)
        plan["audio_seam_heal"] = bool(audio_seam_heal)
        # 项目束 = 纯逐镜性能缓存，**全自动**（2026-11-18 用户拍板）：恒在
        # output/LK_H3_projects/ 下按片身份（film_key）开**子束**——多部片
        # 各占一个文件夹，互不串缓存；束内容全部可再生，sweep 按阈值整束
        # 清理（活动束豁免）。手动路径已移除：手动/自动两套物理缓存来回切
        # = 静默换账本，是缓存 miss 谜团的头号来源（当日实测事故）。换盘/
        # 共享缓存走环境变量 LK_BUNDLE_ROOT（不进 UI）。身份刻意不含逐镜
        # 内容——改某一镜的提示词不变更束，只有结构变更（模型/画布/镜数）
        # 才换束。LK_SEGMENT_CACHE=0 = 完全关闭（不建目录、不读写缓存）。
        plan["bundle_dir"] = plan["film_key"] = None
        plan["cache_enabled"] = False
        if os.environ.get("LK_SEGMENT_CACHE", "1") != "0":
            identity = gh_bundle.film_identity(
                clip_name=clip_name, video_vae_name=video_vae_name,
                audio_vae_name=audio_vae_name,
                width=plan["width"], height=plan["height"],
                segment_count=len(plan["segments"]),
            )
            # 束根走单一事实源（bundle._default_bundle_root：LK_BUNDLE_ROOT
            # 逃生舱 or output 默认根）——resolve_bundle 的包含检查盯同一根，
            # 环境变量重定位才不会自断缓存（2026-12-04 深审修复）。
            bundle_root = gh_bundle._default_bundle_root()
            resolved = gh_bundle.resolve_bundle(
                os.path.join(bundle_root, gh_bundle.canonical_hash(identity)[:8]),
                identity,
            )
            if resolved is not None:
                # 参考媒体只算内容 hash（喂缓存键），不落盘副本。
                plan["media_hashes"] = gh_bundle.shot_media_digests(shots)
                plan["bundle_dir"] = resolved["dir"]
                plan["film_key"] = resolved["film_key"]
                plan["cache_enabled"] = True
        start = int(plan["range"]["start"]) - 1
        end = int(plan["range"]["end"]) - 1
        template = build_empty_plan_latent(plan, start, end)
        # 分段计划携带逐镜窗口布局——学习型放大的分镜对齐前向与逐镜缓存
        # 从这根线上读取（与 SCA 的 av_latent 输出互为备份：SCA 只传 samples
        # 张量，布局元数据会丢）。
        plan["lk_layout"] = template.get("lk_layout")
        runtime = {"clip": clip, "video_vae": video_vae, "audio_vae": audio_vae}
        # The bundle feeds THIS pack's nodes (one wire per consumer).  Order
        # MUST mirror the outputs list: segments, template, runtime.
        return io.NodeOutput(plan, template, runtime)


_REHASH_MODES = {
    "Reroll (new take every run)": 2,
    "Freeze current take": 1,
    "Original take (revert)": 0,
}
# 存量画布兼容（2026-12-04 combo 值英文化）：旧中文 widgets_values 不进
# options 列表显示，但解析时照常识别——老画布零失效。
_REHASH_MODES_LEGACY = {
    "抽卡（每轮自动新 take）": 2,
    "定格当前 take": 1,
    "初稿（回到原版）": 0,
}


class MiniMaxH3ShotRehashGH(io.ComfyNode):
    """单镜抽卡：对分镜序列中的一批镜（镜号表，单个与区间混合）做 take 级
    重掷，其余镜缓存不动。

    Three modes (the user never manages numbers):
    * Reroll -- every run produces a fresh take (take counter lives in the
      project bundle ledger across runs);
    * Freeze current take -- pin the latest rerolled take (cache hits; the
      film replays identically for as many runs as you like);
    * Original take -- revert to the initial version.
    Default = freeze (2026-11-22 foolproofing decision): a leftover rerun
    shot list costs nothing and changes nothing in the default mode; reroll
    must be chosen explicitly (the frontend keeps an activation badge on
    screen).
    与镜头提示词/时长的修改正交（可同时生效）；可链式叠加多个本节点对多个
    镜各自抽卡。全局种子请保持 fixed——本节点与全局种子是两套互不干扰的机制。"""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3ShotRehash",
            display_name="MiniMaxH3 Shot Reroll (LK)",
            category=NODE_CATEGORY,
            description=(
                "Per-shot take reroll for the LK long-video pipeline: pick a shot, "
                "gacha new takes automatically, freeze the one you like, or revert "
                "to the original. Everything else stays cache-hit. Chain it upstream "
                "of BOTH the draft arm and the refine arm — if only the draft arm "
                "sees it, the refine arm's review decode falls back to the whole film."
            ),
            inputs=[
                io.Custom(SEGMENT_TYPE).Input(
                    "segments",
                    display_name="Segment Plan",
                    tooltip="Connects to the segment-plan output of the Composer (or an upstream shot-reroll node).",
                ),
                io.String.Input(
                    "shot_selection",
                    default="",
                    display_name="Rerun shot list",
                    tooltip="Controls which shots rerun this round: mixes of singles and ranges are supported, e.g. 7,12,14-20 (ASCII/CJK commas or semicolons, hyphens/en-dashes/tildes, and full-width digits all work)."
                    " Selected shots are handled uniformly by the mode below; different shots needing different modes = chain another of this node."
                    " Shot numbers = the expanded order along the chain (also applies to shots expanded from Shot Groups / standalone Shot nodes)."
                    " Empty = no rerun this round (all other shots hit cache); invalid/out-of-range numbers are silently ignored. The draft review node automatically decodes the shots listed here.",
                ),
                io.Combo.Input(
                    "mode",
                    options=list(_REHASH_MODES),
                    # 默认 Freeze（2026-11-22 用户拍板防呆）：残留镜号表不再每轮
                    # 烧算力/静默改内容——Reroll 成为显式选择。旧中文值由
                    # _REHASH_MODES_LEGACY 兼容解析（mode 不进 spec，翻默认零
                    # 缓存换代）；现役画布已保存的 widgets_values 优先于此默认，
                    # 需手动切一次定格并保存。
                    default="Freeze current take",
                    tooltip="Reroll = each run automatically rolls a new take (shots in the list are resampled every round — select explicitly only for review iterations);"
                            " freeze current = lock the most recently rolled take (default safe mode: leftover lists are all cache hits); original take = go back to the initial version.",
                ),
            ],
            outputs=[
                io.Custom(SEGMENT_TYPE).Output(
                    display_name="Segment Plan",
                    tooltip="Segment plan with rerolls applied — connect to Segment Guider / second-pass refine, or chain another shot-reroll node.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # NaN ≠ NaN（且每次调用产生新对象）→ ComfyUI 每队列都判定本节点
        # 「已变化」→ 跨队列必重执行。真实机理（对抗复审 #7 修正）：本节点
        # 重执行使其输出 plan 每队列新对象 → 签名传染强制下游整链（一跑/
        # 放大/二跑/解码）每队列换键重跑——未变镜由项目束缓存兜底命中，
        # 抽卡的 take 推进与审片解码因此每轮都真实发生。
        return float("nan")

    @classmethod
    def execute(cls, segments, shot_selection, mode):
        if not isinstance(segments, dict) or not segments.get("segments"):
            raise ValueError("Shot Rehash needs the SEGMENT PLAN input wired from a Composer node (or an upstream Shot Rehash node).")
        count = len(segments.get("segments") or [])
        # 静默语义（用户定案）：留空/数字错误/越界统统静默处理——迭代队列
        # 绝不让重跑表格式掀翻；本节点不重跑 = 纯直通，其余镜照常命中。
        shots = _parse_shot_selection(shot_selection, count, strict=False)
        if not shots:
            logging.info("[LKH3] rehash shot list empty or all invalid — no rehash this run (all other shots cache-hit)")
            # 空表 = 非抽卡轮：复位与下方显式盖章同规（R1-A P3-5）——直通对象
            # 若带外来 heal_defer/rehash_resolved 残留，会被本轮静默继承。
            out = dict(segments)
            out.pop("rehash_resolved", None)
            out["heal_defer"] = False
            return io.NodeOutput(out)
        plan = dict(segments)
        # 本轮 range 外的镜号：条目写入但休眠（本轮不执行该镜）——扩 起始/结束
        # 镜头 或整片跑时兑现；静默告警提示，绝不报错（迭代队列容忍度定案）。
        _run_range = plan.get("range") or {}
        _rs = int(_run_range.get("start") or 1)
        _re = int(_run_range.get("end") or count)
        _outside = [n for n in shots if not (_rs <= n <= _re)]
        if _outside:
            logging.warning(
                "[LKH3] rehash shot list: shot %s is outside this run's range (shots %s-%s) — no effect this run"
                "(takes effect when the start/end shot range is widened or on a whole-film run)", _outside, _rs, _re,
            )
        rmap = dict(plan.get("rehash_map") or {})
        # 防呆（R1 深审）：残留/手改的 mode 串（如未来改标签后的旧画布）直接
        # 下标会掀翻迭代队列——回落「Freeze current take」（新默认档，零成本
        # 零惊变）并告警。旧中文值走 _REHASH_MODES_LEGACY（存量画布零失效）。
        mode_val = _REHASH_MODES.get(mode)
        if mode_val is None:
            mode_val = _REHASH_MODES_LEGACY.get(mode)
        if mode_val is None:
            logging.warning("[LKH3] unknown rehash mode %r — falling back to Freeze current take", mode)
            mode_val = 1
        for shot_i in shots:
            rmap[str(shot_i)] = mode_val
        plan["rehash_map"] = rmap
        # 抽卡轮顺延音频治愈（2026-11-23 用户拍板候选1）：抽卡迭代审的是内容，
        # 接缝音频是次要诉求——本轮下游零成本（承接路由服务旧内容+单边界硬切），
        # 治愈被压制（下游不逐镜音频重采）。锁版轮（表清空/定格/初稿）不盖章 →
        # 治愈恢复，承接+治愈一轮收敛全片无缝。
        if mode_val == 2:
            plan["heal_defer"] = True
        else:
            # 显式复位（R1 深审 F4）：盖章必须是【本节点输出的完整事实】而非
            # 「只在抽卡时补写」——外来 plan / 手改 JSON 残留的 heal_defer=True
            # 会被锁版轮静默继承，治愈永久压制。写 False 而非 pop：runner 只读
            # 真值，两种写法等价，显式 False 让审计一目了然。
            plan["heal_defer"] = False
        plan.pop("rehash_resolved", None)  # 新模式进来 → 采样器需重新解析
        logging.info("[LKH3] shot rehash: shots %s mode=%s", shots, mode)
        return io.NodeOutput(plan)


class MiniMaxH3ShotGH(io.ComfyNode):
    """One shot of the long video: duration, prompt, reference media and
    per-shot LoRA rows (managed by the panel through ``shot_json``).
    Output chains through the 分镜序列 wire into the composer.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3Shot",
            display_name="MiniMaxH3 Shot (LK)",
            category=NODE_CATEGORY,
            description="One long-video shot. Media arrives through the link sockets; LoRA rows are managed by the panel.",
            inputs=[
                io.Int.Input(
                    "duration", default=5, min=1, max=15, step=1,
                    tooltip="Shot length in seconds (snapped to the model's frame grid).",
                ),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, default=""),
                io.Image.Input("first_frame", optional=True, tooltip="Optional first frame."),
                io.Image.Input("last_frame", optional=True, tooltip="Optional last frame."),
                io.Image.Input("ref_image_1", optional=True),
                io.Image.Input("ref_image_2", optional=True),
                io.Image.Input("ref_image_3", optional=True),
                io.Image.Input("ref_image_4", optional=True),
                io.Image.Input("ref_image_5", optional=True),
                io.Image.Input("ref_image_6", optional=True),
                io.Video.Input("ref_video_1", optional=True),
                io.Video.Input("ref_video_2", optional=True),
                io.Audio.Input("ref_audio_1", optional=True),
                io.Audio.Input("ref_audio_2", optional=True),
                io.Audio.Input("ref_audio_3", optional=True),
                io.String.Input(
                    "shot_json", default="", optional=True, extra_dict={"hidden": True},
                    tooltip="Per-shot LoRA rows (managed by the panel)",
                ),
                # Appended LAST so legacy canvases keep every socket on its
                # original index - the chain input is purely additive.
                io.Custom("LK_H3_SHOT_GROUP").Input(
                    "group_in", optional=True,
                    display_name="Shot Sequence",
                    tooltip="Connects to the 'shot sequence' output of the previous Shot or Shot Group — this shot is appended to the end of the sequence.",
                ),
            ],
            outputs=[
                io.Custom("LK_H3_SHOT_GROUP").Output(
                    display_name="Shot Sequence",
                    tooltip="The shot sequence ending with this shot. Connect to the previous shot/group's shot sequence, or to the Composer's shot sequence input.",
                ),
            ],
        )

    @classmethod
    def execute(cls, duration, prompt, first_frame=None, last_frame=None,
                ref_image_1=None, ref_image_2=None, ref_image_3=None,
                ref_image_4=None, ref_image_5=None, ref_image_6=None,
                ref_video_1=None, ref_video_2=None,
                ref_audio_1=None, ref_audio_2=None, ref_audio_3=None,
                shot_json="", group_in=None):
        if group_in is not None and not isinstance(group_in, list):
            raise ValueError("The shot sequence input must be a shot chain (connect the SHOT SEQUENCE output of an upstream Shot / Shot Group node).")
        loras = []
        audio_mode = ""
        try:
            parsed = json.loads(shot_json) if isinstance(shot_json, str) and shot_json.strip() else {}
            if isinstance(parsed, dict):
                loras = parsed.get("loras") or []
                shot_audio = str(parsed.get("audio_mode") or "").strip().lower()
                if shot_audio in ("lock_source", "reference_only", "native"):
                    audio_mode = shot_audio
        except (TypeError, ValueError):
            pass
        images = [t for t in (ref_image_1, ref_image_2, ref_image_3,
                              ref_image_4, ref_image_5, ref_image_6) if t is not None]
        videos = [t for t in (ref_video_1, ref_video_2) if t is not None]
        audios = [t for t in (ref_audio_1, ref_audio_2, ref_audio_3) if t is not None]
        shot_dict = {
            "duration": duration,
            "prompt": prompt or "",
            "first_frame": first_frame,
            "last_frame": last_frame,
            "images": images,
            "videos": videos,
            "audios": audios,
            "loras": loras,
            "audio_mode": audio_mode,
        }
        # 组链输出：上游链 + 本镜（散点直插组链；无上游时为单镜 1 元素链）。
        chain = [item for item in (group_in or []) if isinstance(item, dict)]
        chain.append(shot_dict)
        return io.NodeOutput(chain)


GROUP_MAX_SHOTS = 3
MAX_SHOT_LORAS = 4


def _load_video_by_name(name, source="分镜组", label=""):
    """按 input 目录文件名加载 V3 Video 对象（分镜组/矩阵分镜台上传通道）。

    VideoFromFile 惰性打开、构造期不校验文件存在性——缺失文件必须在这里
    预检拦截，否则 dangling 对象带病进链（原「加载失败（跳过）」日志分支
    因此永不触发）。存在但损坏的文件构造期无法发现，由消费端
    _load_video_object 兜底告警。"""
    if not name or name == "(none)":
        return None
    path = _guard_media_file_path(name)
    if path is None:
        logging.warning("[LKH3] %s: %s reference video %s missing or outside the managed root (skipped)", source, label, name)
        return None
    try:
        return VideoFromFile(path)
    except Exception as exc:
        logging.warning("[LKH3] %s: %s reference video %s failed to load (skipped): %s", source, label, name, exc)
        return None


def _safe_media_load(loader, kind, label, name):
    """单媒体槽位容错：加载失败只跳过该槽位并按行归属告警，不炸节点。

    矩阵分镜台与分镜组共用；视频走 _load_video_by_name（自带存在性预检
    与告警，不会抛到这里）。KeyboardInterrupt/SystemExit 等 BaseException
    不拦；MemoryError/OOM 归入跳过——单文件失败不该炸整片。"""
    try:
        return loader(name)
    except Exception as exc:
        logging.warning("[LKH3] %s %s “%s” failed to load (skipped): %s", label, kind, name, exc)
        return None


def fill_inherited_refs(shots) -> None:
    """Composer 展平后的参考上下文补全（原地修改）。

    组节点只能看到组链里的上游——组链之前的散点分镜对它是不可见的，所以
    「继承」标记为空参考的第一组镜头会在这里兜底：从展平序里最近的已声明
    镜（含散点）填入参考。散点分镜不带 refs_source 标记，永不被填充
    （散点语义 = 接了才算）。填充后的镜自身成为新的上下文，后续继承镜
    依次取到同一套参考。"""
    context = None
    for shot in shots:
        if not isinstance(shot, dict):
            continue
        if shot.get("images") or shot.get("videos") or shot.get("audios"):
            context = shot
            continue
        if shot.get("refs_source") == "inherit" and context is not None:
            shot["images"] = list(context.get("images") or [])
            shot["videos"] = list(context.get("videos") or [])
            shot["audios"] = list(context.get("audios") or [])
            context = shot


def _group_pool_values(pool):
    """Flatten one Autogrow pool dict into an ordered list of non-None values
    (slot ordinal order)."""
    values = []
    if isinstance(pool, dict):
        for key in sorted(pool, key=lambda k: int(k.rsplit("_", 1)[-1])
                          if k.rsplit("_", 1)[-1].isdigit() else 0):
            if pool.get(key) is not None:
                values.append(pool[key])
    return values


class MiniMaxH3ShotGroupGH(io.ComfyNode):
    """分镜组：一个节点收纳 ≤3 个分镜，链式串联定顺序。

    分镜1（主分镜）保留全套参考 socket；分镜2/3 在面板卡片内编辑（提示词/
    时长/音频模式/LoRA），参考默认「继承主分镜」，需要不同的参考时
    用卡片里的 ＋图片/＋视频/＋音频/＋首帧/＋尾帧 按钮上传（卡片按钮
    驱动，无参考连线）。输出 = 上游链 + 本组活动分镜（prompt 非空或有媒体
    才算活动；参考媒体全部加载失败的行同样按参与门消失），接到 Composer
    的「分镜序列」口；多节点首尾相接即完整片顺序。矩阵分镜台对同类行
    （加载失败）则保留原位为空镜以保束稳定——两节点口径差异见各自 docstring。
    """

    @classmethod
    def define_schema(cls):
        inputs = [
            io.Custom("LK_H3_SHOT_GROUP").Input(
                "group_in", optional=True, display_name="Shot Sequence",
                tooltip="Connects to the previous Shot Group's output (multiple groups chained end to end). The group chain carries order and reference context: each shot's 'references' switch defaults to 'inherit' — with no wiring/uploads of its own it automatically takes the nearest references declared along the chain; parameters such as prompt/LoRA/audio mode/first and last frames never cross groups.",
            ),
            io.String.Input(
                "group_json", default="", optional=True, extra_dict={"hidden": True},
                tooltip="Per-shot group state (managed by the panel)",
            ),
        ]
        return io.Schema(
            node_id="LKH3ShotGroup",
            display_name="MiniMaxH3 Shot Group (LK)",
            category=NODE_CATEGORY,
            description=(
                "One shot group: up to 3 shots in one node, all reference media "
                "uploaded via card buttons (card-button driven — no reference "
                "lines).  Each shot can follow the upstream chain's context (default) or set its "
                "own uploads.  Chain groups through group_in/group_out; connect "
                "the last group to the composer's shot sequence input."
            ),
            inputs=inputs,
            outputs=[
                io.Custom("LK_H3_SHOT_GROUP").Output(
                    display_name="Shot Sequence",
                    tooltip="The shot sequence made of this group's active shots + the upstream chain. Connect to the previous shot/group's shot sequence, or to the Composer's shot sequence input.",
                ),
            ],
        )

    @classmethod
    def execute(cls, group_in=None, group_json=""):
        if group_in is not None and not isinstance(group_in, list):
            raise ValueError("The shot sequence input must be a shot chain (connect the SHOT SEQUENCE output of an upstream Shot / Shot Group node).")

        # 面板状态：三行（缺行用默认值容错，风格同 LKH3Shot 的解析）。弹出镜
        # 的参考媒体是卡片按钮上传的文件名（卡片按钮驱动）。
        rows = []
        try:
            parsed = json.loads(group_json) if isinstance(group_json, str) and group_json.strip() else {}
            if isinstance(parsed, dict):
                rows = parsed.get("shots") or []
            elif isinstance(parsed, list):
                rows = parsed
        except (TypeError, ValueError):
            rows = []

        def _name_list(value):
            if not isinstance(value, list):
                return []
            return [str(item).strip() for item in value if str(item or "").strip()]

        def _name_or_none(value):
            name = str(value or "").strip()
            return name or None

        states = []
        for i in range(GROUP_MAX_SHOTS):
            row = rows[i] if i < len(rows) and isinstance(rows[i], dict) else {}
            shot_audio = str(row.get("audio_mode") or "").strip().lower()
            if shot_audio not in ("lock_source", "reference_only", "native"):
                shot_audio = ""
            try:
                # 显式缺省判定（or 会把合法 0 当缺省）——0 钳到下界，与矩阵台
                # 同款；分镜组与矩阵台对 0 的产物一致（都是 MIN_DURATION）。
                duration = max(MIN_DURATION, min(MAX_DURATION, int(row.get("duration") or 5)))
            except (TypeError, ValueError, OverflowError):
                duration = 5
            states.append({
                "duration": duration,
                "prompt": str(row.get("prompt") or ""),
                "audio_mode": shot_audio,
                "loras": list(row.get("loras") or [])[:MAX_SHOT_LORAS] if isinstance(row.get("loras"), list) else [],
                "inherit_refs": bool(row.get("inherit_refs", True)),
                # enabled = 用户在面板里展开/添加过该弹出镜的痕迹标记（仅用于
                # 幽灵行告警；激活判定只看内容，见下方参与门）。
                "enabled": bool(row.get("enabled", False)),
                "images": _name_list(row.get("images")),
                "videos": _name_list(row.get("videos")),
                "audios": _name_list(row.get("audios")),
                "first_frame": _name_or_none(row.get("first_frame")),
                "last_frame": _name_or_none(row.get("last_frame")),
            })

        # 主镜参考 = 卡片按钮上传（组节点无参考连线）
        main_images, main_videos, main_audios = [], [], []
        main_first = main_last = None
        if states[0]["images"] or states[0]["videos"] or states[0]["audios"] \
                or states[0]["first_frame"] or states[0]["last_frame"]:
            main_images = [img for img in (_safe_media_load(_load_image_file, "reference image", "shot group shot 1", name)
                                           for name in states[0]["images"])
                           if img is not None]
            main_videos = [vid for vid in (_load_video_by_name(name, label="shot 1's ")
                                           for name in states[0]["videos"])
                           if vid is not None]
            main_audios = [aud for aud in (_safe_media_load(_load_audio_file, "reference audio", "shot group shot 1", name)
                                           for name in states[0]["audios"])
                           if aud is not None]
            main_first = _safe_media_load(_load_image_file, "first frame", "shot group shot 1", states[0]["first_frame"]) \
                if states[0]["first_frame"] else None
            main_last = _safe_media_load(_load_image_file, "last frame", "shot group shot 1", states[0]["last_frame"]) \
                if states[0]["last_frame"] else None

        shots_out = [item for item in (group_in or []) if isinstance(item, dict)]
        kept, skipped = [], []

        def _nearest_declared_refs():
            """组链内的参考上下文：最近一个自带参考媒体的上游组镜。
            「独立且空」的镜透明——不截断上下文流。散点分镜不在组链里，
            由 Composer 的展平补全遍历兜底（refs_source="inherit" 标记）。"""
            for shot in reversed(upstream):
                if shot.get("images") or shot.get("videos") or shot.get("audios"):
                    return (shot.get("images"), shot.get("videos"), shot.get("audios"))
            return (None, None, None)

        upstream = shots_out

        # —— 分镜1（主）：own socket > 继承上游就近声明 > 空。继承只填参考，
        #    永不激活镜头（激活只看自身内容——空主镜不凭继承出片）。——
        state1 = states[0]
        if main_images or main_videos or main_audios:
            main_refs = (main_images, main_videos, main_audios)
            main_source = "own"
        elif state1["inherit_refs"]:
            main_refs = _nearest_declared_refs()
            main_source = "inherit"
        else:
            main_refs = (None, None, None)
            main_source = "none"
        main_active = bool(state1["prompt"].strip()) or bool(
            main_images or main_videos or main_audios
        ) or main_first is not None or main_last is not None
        if main_active:
            kept.append("Shot 1")
            shots_out.append({
                "duration": state1["duration"],
                "prompt": state1["prompt"],
                "first_frame": main_first,
                "last_frame": main_last,
                "images": main_refs[0] or [],
                "videos": main_refs[1] or [],
                "audios": main_refs[2] or [],
                "loras": state1["loras"],
                "audio_mode": state1["audio_mode"],
                "refs_source": main_source,
            })
        else:
            skipped.append("Shot 1")

        # —— 分镜2/3：参考来源 own上传 > 继承主镜解析结果（主镜未参与时退
        #    到就近上游声明）> 空。首尾帧不参与继承——逐镜锚定，不是参考。——
        for n in (2, 3):
            state = states[n - 1]
            # 弹出镜参与门（2026-11-20 幽灵行根治）：有内容才参与——prompt /
            # 参考媒体 / 独立首尾帧任一存在。enabled 曾经单独激活（展开过的
            # 行置 True 且 UI 无法反向清除），内容清空后残留 → 空镜进序列
            # （浪费采样 + film_key 随镜数漂移换束 + 接力缺条目被拦），故
            # enabled 不再单独激活；幽灵行（enabled 且无内容）告警跳过。
            has_content = (bool(state["prompt"].strip()) or state["images"]
                           or state["videos"] or state["audios"]
                           or state["first_frame"] or state["last_frame"])
            gated = has_content
            if state["enabled"] and not has_content:
                logging.warning(
                    "[LKH3] shot group: empty shot %d skipped (expanded but no prompt/media filled in —"
                    "empty shots are no longer generated). To generate it, fill in a prompt or reference media.", n
                )
            if not gated:
                skipped.append(f"Shot {n}")
                continue

            # 加载弹出镜自己上传的参考（继承模式下为空列表，不产生 IO）。
            loaded_images = [img for img in (_safe_media_load(_load_image_file, "reference image", f"shot group shot {n}", name)
                                             for name in state["images"])
                             if img is not None]
            loaded_videos = [vid for vid in (_load_video_by_name(name, label=f"分镜{n} 的")
                                             for name in state["videos"])
                             if vid is not None]
            loaded_audios = [aud for aud in (_safe_media_load(_load_audio_file, "reference audio", f"shot group shot {n}", name)
                                             for name in state["audios"])
                             if aud is not None]
            loaded_first = _safe_media_load(_load_image_file, "first frame", f"shot group shot {n}", state["first_frame"]) \
                if state["first_frame"] else None
            loaded_last = _safe_media_load(_load_image_file, "last frame", f"shot group shot {n}", state["last_frame"]) \
                if state["last_frame"] else None
            # 参考继承判定只看图/视频/音频——首尾帧是锚定件不参与继承
            # （tooltip 口径），只传了首帧的分镜 2/3 仍应继承主镜参考。
            has_own = bool(loaded_images or loaded_videos or loaded_audios)

            if has_own:
                images, videos, audios = loaded_images, loaded_videos, loaded_audios
                refs_source = "own"
            elif state["inherit_refs"] and main_active:
                # 主镜已参与 → 继承主镜解析结果（同一对象即可：refs/ 按
                # 内容去重，connected 通道共享张量）。
                images, videos, audios = main_refs
                refs_source = "inherit"
            elif state["inherit_refs"]:
                images, videos, audios = _nearest_declared_refs()
                refs_source = "inherit"
            else:
                images, videos, audios = ([], [], [])
                refs_source = "none"
            active = bool(state["prompt"].strip()) or images or videos or audios \
                or loaded_first is not None or loaded_last is not None
            label = f"分镜{n}"
            if not active:
                skipped.append(label)
                continue
            kept.append(label)
            shots_out.append({
                "duration": state["duration"],
                "prompt": state["prompt"],
                "first_frame": loaded_first,
                "last_frame": loaded_last,
                "images": images or [],
                "videos": videos or [],
                "audios": audios or [],
                "loras": state["loras"],
                "audio_mode": state["audio_mode"],
                "refs_source": refs_source,
            })
        if skipped:
            logging.info("[LKH3] shot group: skipping %s (empty, or all reference media failed to load)",
                         "、".join(skipped))
        if kept or shots_out:
            logging.info(
                "[LKH3] shot group active %s%s",
                "、".join(kept) or "(none)",
                f"（含上游 {len(shots_out) - len(kept)} 镜）" if len(shots_out) > len(kept) else "",
            )
        return io.NodeOutput(shots_out)


class MiniMaxH3ShotMatrixGH(io.ComfyNode):
    """矩阵分镜台：整片分镜收纳在一个节点里，前端网格 tile + 弹窗编辑。

    逐镜状态经隐藏 ``matrix_json`` widget 序列化（面板双镜像 properties +
    widget，分镜组面板同款基建），行数无上限。参考媒体走文件名通道（卡片
    按钮上传，分镜组同款语义），队列时按名加载——单个文件缺失只跳过该
    槽位并告警，不炸节点（行归属写进日志）。

    参考继承 = 「跟随就近」（逐行显式开启；字段缺失 = 关闭——旧画布升级
    零重采，新行由面板默认写入）：本镜未上传参考时，自动沿用链上最近一个
    声明了参考的镜（含上游分镜组/散点链）。静音行的声明保留——其原参考
    仍供下游继承，静音对继承下游零级联；stub 本身零参考。

    静音 = 软删除：行保持原位（位置喂 media_hashes 按位查表与 seed 偏移；
    且 film_identity 含 segment_count，束目录不换），内容坍缩成统一的
    1 秒空镜 stub——本轮其余镜缓存全不动；其下游在下轮按新 stub 世代收敛
    重采一次（锚点 2026-11-22 起最新写入获胜，与编辑收敛同款语义），
    恢复时原字段原样回来。
    硬删除才会动位置：segment_count 变化 → film_key 变化 → 整片搬到新束、
    全部镜重采。无内容的行透明（分镜组同款参与门），静音与否都不占
    时间轴槽位。与分镜组的口径分叉：本台「有内容但媒体全部加载失败」的
    行保持原位为空镜（segment_count/film_key 不漂移，缓存最优）；分镜组
    同类行按参与门消失。

    「文档导入」输入（doc_bind）仅作绑定声明——供文档导入分镜面板在
    「导入写入」时沿线定位本台，队列时忽略；分镜仍只来自面板 matrix_json。
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3ShotMatrix",
            display_name="MiniMaxH3 Shot Matrix (LK)",
            category=NODE_CATEGORY,
            description=(
                "Whole-film shot matrix in one node: grid tiles + popup editor "
                "on the panel.  Mute = soft delete (1s empty stub keeps the "
                "shot's position and the film's bundle — cache-safe and "
                "reversible); hard delete changes the film identity "
                "(segment_count) and re-samples the WHOLE film into a new "
                "bundle."
            ),
            inputs=[
                io.Custom("LK_H3_SHOT_GROUP").Input(
                    "group_in", optional=True,
                    display_name="Shot Sequence",
                    tooltip="Connects to the 'shot sequence' output of the previous Shot / Shot Group / Shot Matrix — this matrix's shots are appended to the end of the sequence.",
                ),
                io.Custom("LK_H3_DOC_BIND").Input(
                    "doc_bind", optional=True,
                    display_name="Doc import",
                    tooltip="Binding declaration: connects to the Doc Import node's 'bind shot matrix' output — its 'import write' button locates this matrix along this wire and writes the panel shots. Binding only; ignored at queue time.",
                ),
                io.String.Input(
                    "matrix_json", default="", optional=True, extra_dict={"hidden": True},
                    tooltip="Per-shot matrix state (managed by the panel)",
                ),
            ],
            outputs=[
                io.Custom("LK_H3_SHOT_GROUP").Output(
                    display_name="Shot Sequence",
                    tooltip="The shot sequence made of the upstream chain + this matrix's shots (muted shots are placeholders rendered as 1-second empty shots). Connect to the previous shot/group's shot sequence, or to the Composer's shot sequence input.",
                ),
            ],
        )

    @classmethod
    def execute(cls, group_in=None, matrix_json="", doc_bind=None):
        # doc_bind 仅是文档导入面板的绑定声明（「导入写入」按钮沿线定位本台），
        # 队列时收下即忽略——分镜内容只来自 matrix_json（面板单一事实源）。
        del doc_bind
        if group_in is not None and not isinstance(group_in, list):
            raise ValueError("The shot sequence input must be a shot chain (connect the SHOT SEQUENCE output of an upstream Shot / Shot Group / Matrix Storyboard node).")

        rows = []
        parsed = None
        try:
            parsed = json.loads(matrix_json) if isinstance(matrix_json, str) and matrix_json.strip() else {}
        except (TypeError, ValueError):
            parsed = None
        if parsed is None and isinstance(matrix_json, str) and matrix_json.strip():
            # 语法错误 / 字面 null（手改 JSON 才会出现）：与标量/对象形同款留痕。
            logging.warning("[LKH3] matrix storyboard: matrix_json failed to parse; all rows treated as transparent.")
        if isinstance(parsed, dict):
            rows = parsed.get("shots") or []
        elif isinstance(parsed, list):
            rows = parsed
        elif parsed is not None:
            # 顶层标量（手改 JSON 才会出现）：与对象形同款留痕，不静默。
            logging.warning("[LKH3] matrix storyboard: matrix_json is neither object nor array; all rows treated as transparent.")
        if rows and not isinstance(rows, list):
            # {"shots": {...}} 对象形（手改 JSON 才会出现）：静默空链最难排查，留痕。
            logging.warning("[LKH3] matrix storyboard: matrix_json shots is not an array; all rows treated as transparent.")
            rows = []

        def _name_list(value):
            if not isinstance(value, list):
                return []
            return [str(item).strip() for item in value if str(item or "").strip()]

        def _has_content(row):
            return bool(str(row.get("prompt") or "").strip()) \
                or _name_list(row.get("images")) or _name_list(row.get("videos")) \
                or _name_list(row.get("audios")) \
                or str(row.get("first_frame") or "").strip() \
                or str(row.get("last_frame") or "").strip()

        kept, skipped, muted = [], [], []
        chain = [item for item in (group_in or []) if isinstance(item, dict)]
        # 「跟随就近」声明指针：上游链先行——组/散点的 dict 已是解析后的最终
        # 参考（张量形态）；矩阵行按序更新声明。静音行的声明保留（其原参考
        # 文件名仍供下游继承——静音对继承下游零级联），但 stub 本身零参考。
        declared = None
        for up in reversed(chain):
            if up.get("images") or up.get("videos") or up.get("audios"):
                declared = {"images": list(up.get("images") or []),
                            "videos": list(up.get("videos") or []),
                            "audios": list(up.get("audios") or [])}
                break

        # 「跟随主镜」(refs_mode="main") 的主镜 = 台上首个带参考的行（含静音行
        # 保留的声明名——名字级预扫）。主镜行可能位于任意 main 行之前或之后，
        # 必须循环前定行号并**预载**其媒体（main 行自身与所有 main 跟随行共用
        # 同一批张量，只加载一次）；文件全缺失时主镜声明不成立 → main 行回落
        # 上游指针（与静音链「全缺失不擦指针」同一加载级哲学）。
        main_row_idx = None
        for _i, _row in enumerate(rows):
            if not isinstance(_row, dict):
                continue
            if _name_list(_row.get("images")) or _name_list(_row.get("videos")) \
                    or _name_list(_row.get("audios")):
                main_row_idx = _i
                break
        main_loaded = None
        if main_row_idx is not None:
            _mrow = rows[main_row_idx]
            _mlabel = f"矩阵分镜台 主镜(第{main_row_idx + 1}行)"
            main_loaded = {
                "images": [t for t in (_safe_media_load(_load_image_file, "reference image", _mlabel, name)
                                       for name in _name_list(_mrow.get("images"))) if t is not None],
                "videos": [v for v in (_load_video_by_name(name, "矩阵分镜台", f"主镜(第{main_row_idx + 1}行) 的")
                                       for name in _name_list(_mrow.get("videos"))) if v is not None],
                "audios": [a for a in (_safe_media_load(_load_audio_file, "reference audio", _mlabel, name)
                                       for name in _name_list(_mrow.get("audios"))) if a is not None],
            }
            if not (main_loaded["images"] or main_loaded["videos"] or main_loaded["audios"]):
                main_loaded = None
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                skipped.append(f"第{i + 1}行(非对象)")
                continue
            n = i + 1
            row_prompt = str(row.get("prompt") or "")
            if not _has_content(row):
                # 空行透明（分镜组同款）：静音与否都不占时间轴槽位。
                skipped.append(f"Shot {n}")
                continue

            if row.get("muted") is True:
                # 软删除 stub：duration 地板 = MIN_DURATION（钳位与 widget/
                # build_plan 同源），prompt 留空 → 继承全片提示词 = 既有
                # 「无内容的分镜为空镜」语义。均匀 stub 保证静音一万次都是
                # 同一个键。stub 自身零参考；但本行原参考文件名的「声明」
                # 保留——下游继承仍取到同一批参考，静音对继承下游零级联。
                m_images = _name_list(row.get("images"))
                m_videos = _name_list(row.get("videos"))
                m_audios = _name_list(row.get("audios"))
                if m_images or m_videos or m_audios:
                    # 先加载进局部变量，非空才接管指针——文件全缺失时必须
                    # 保持原指针（擦成 None 会让静音链上的下游继承被静默换源）。
                    # 静音行是主镜时复用预载（同一批张量，不重复加载）。
                    if i == main_row_idx and main_loaded is not None:
                        m_declared = main_loaded
                    else:
                        m_declared = {
                            "images": [t for t in (_safe_media_load(_load_image_file, "reference image",
                                                    f"矩阵分镜台 分镜{n}(静音继承源)", name)
                                                    for name in m_images) if t is not None],
                            "videos": [v for v in (_load_video_by_name(name, "矩阵分镜台",
                                                    f"分镜{n} 的") for name in m_videos) if v is not None],
                            "audios": [a for a in (_safe_media_load(_load_audio_file, "reference audio",
                                                     f"矩阵分镜台 分镜{n}(静音继承源)", name)
                                                     for name in m_audios) if a is not None],
                        }
                    if m_declared["images"] or m_declared["videos"] or m_declared["audios"]:
                        declared = m_declared
                    # 文件全部缺失：声明不成立，指针保持原位（不擦除）。
                muted.append(f"分镜{n}")
                chain.append({
                    "duration": MIN_DURATION,
                    "prompt": "",
                    "first_frame": None,
                    "last_frame": None,
                    "images": [], "videos": [], "audios": [],
                    "loras": [],
                    "audio_mode": "",
                    "muted": True,
                })
                kept.append(f"分镜{n}(静音)")
                continue

            shot_audio = str(row.get("audio_mode") or "").strip().lower()
            if shot_audio not in ("lock_source", "reference_only", "native"):
                shot_audio = ""
            loras = list(row.get("loras") or [])[:MAX_SHOT_LORAS] if isinstance(row.get("loras"), list) else []
            raw_duration = row.get("duration")
            try:
                # 显式缺省判定：0 是合法输入（钳到下界），不能被 or 当成缺省
                # （0→5 会与前端 clamp 的 0→1 分歧）。OverflowError 兜 json
                # 扩展常量 Infinity（int(float('inf')) 会炸出 except 元组）。
                duration = max(MIN_DURATION, min(MAX_DURATION,
                            5 if raw_duration in (None, "") else int(raw_duration)))
            except (TypeError, ValueError, OverflowError):
                duration = 5
            first_name = str(row.get("first_frame") or "").strip()
            last_name = str(row.get("last_frame") or "").strip()
            loaded_first = _safe_media_load(_load_image_file, "first frame", f"matrix board shot {n}", first_name) \
                if first_name else None
            loaded_last = _safe_media_load(_load_image_file, "last frame", f"matrix board shot {n}", last_name) \
                if last_name else None
            # 参考解析（2026-12-07 refs_mode 语义）：自己上传 > 跟随模式 > 空。
            # mode="prev"（跟随上一镜）= 向前找最近声明者——沿用声明指针（含
            # 上游链与静音行保留的声明），与旧「跟随就近」逐位等价；
            # mode="main"（跟随主镜）= 台上首个带参考的行（预载张量），台上
            # 无声明者回落上游指针。own 参考优先于一切模式且推进声明指针。
            # 旧画布迁移（py 兜底通道，JS onConfigure 是主通道）：refs_mode
            # 缺席/非法时按旧 inherit_refs 映射——true→prev（逐位等价），
            # 缺席/false→own。升级零重采。
            refs_mode = str(row.get("refs_mode") or "").strip().lower()
            if refs_mode not in ("main", "prev", "own"):
                refs_mode = "prev" if row.get("inherit_refs") is True else "own"
            if i == main_row_idx and main_loaded is not None:
                # 主镜行自身：复用预载张量（与 main 跟随行同对象，只加载一次）
                loaded_images = main_loaded["images"]
                loaded_videos = main_loaded["videos"]
                loaded_audios = main_loaded["audios"]
            else:
                loaded_images = [img for img in (_safe_media_load(_load_image_file, "reference image",
                                                 f"matrix board shot {n}", name)
                                                 for name in _name_list(row.get("images")))
                                 if img is not None]
                loaded_videos = [vid for vid in (_load_video_by_name(name, "矩阵分镜台", f"分镜{n} 的")
                                 for name in _name_list(row.get("videos")))
                                 if vid is not None]
                loaded_audios = [aud for aud in (_safe_media_load(_load_audio_file, "reference audio",
                                                 f"matrix board shot {n}", name)
                                                 for name in _name_list(row.get("audios")))
                                 if aud is not None]
            if loaded_images or loaded_videos or loaded_audios:
                refs_images, refs_videos, refs_audios = loaded_images, loaded_videos, loaded_audios
                refs_source = "own"
                declared = {"images": refs_images, "videos": refs_videos, "audios": refs_audios}
            elif refs_mode == "prev" and declared is not None:
                refs_images, refs_videos, refs_audios = (
                    declared["images"], declared["videos"], declared["audios"])
                refs_source = "inherit"
            elif refs_mode == "main" and main_loaded is not None:
                refs_images, refs_videos, refs_audios = (
                    main_loaded["images"], main_loaded["videos"], main_loaded["audios"])
                refs_source = "inherit"
            elif refs_mode == "main" and declared is not None:
                # 台上无声明者 → 上游链回落（prev/main 共用同一上游指针）
                refs_images, refs_videos, refs_audios = (
                    declared["images"], declared["videos"], declared["audios"])
                refs_source = "inherit"
            else:
                refs_images, refs_videos, refs_audios = [], [], []
                refs_source = "none" if refs_mode == "own" else "inherit"
            chain.append({
                "duration": duration,
                "prompt": row_prompt,
                "first_frame": loaded_first,
                "last_frame": loaded_last,
                "images": refs_images,
                "videos": refs_videos,
                "audios": refs_audios,
                "loras": loras,
                "audio_mode": shot_audio,
                "refs_source": refs_source,
            })
            kept.append(f"Shot {n}")
        if skipped:
            logging.info("[LKH3] matrix storyboard: skipping empty rows %s", ", ".join(skipped))
        if muted:
            logging.info(
                "[LKH3] matrix board: %s muted (queued as a 1-second empty shot; the original content stays in the panel and returns on unmute)",
                "、".join(muted),
            )
        if kept or chain:
            logging.info(
                "[LKH3] matrix board active %s%s",
                "、".join(kept) or "(none)",
                f"（含上游 {len(chain) - len(kept)} 镜）" if len(chain) > len(kept) else "",
            )
        return io.NodeOutput(chain)


class MiniMaxH3DocImportGH(io.ComfyNode):
    """文档导入分镜：格式性文档（md/txt/docx）→ 矩阵分镜台 rows + Composer 外壳。

    导入语义（2026-11-23 用户定案：**导入即结果**）——文档为唯一权威：
    行数 = 文档块数，prompt/时长/外壳一律以文档覆盖，台面现有行的参考
    媒体/LoRA/静音旗随导入清除（前端确认框明示）。原三态对账/主权机制
    退役（学习成本 > 收益；节点未发布无兼容包袱）。

    队列纯 passthrough（不变量：**队列永不写面板**——ComfyUI 执行结果无法
    回流 widget，导入是面板动作）。节点常驻工作流承载导入记录：

    「绑定矩阵台」输出（doc_bind）= 绑定声明线：面板在「导入写入」时沿线
    定位目标矩阵台（线是绑定语义，不是队列数据流），不连线回落目标下拉。

    解析与对账在 gh.doc_import（纯函数）；面板经路由调用，写入复用矩阵
    面板自己的收敛路径（矩阵台本体仅加可选 doc_bind 输入口，execute 忽略）。
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3DocImport",
            display_name="MiniMaxH3 Doc Import Shots (LK)",
            category=NODE_CATEGORY,
            description=(
                "Import a formatted script document (md/txt/docx) into the "
                "shot matrix: blocks -> matrix rows, shell -> Composer "
                "film_prompt.  Import is the result - the document is the "
                "single authority: row count = doc blocks; prompt/duration/"
                "shell are overwritten from the document.  clear refs = No "
                "keeps same-position rows' reference media (revised-script "
                "workflow)."
            ),
            inputs=[
                io.String.Input(
                    "import_state", default="", optional=True,
                    extra_dict={"hidden": True},
                    tooltip="Import ledger (managed by the panel)",
                ),
                io.Boolean.Input(
                    "clear_refs", default=True,
                    tooltip="Whether importing clears the reference assets of the board's existing rows (reference images/videos/audios, first/last frames, LoRAs, mute flags)."
                            " Yes (default) = everything is cleared and the board follows the document entirely; No = rows at the same index keep these assets —"
                            " no need to re-upload references when revising the same film's document. Keep 'Yes' when importing a brand-new script:"
                            " otherwise the old film's references would be misattached to the first N rows of the new film and pollute the conditioning.",
                ),
            ],
            outputs=[
                io.String.Output(
                    display_name="Whole-film prompt",
                    tooltip="Snapshot of the shell text from the most recent successful import (= the Composer's "
                            "whole-film prompt film_prompt; convert to input to connect; leaving it unconnected does not affect "
                            "imports — the panel writes the Composer directly). Empty before any import.",
                ),
                io.Custom("LK_H3_DOC_BIND").Output(
                    "doc_bind",
                    display_name="Bind shot matrix",
                    tooltip="Binding declaration: connects to the target Shot Matrix's 'doc import' input. 'Import write' locates the matrix along this"
                            " wire and writes its panel shots; when unconnected, the panel falls back to the target dropdown."
                            " Not part of the queue data flow (at queue time only the bound target id is replayed).",
                ),
            ],
        )

    @classmethod
    def execute(cls, import_state="", clear_refs=True):
        # 纯 passthrough：只回放账本里的外壳快照与绑定目标 id，绝不写任何面板
        # 状态（绑定线的目标解析发生在面板按钮按下时，不在队列里）。
        shell_text = ""
        bind_marker = ""
        try:
            ledger = json.loads(import_state) if isinstance(import_state, str) and import_state.strip() else None
        except (TypeError, ValueError):
            ledger = None
        if isinstance(ledger, dict):
            shell_text = str(ledger.get("baseline_shell") or "")
            target = ledger.get("target")
            if isinstance(target, dict):
                bind_marker = str(target.get("matrix_id") or "")
        if shell_text:
            logging.info(
                "[LKH3] doc import: queuing passes the shell snapshot through (%d chars)",
                len(shell_text),
            )
        # 输出顺序镜像 outputs：全片提示词（外壳原文快照）、绑定矩阵台。
        return io.NodeOutput(shell_text, bind_marker)
