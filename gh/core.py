from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torchaudio

import comfy.model_management
import comfy.nested_tensor
import comfy.utils


class VramLedger:
    """逐阶段显存台账 —— 用户的"硬件上限测量仪"。

    每个阶段 begin/end 记录（基线已分配，阶段峰值，当前保留）与该阶段的
    token 数；summary() 输出"每千 token 峰值成本"。激活 ∝ token，成本近
    似线性——用户拿一次运行的台账即可外推任意 画布×时长 工作点的显存需求，
    自己测算硬件上限，不必靠撞 OOM 探边界。

    device 显式传入（如 vae.device）；缺省 = 当前 CUDA 设备。
    注意：reset_peak_memory_stats 是全局副作用——comfy 的 model_management
    不读 peak 统计（现状安全），但别在别处新增对它的依赖。
    """

    def __init__(self, title: str, device=None):
        self.title = title
        self.device = device  # None = 当前设备
        self.rows: list[tuple[str, int | None, float, float, float]] = []
        self._label: str | None = None
        self._tokens: int | None = None
        self._base = 0.0

    @staticmethod
    def available() -> bool:
        return torch.cuda.is_available()

    def begin(self, label: str, tokens: int | None = None) -> None:
        if not self.available():
            return
        self.end()  # 未成对的上一段就地收尾
        self._label = label
        self._tokens = tokens
        self._base = torch.cuda.memory_allocated(self.device) / (1 << 30)
        torch.cuda.reset_peak_memory_stats(self.device)

    def end(self) -> None:
        if not (self.available() and self._label):
            self._label = None
            return
        peak = torch.cuda.max_memory_allocated(self.device) / (1 << 30)
        reserved = torch.cuda.memory_reserved(self.device) / (1 << 30)
        self.rows.append((self._label, self._tokens, self._base, peak, reserved))
        self._label = None

    def summary_lines(self) -> list[str]:
        lines = [f"[LKH3] 显存台账({self.title}) —— 峰值/基线/保留 (GiB)，激活∝token 可线性外推:"]
        for label, tokens, base, peak, reserved in self.rows:
            tail = ""
            if tokens:
                per_k = peak * 1024 / max(1, tokens)
                tail = f" | {tokens / 1000:.1f}k token ≈ {per_k:.0f} MiB/千token"
            lines.append(
                f"[LKH3]   {label}: 峰值 {peak:.2f} / 基线 {base:.2f} / 保留 {reserved:.2f}{tail}"
            )
        return lines

    def log_summary(self) -> None:
        import logging

        for line in self.summary_lines():
            logging.info("%s", line)


CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 1920 * 1088
REF_IMAGE_SHORT_EDGE = 2048
FPS = 24
AUDIO_LATENT_FPS = 40

# 续接头统一常量（一跑前向续接/后向出口锚/二跑精修头/布局治愈共用）——
# 三站治愈算术必须同源，改这里一处（勿在模块内硬编码 7/36 字面量）。
CARRY_TOKENS = 7
CARRY_AUDIO_STEPS = 36
# 单镜抽卡重掷偏移的种子步长（质数）：镜级 rehash 计数 × 步长 加到该镜采样
# 种子上——改计数=换该镜骰子，其余镜不受影响。
REHASH_SEED_STRIDE = 7919
MIN_TRAINED_FRAMES = 124
MAX_TRAINED_FRAMES = 362


def align_frame_count(frame_count: int) -> int:
    """Snap up to MiniMax H3's 17n+5 frame grid."""
    frame_count = max(5, int(frame_count))
    return frame_count + ((5 - frame_count) % 17)


def align_frame_count_down(frame_count: int) -> int:
    frame_count = int(frame_count)
    return frame_count - ((frame_count - 5) % 17)


def video_latent_t(frame_count: int) -> int:
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length: int) -> tuple[int, int, int]:
    frame_count = align_frame_count(length)
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def adapt_canvas(width: int, height: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive")
    ratio = width / height
    if ratio >= 1.0:
        nominal_width, nominal_height = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nominal_width, nominal_height = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nominal_width * nominal_height > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (nominal_width * nominal_height))
        nominal_width *= scale
        nominal_height *= scale
    return (
        max(CANVAS_MULTIPLE, round(nominal_width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
        max(CANVAS_MULTIPLE, round(nominal_height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
    )


def resize_image(image: torch.Tensor, width: int, height: int, crop: str = "disabled") -> torch.Tensor:
    if image.ndim != 4:
        raise ValueError(f"Expected IMAGE [B,H,W,C], got {tuple(image.shape)}")
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def empty_av_latent(width: int, height: int, length: int) -> tuple[dict, int]:
    if width % 32 or height % 32:
        raise ValueError("MiniMax H3 width and height must be divisible by 32")
    frame_count, latent_t, audio_t = temporal_shape(length)
    device = comfy.model_management.intermediate_device()
    video = torch.zeros((1, 24, latent_t, height // 16, width // 16), device=device)
    audio = torch.zeros((1, 32, 2, audio_t), device=device)
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}, frame_count


def nested_av_parts(av_latent: dict) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(av_latent, dict) or "samples" not in av_latent:
        raise ValueError("Expected a MiniMax H3 joint AV LATENT")
    samples = av_latent["samples"]
    if not getattr(samples, "is_nested", False):
        raise ValueError("Expected a nested MiniMax H3 joint video/audio latent")
    parts = tuple(samples.unbind())
    if len(parts) != 2:
        raise ValueError(f"Expected exactly two AV latent parts, got {len(parts)}")
    video, audio = parts
    if video.ndim != 5 or audio.ndim != 4:
        raise ValueError(
            "Unexpected MiniMax H3 AV latent layout: "
            f"video={tuple(video.shape)}, audio={tuple(audio.shape)}"
        )
    if video.shape[0] != 1 or audio.shape[0] != 1:
        raise ValueError("MiniMax H3 currently supports batch size 1 only")
    return video, audio


def validate_audio(audio: dict, name: str = "audio") -> tuple[torch.Tensor, int]:
    if not isinstance(audio, dict):
        raise ValueError(f"{name} must be a connected AUDIO value")
    waveform = audio.get("waveform")
    sample_rate = audio.get("sample_rate")
    if not isinstance(waveform, torch.Tensor) or sample_rate is None:
        raise ValueError(f"{name} is missing waveform or sample_rate")
    if waveform.ndim != 3:
        raise ValueError(f"{name} must use [batch,channels,samples], got {tuple(waveform.shape)}")
    if waveform.shape[0] < 1 or waveform.shape[1] < 1 or waveform.shape[2] < 1:
        raise ValueError(f"{name} is empty")
    if waveform.shape[0] != 1:
        raise ValueError(f"{name} must have batch size 1 for MiniMax H3")
    return waveform, int(sample_rate)


def encode_audio_once(audio_vae, audio: dict) -> torch.Tensor:
    waveform, sample_rate = validate_audio(audio)
    vae_sample_rate = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sample_rate != vae_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, vae_sample_rate)
    latent = audio_vae.encode(waveform[:1].movedim(1, -1))
    if not isinstance(latent, torch.Tensor) or latent.ndim != 4:
        raise ValueError("The audio VAE did not return [B,C,stereo,T] latent data")
    return latent


def fit_audio_latent(encoded_audio: torch.Tensor, template_audio: torch.Tensor) -> torch.Tensor:
    if encoded_audio.ndim != 4 or template_audio.ndim != 4:
        raise ValueError("MiniMax H3 audio latents must use [B,C,stereo,T]")
    if encoded_audio.shape[1:-1] != template_audio.shape[1:-1]:
        raise ValueError(
            "Audio VAE latent layout mismatch: "
            f"got {tuple(encoded_audio.shape)}, target {tuple(template_audio.shape)}"
        )
    if encoded_audio.shape[0] != template_audio.shape[0]:
        if encoded_audio.shape[0] == 1:
            encoded_audio = encoded_audio.expand(template_audio.shape[0], -1, -1, -1)
        else:
            raise ValueError("Audio latent batch cannot be matched to the AV latent")
    target_t = template_audio.shape[-1]
    if encoded_audio.shape[-1] > target_t:
        encoded_audio = encoded_audio[..., :target_t]
    elif encoded_audio.shape[-1] < target_t:
        padding = encoded_audio.new_zeros((*encoded_audio.shape[:-1], target_t - encoded_audio.shape[-1]))
        encoded_audio = torch.cat((encoded_audio, padding), dim=-1)
    return encoded_audio.to(device=template_audio.device, dtype=template_audio.dtype)


def sorted_autogrow_items(values: Mapping | None) -> list[tuple[int, object]]:
    if not values:
        return []

    def sort_key(item):
        key = str(item[0])
        try:
            return int(key.rsplit("_", 1)[-1])
        except ValueError:
            return 10_000

    output = []
    for key, value in sorted(values.items(), key=sort_key):
        if value is None:
            continue
        try:
            ordinal = int(str(key).rsplit("_", 1)[-1])
        except ValueError:
            ordinal = len(output) + 1
        output.append((ordinal, value))
    return output


def sorted_autogrow_values(values: Mapping | None) -> list:
    return [value for _, value in sorted_autogrow_items(values)]


def split_noise_masks(av_latent: dict, video: torch.Tensor, audio: torch.Tensor):
    masks = av_latent.get("noise_mask")
    if masks is None:
        return None, None
    if getattr(masks, "is_nested", False):
        parts = tuple(masks.unbind())
        if len(parts) == 2:
            return parts
    # A legacy video-only mask must never be silently discarded.
    if isinstance(masks, torch.Tensor):
        return masks, None
    raise ValueError("Unsupported AV noise_mask layout")


def replace_audio_latent(av_latent: dict, encoded_audio: torch.Tensor, denoise_strength: float) -> dict:
    video, template_audio = nested_av_parts(av_latent)
    fitted = fit_audio_latent(encoded_audio, template_audio)
    video_mask, _ = split_noise_masks(av_latent, video, template_audio)
    if video_mask is None:
        video_mask = torch.ones_like(video)
    audio_mask = torch.full_like(fitted, float(denoise_strength))
    output = av_latent.copy()
    output["samples"] = comfy.nested_tensor.NestedTensor((video, fitted))
    output["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return output


# Bundled CLIP + video/audio VAE socket ("解码设置"): the composer loads the
# three runtime models once and hands them downstream as ONE wire instead of
# three.  A plain dict is enough — sockets only need a stable type string.
RUNTIME_TYPE = "LK_H3_RUNTIME"

# 分镜计划 socket（前端正名「分段计划」）。v3.0.0 起用 LKH3 前缀（旧名
# LANXI_H3_SEGMENTS 已弃用——旧存档工作流里这根线需重连一次）。socket 类型
# 只是稳定的线路标识字符串，收拢在本模块与 RUNTIME_TYPE 同居。
SEGMENT_TYPE = "LKH3_H3_SEGMENTS"


def runtime_parts(runtime):
    """Unpack a 解码设置 bundle into ``(clip, video_vae, audio_vae)``.

    Tolerates None (socket left unconnected) and dicts missing entries, so
    callers can keep their name-based fallbacks for whatever is absent.
    """
    if isinstance(runtime, dict):
        return runtime.get("clip"), runtime.get("video_vae"), runtime.get("audio_vae")
    return None, None, None
