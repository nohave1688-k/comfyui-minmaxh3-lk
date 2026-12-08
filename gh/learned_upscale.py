"""Learned AV-latent upscale for MiniMax H3 — LK edition (dense transfer).

结案陈词（同心圆涟漪案）：检查点的解码器对特征相位网格有固定约定——
普通 trilinear 插值在非训练倍率上会把特征"劈裂相位"（T8 dense_patch_grid
注释原话 "rather than splitting phases"），解码器看到相位错排的输入就输出
同心环伪影。T8 的连续坐标方案证明：同一份权重，只要把"编码器→解码器的
空间映射"换成相位校正的 grid_sample 栅格，就能在任意倍率上工作
（H05 已审 1.2×，连续倍率为其设计语义）。

本节点移植该推理路径（dense 前向）：
1. conv_in + in_blocks（嵌入 = 实际几何倍率 - 1.0）；
2. resize_dense_field：相位校正栅格逐帧 grid_sample（时间维原样保留）；
3. out_blocks + norm_out/silu + conv_out。
目标 latent = 一跑 latent × scale_by（取偶 → 画布自动 /32），画幅比例基本
保持（各轴偶数取整的偏差量级见入口注释）；精修继续工作在熟悉的目标画布上。

时间维默认按 lk_layout 分镜边界分批前向（每窗至多 8 帧上下文头，输出侧
裁掉），显存峰值 O(单窗)，长片不随分镜数上涨；`chunk_mode="whole"` 保留
整片一次的行为作 A/B 对照。GroupNorm 统计随分批内化为"每窗一份"——
检查点按 ≤362 实帧（~15s）的单条 clip 训练：整片拼接必越界，超过 clip
长度的单镜同样越界，逐镜分批是相对更贴训练分布的取法。

检查点契约、归一化常数与网络架构移植自 T8 参考实现，权重无需任何转换。
"""

from __future__ import annotations

import gc
import json
import logging
import math
import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .core import nested_av_parts
from .latent_upscale import _upscale_video_chunk
from . import bundle as bundle_mod
from .core import CARRY_TOKENS, SEGMENT_TYPE

# Per-channel latent normalization the checkpoints were trained against
# (ported verbatim from the T8 reference implementation).
LATENTS_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328,
    -0.5090325474739075, -0.2727581858634949, -1.3675414323806763,
    -0.2553254961967468, -0.26907554268836975, -0.5376840829849243,
    -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908,
    0.25928452610969543, -0.30133944749832153, 0.211341992020607,
    -1.1206848621368408, 0.3581933379173279, -0.04225143790245056,
    0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)
LATENTS_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887,
    1.7549455165863037, 1.5636216402053833, 2.194143533706665,
    0.9653137922286987, 1.0569885969161987, 0.841948926448822,
    0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745,
    0.6936293244361877, 2.961095094680786, 2.7694199085235596,
    3.0496184825897217, 2.1088054180145264, 3.276226282119751,
    3.1627357006073, 2.2816812992095947, 2.6127843856811523,
)

PRECISIONS = ("fp16", "bf16", "fp32")
RELEASE_POLICIES = ("offload_after", "clear_after", "keep_loaded")


def _precision_dtype(precision: str) -> torch.dtype:
    mapping = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    try:
        return mapping[precision]
    except KeyError as exc:
        raise ValueError(f"Unknown precision {precision!r}; expected one of {PRECISIONS}") from exc


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32, channels)


class _ResBlockEmb3D(nn.Module):
    def __init__(self, channels: int = 512, embed_dim: int = 64):
        super().__init__()
        self.in_layers = nn.Sequential(
            _group_norm(channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, channels * 2))
        self.out_norm = _group_norm(channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Conv3d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.in_layers(x)
        scale, shift = self.emb_layers(embedding).chunk(2, dim=1)
        scale = scale[:, :, None, None, None]
        shift = shift[:, :, None, None, None]
        hidden = self.out_norm(hidden) * (1.0 + scale) + shift
        return x + self.out_layers(hidden)


class _TemporalConv(nn.Module):
    def __init__(self, channels: int = 512):
        super().__init__()
        self.norm = _group_norm(channels)
        self.dwconv = nn.Conv3d(
            channels, channels, kernel_size=(5, 1, 1), padding=(2, 0, 0), groups=channels,
        )
        self.pwconv = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pwconv(self.dwconv(F.silu(self.norm(x))))


class MiniMaxH3LearnedResizer3D(nn.Module):
    """Network reconstructed from the published 3D checkpoint tensor contract."""

    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv3d(24, 512, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_blocks = self._make_blocks()
        self.out_blocks = self._make_blocks()
        self.norm_out = _group_norm(512)
        self.conv_out = nn.Conv3d(512, 24, 3, padding=1)

    @staticmethod
    def _make_blocks() -> nn.ModuleList:
        blocks: list[nn.Module] = []
        for index in range(12):
            blocks.append(_ResBlockEmb3D())
            if index % 2 == 0:
                blocks.append(_TemporalConv())
        return nn.ModuleList(blocks)

    @staticmethod
    def _run_blocks(hidden, embedding, blocks) -> torch.Tensor:
        for block in blocks:
            if isinstance(block, _ResBlockEmb3D):
                hidden = block(hidden, embedding)
            else:
                hidden = block(hidden)
        return hidden


def _expected_state_contract() -> dict[str, tuple[int, ...]]:
    with torch.device("meta"):
        model = MiniMaxH3LearnedResizer3D()
    return {key: tuple(value.shape) for key, value in model.state_dict().items()}


EXPECTED_STATE_CONTRACT = _expected_state_contract()


@dataclass
class _CachedModel:
    model: MiniMaxH3LearnedResizer3D
    mtime: float
    size: int


_CACHE: dict[tuple[str, float, int], _CachedModel] = {}


def _load_model(model_name: str, precision: str) -> _CachedModel:
    path = Path(folder_paths.get_full_path_or_raise("latent_upscale_models", model_name))
    key = (str(path), precision, path.stat().st_mtime, path.stat().st_size)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    state = comfy.utils.load_torch_file(str(path))
    contract = EXPECTED_STATE_CONTRACT
    if len(state) != len(contract) or set(state) != set(contract):
        raise ValueError(
            f"{model_name} is not a 24-channel learned-resampler checkpoint supported by this node "
            f"(keys={len(state)}, expected={len(contract)})"
        )
    model = MiniMaxH3LearnedResizer3D()
    model.load_state_dict(state)
    del state
    model.to(_precision_dtype(precision))
    model.eval()
    entry = _CachedModel(model=model, mtime=key[2], size=key[3])
    _CACHE.clear()  # 单槽缓存：换检查点/精度即淘汰旧权重
    _CACHE[key] = entry
    return entry


def _register_model_folder() -> None:
    # Independence from the T8 pack: make sure the folder key exists even if
    # that pack is disabled.  Harmless no-op when it is already registered.
    try:
        if folder_paths.get_filename_list("latent_upscale_models"):
            return
    except Exception:
        pass
    base = os.path.join(folder_paths.models_dir, "latent_upscale_models")
    os.makedirs(base, exist_ok=True)
    try:
        folder_paths.add_folder_path("latent_upscale_models", base, False)
    except Exception as exc:
        logging.warning("[LKH3] latent_upscale_models folder registration failed (possibly already registered by another pack): %s", exc)


_register_model_folder()


def _upscale_model_options() -> list[str]:
    """Safe schema options: an unregistered folder key must not break pack load."""
    try:
        names = folder_paths.get_filename_list("latent_upscale_models")
        if names:
            return list(names)
    except Exception:
        pass
    return ["minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"]


SCRATCH_BYTES = 64 << 20  # 逐帧栅格重采样的缓冲预算（移植自 T8 dense_transfer_exp）


def _dense_patch_grid(source_hw, target_hw, *, device):
    """目标 dense 格心在源 grid_sample 坐标系中的位置（检查点 patch 相位对齐）。"""
    sh, sw = source_hw
    th, tw = target_hw
    source_area = math.sqrt(sh * sw)
    target_area = math.sqrt(th * tw)
    grid_axes = []
    for source_length, target_length in ((sw, tw), (sh, th)):
        # Core positions one 2x2 patch at 16*(1-n/sqrt(HW)) + p*64/sqrt(HW).
        # Dense centers straddle that patch center, rather than splitting phases.
        source_spacing = 32.0 / source_area
        source_origin = 16.0 * (1.0 - source_length / source_area) - source_spacing / 2.0
        target_spacing = 32.0 / target_area
        target_origin = 16.0 * (1.0 - target_length / target_area) - target_spacing / 2.0
        coordinates = torch.arange(target_length, device=device, dtype=torch.float32)
        coordinates = coordinates * target_spacing + target_origin
        source_indices = (coordinates - source_origin) / source_spacing
        grid_axes.append(source_indices * 2.0 / (source_length - 1) - 1.0)
    x_axis, y_axis = grid_axes
    xx = x_axis.unsqueeze(0).expand(th, tw)
    yy = y_axis.unsqueeze(1).expand(th, tw)
    return torch.stack((xx, yy), dim=-1).unsqueeze(0)


def _resize_dense_field(value, target_h, target_w):
    """空间连续传输（相位保持），缓冲有界，B/C/T 不变。"""
    if value.ndim != 5 or not value.is_floating_point():
        raise TypeError("dense transport requires floating BxCxTxHxW features")
    sh, sw = value.shape[-2:]
    if (sh, sw) == (target_h, target_w):
        return value
    b, c, t = value.shape[:3]
    grid = _dense_patch_grid((sh, sw), (target_h, target_w), device=value.device)
    # 逐帧独立处理；网络本身从不分块。
    destination = value.new_empty((b, c, t, target_h, target_w))
    chunk_frames = max(1, SCRATCH_BYTES // (c * (sh * sw + target_h * target_w) * 4))
    for batch in range(b):
        for first in range(0, t, chunk_frames):
            last = min(t, first + chunk_frames)
            frames = value[batch, :, first:last].movedim(1, 0).float()
            resized = F.grid_sample(
                frames, grid.expand(last - first, -1, -1, -1),
                mode="bilinear", padding_mode="border", align_corners=True,
            )
            destination[batch, :, first:last] = resized.movedim(0, 1).to(value.dtype)
    return destination


def _dense_network_forward(model, normalized, effective_scale, target_h, target_w):
    """复用检查点权重/层，只替换编码器→解码器的空间映射（相位校正栅格）。"""
    embedding = model.embed(normalized.new_tensor([[effective_scale - 1.0]]))
    embedding = embedding.expand(normalized.shape[0], -1)
    features = model._run_blocks(model.conv_in(normalized), embedding, model.in_blocks)
    features = _resize_dense_field(features, target_h, target_w)
    features = model._run_blocks(features, embedding, model.out_blocks)
    return model.conv_out(F.silu(model.norm_out(features)))


CHUNK_MODES = ("segments", "fixed", "whole")
DEFAULT_CHUNK_WINDOW = 96  # ≈324 实帧，仍在检查点训练 clip 长度（124–362 实帧）之内
# 每窗喂入窗首之前至多这么多帧真实内容（输出侧裁掉），消化 (5,1,1) 时序卷积
# 栈在零填充边界上的污染——VAE 时序协议同样用 overlap 上下文而非裸切。
_CONTEXT_FRAMES = 8
_CHUNK_MODE_LABELS = {"segments": "per-segment", "fixed": "fixed window", "whole": "whole film"}


def _forward_chunk_plan(total_t, layout, mode, window):
    """潜空间时间分批计划：返回 (spans, effective_mode)。

    spans 为 [start, end) 半开区间列表，互不重叠且恰好覆盖 [0, total_t)；
    effective_mode 记录实际生效的计划方式（segments 校验失败回退 fixed 时
    与请求不同）。

    卷积网络对任意 T 切片都合法（此处不做 VAE 解码，无 5n+2 网格约束），
    逐窗前向后 cat 回 dim=2 即可。网络唯一的跨窗耦合是 GroupNorm 在整个
    (T,H,W) 上算统计量：切块后统计变"每窗一份"——整片拼接本就是超长越界
    输入（检查点按 ≤362 实帧的单条 clip 训练），每镜统计反而更贴训练分布，
    且切缝全部落在硬切镜头边界上，视觉上被剪切本身掩盖。前向侧每窗另喂
    窗首前至多 _CONTEXT_FRAMES 帧真实上下文（输出裁掉），减轻时序卷积的
    零填充边界污染（理论感受野单边 74 token，上下文只覆盖近端；随机初始化
    权重实测全局余弦 ~0.99、近缝逐帧余弦 ≥0.8，真实检查点漂移更小——
    见 tests/test_learned_upscale.py）。
    """
    total_t = int(total_t)
    if total_t <= 0:
        raise ValueError(f"Latent temporal length is {total_t}; cannot batch-upscale")
    window = max(8, int(window))
    if mode == "whole":
        return [(0, total_t)], "whole"
    if mode == "segments":
        spans = []
        try:
            for seg in (layout or {}).get("segments") or []:
                start = int(seg["video_offset"])
                tokens = int(seg["video_tokens"])
                if start < 0 or tokens <= 0:
                    spans = []
                    break
                spans.append((start, start + tokens))
        except (TypeError, AttributeError, ValueError, KeyError, OverflowError):
            spans = []  # segments 结构/数值异常（非 dict、缺键、inf 等）→ 当漂移处理
        if (spans and spans[0][0] == 0
                and all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
                and spans[-1][1] == total_t):
            return spans, "segments"
        # 布局漂移治愈：模板布局（空白AV模板/SCA 输出透传）记录的是含续接头
        # 的全时长窗口跨度，而张量已按每续接镜 -7 tokens 裁剪。差值恰为 7 的
        # 整数倍且 0 ≤ 携带段数 ≤ 段数时，从尾部反推携带段数、光标重排真实
        # 跨度（与精修治愈/接力载入同规则：offset 重排而非原起点截尾——原起点
        # 截尾只能治愈 carried=1，中段起跑的 carried≥2 会被连续性校验拒掉）。
        # 不治愈则多镜片恒回退固定窗：分镜对齐上下文前向与逐段缓存双双失效。
        _diff = (sum(int(s.get("video_tokens") or 0) for s in (layout or {}).get("segments") or [])
                 - total_t) if spans else 0
        _n = len(spans)
        if _n > 0 and _diff > 0 and _diff % CARRY_TOKENS == 0 and _diff // CARRY_TOKENS <= _n:
            _carried = _diff // 7
            healed = []
            _cur = 0
            for i, (_s0, _s1) in enumerate(spans):
                _tok = (_s1 - _s0) - (CARRY_TOKENS if i >= _n - _carried else 0)
                healed.append((_cur, _cur + _tok))
                _cur += _tok
            if (healed[-1][1] == total_t
                    and all(e - s > 0 for s, e in healed)):
                logging.info(
                    "[LKH3] batch upscale: lk_layout has carry-head windows (sum %d vs tensor %d, carrying %d "
                    "x%d) — real segments re-derived", total_t + _diff, total_t, _carried, CARRY_TOKENS,
                )
                return healed, "segments"
        # 布局漂移（过期 layout / 非本包 latent）：回退固定窗口，别让长片炸显存。
        # 回退事实记入 report["chunks"]["effective_mode"/"fallback"]。
        logging.warning(
            "[LKH3] batch upscale: lk_layout does not match the latent length (T=%d); falling back to fixed window %d",
            total_t, window,
        )
    return [(first, min(first + window, total_t)) for first in range(0, total_t, window)], "fixed"


def learned_upscale_h3_av_latent(
    *,
    av_latent: dict,
    model_name: str,
    scale_by: float,
    precision: str,
    release_policy: str,
    chunk_mode: str = "segments",
    chunk_window: int = DEFAULT_CHUNK_WINDOW,
    segments_plan=None,
):
    video, audio = nested_av_parts(av_latent)
    # 分段计划（segments wire）优先：携带 lk_layout（分镜对齐窗口）与
    # bundle_dir/cache_enabled（逐镜放大缓存）。SCA 的 samples-only 输出会
    # 剥掉元数据——从这根线上取回。
    seg_plan = segments_plan if isinstance(segments_plan, dict) and segments_plan.get("segments") else None
    bundle_dir = (seg_plan or {}).get("bundle_dir")
    cache_on = bool((seg_plan or {}).get("cache_enabled")) and bool(bundle_dir)
    # lk_layout 只做只读透传 + video_hw 更新：非 dict（手改/外来 latent）按空
    # 布局处理，与 _forward_chunk_plan 的容错同口径——绝不在跑完整片前向之后
    # 才因 dict(非dict) 崩溃。
    # 布局来源优先级：【潜空间自带的 lk_layout】优先——它是随这张张量走的最
    # 权威描述（一跑 pack/精修/接力载入的跨度已按续接头裁剪、Σ==张量，直接
    # 可用）；潜空间没有布局时才退分段计划线（外来 latent 的布局后备）。
    # 旧序（计划线的 template 全时长布局无条件覆盖）会让诚实布局被判漂移
    # → 恒回退固定窗 → 逐段缓存永不生效（R1-C 发现2）。
    raw_layout = av_latent.get("lk_layout")
    if not isinstance(raw_layout, dict) and seg_plan and isinstance(seg_plan.get("lk_layout"), dict):
        raw_layout = seg_plan["lk_layout"]
    layout = dict(raw_layout) if isinstance(raw_layout, dict) else {}
    src_h, src_w = int(video.shape[3]), int(video.shape[4])
    # H3 条件化画布必须 /32（32px = 2 个 latent token）。NaN/Inf 的 scale_by
    # 若走钳位会静默变 noop——镜像二跑精修的非有限数值防御：告警 + 回退默认。
    scale_by_f = float(scale_by)
    if not math.isfinite(scale_by_f):
        logging.warning(
            "[LKH3] learned upscale: scale_by is non-finite (%r); falling back to the default 1.5", scale_by,
        )
        scale_by_f = 1.5
    scale = min(4.0, max(1.0, scale_by_f))
    # 目标 latent = 一跑 latent × scale，各轴独立取到 4 的倍数（画布自动 /32
    # 依旧成立：latent mod4 → 像素 mod64）。**为什么必须 mod4 而不是 mod2**：
    # DiT patch 2×2 → token 网格 = latent/2——latent 仅偶数时 token 可能奇数
    # （70/2=35），sage 的 qk_int8_pv_fp8 CUDA 内核对奇 token 网格直接 abort
    # （Fatal Python error，进程死、不可捕获）——2026-11-20 用户实测 1.5×
    # （候选 70×40 → 35×20 奇宽）必崩、1.25×（56×32 → 28×16 全偶）安全。
    # 在 2x2 mod4 邻域里选两轴倍率最接近的组合；各向异性阈值告警不变。
    base_h, base_w = src_h * scale / 2.0, src_w * scale / 2.0
    best = None
    for h in (max(4, math.floor(base_h / 2) * 4), max(4, math.ceil(base_h / 2) * 4)):
        for w in (max(4, math.floor(base_w / 2) * 4), max(4, math.ceil(base_w / 2) * 4)):
            # 收缩守卫：学过放大器不喂缩小候选——奇数尺寸外来 latent 在
            # scale≈1.0 时 floor 候选可能小于源，静默缩图会让嵌入落在
            # 训练域（scale-1 ≥ 0）之外。包内画布 /32 对齐不会触发，
            # 防的是第三方 latent。
            if h < src_h or w < src_w:
                continue
            anisotropy = abs((h / src_h) / (w / src_w) - 1.0)
            if best is None or anisotropy < best[0]:
                best = (anisotropy, h, w)
    tgt_latent_h, tgt_latent_w = best[1], best[2]
    achieved_anisotropy = best[0]
    tgt_w, tgt_h = tgt_latent_w * 16, tgt_latent_h * 16
    # achieved_anisotropy 是 |两轴倍率比-1|（0.05 = 偏差 5%）——T8 同款阈值。
    if achieved_anisotropy > 0.05:
        logging.warning(
            "[LKH3] learned upscale anisotropy %.1f%% exceeds 5%% (extreme canvas; a single-axis factor has left the "
            "checkpoint's training domain) — horizontal texture artifacts possible", achieved_anisotropy * 100,
        )

    if (src_h, src_w) == (tgt_latent_h, tgt_latent_w):
        report = {
            "schema_version": 2, "node": "LKH3AVLearnedUpscale", "status": "noop",
            "axis_order": "[H, W]", "anisotropy": 0.0,
            "source_latent": [src_h, src_w], "target_px": [tgt_h, tgt_w],
        }
        out = dict(av_latent)
        out["lk_layout"] = dict(layout)
        out["lk_layout"]["video_hw"] = [tgt_latent_h, tgt_latent_w]
        return out, tgt_w, tgt_h, json.dumps(report, ensure_ascii=False, sort_keys=True)

    # dense 嵌入喂实际几何倍率（两轴比例的几何均值）——连续坐标检查点的训练语义。
    effective_scale = math.sqrt((tgt_latent_h / src_h) * (tgt_latent_w / src_w))

    # 计划先行：T<=0 / 手改参数在模型加载前就报错，不白付一次权重加载。
    spans, effective_mode = _forward_chunk_plan(
        int(video.shape[2]), layout, chunk_mode, chunk_window,
    )
    # 输入有限性预检：NaN 进网络只会从 NaN 出来——把锅在加载权重前就甩给
    # 真正的源头（上游采样/放大），而不是误报成"放大器产生了 NaN"。
    if not torch.isfinite(video).all():
        raise ValueError(
            "The learned upscaler's input video latent contains NaN/Inf — the upstream sampling/upscale output is corrupt; "
            "check the upstream (first-pass sampling / AV latent upscale), not the upscaler."
        )
    entry = _load_model(model_name, precision)
    device = comfy.model_management.get_torch_device()
    dtype = _precision_dtype(precision)
    on_device = all(p.device == device for p in entry.model.parameters())
    on_dtype = all(p.dtype == dtype for p in entry.model.parameters())
    if not (on_device and on_dtype):
        entry.model.to(device=device, dtype=dtype)
    mean = torch.tensor(LATENTS_MEAN, device=device, dtype=dtype).view(1, 24, 1, 1, 1)
    std = torch.tensor(LATENTS_STD, device=device, dtype=dtype).view(1, 24, 1, 1, 1)
    peak_gib = None
    if device.type == "cuda":
        # 采样阶段 cudaMallocAsync 池的保留残留会占着物理显存不还——进网络
        # 前先软清一次（不卸载任何模型），峰值统计也从零起算。
        comfy.model_management.soft_empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    parts = []
    # try/finally：前向/拼装任意一步抛错（典型：大窗 OOM）都把权重搬回
    # CPU / 清缓存——这 690MB 不在 comfy 模型管理名册里，它自己不会回收。
    try:
        with torch.inference_mode():
            # ── dense 前向（按窗分批）── 相位校正栅格（移植自 T8 dense_transfer_exp）：
            # 只替换编码器→解码器的空间映射，权重/层与嵌入约定与原实现一致。
            # 每窗独立"搬运→归一化→前向→反归一化→回 intermediate_device"，显存
            # 峰值 O(单窗) 而非 O(全片)——整片前向时单条 GroupNorm 激活就有
            # ~2.9GiB（13 镜 @1.5×），16GB 卡必炸（2026-11-10 9071.log 实录）。
            # intermediate_device 默认 CPU；--gpu-only 时驻留 GPU，峰值退回 O(全片)。
            # 逐段缓存（仅 segments 模式——键按段稳定；固定窗回退键随窗口漂移，
            # 不缓存）。键 = 输入切片内容哈希+全部几何/模型参数：草稿之后没改一跑
            # 的段在接力队列里直接命中，免去最贵的 dense 前向。
            cache_up = (cache_on and effective_mode == "segments")
            cache_hits = 0
            # 逐窗内容键（2026-11-27）：cache_up 时逐窗填充，供输出 layout 重盖
            # 逐镜帧缓存章（放大产物=新内容，一跑键失效——见出口处盖章逻辑）
            _span_keys: list = []
            # 模型文件内容标识（同名覆盖检查点时旧缓存必须过期——R1-C 发现7）
            _model_path = None
            try:
                import folder_paths as _fp
                _model_path = _fp.get_full_path("latent_upscale_models", model_name)
            except Exception:
                _model_path = None
            _model_sig = ""
            if _model_path and os.path.isfile(_model_path):
                _model_sig = f"|{os.path.getmtime(_model_path):.0f}|{os.path.getsize(_model_path)}"
            for order, (first, last) in enumerate(spans):
                chunk = None
                key12 = None
                _span_keys.append(None)
                if cache_up:
                    # 键哈希覆盖【实际前向输入】：段切片 + 窗首前的上下文帧
                    # （上下文由 first 唯一确定；只哈希段会让"上一镜内容变了、
                    # 本段命中旧块"——R1-C 发现3）
                    _ctx0 = first - min(_CONTEXT_FRAMES, first)
                    slice_hash = bundle_mod.sha256_tensor(video[:, :, _ctx0:last])
                    key12 = hashlib.sha256(
                        (f"{slice_hash}|{effective_scale:.6f}|{tgt_latent_h}x{tgt_latent_w}"
                         f"|{model_name}{_model_sig}|{precision}|{last - first}").encode("utf-8")
                    ).hexdigest()[:12]
                    _span_keys[order] = key12
                    cached = bundle_mod.load_upscale_chunk(bundle_dir, order, key12)
                    if cached is not None:
                        if not torch.isfinite(cached).all():
                            logging.warning("[LKH3] upscale cache segment %d contains NaN/Inf; ignoring cache and recomputing", order + 1)
                        else:
                            chunk = cached
                            cache_hits += 1
                if chunk is None:
                    # 上下文头：窗首之前至多 _CONTEXT_FRAMES 帧真实内容一并喂入，输出侧
                    # 裁掉——只补"过去"方向：下一窗的头能看到上一窗的真实尾部，各窗自己
                    # 的尾帧仍无"未来"上下文（零填充，全片末帧本来就如此）。理论时序
                    # 感受野单边 74 token，8 帧只覆盖近端（减轻而非消除边界效应）；
                    # 随机初始化权重实测全局余弦 ~0.99、近缝逐帧余弦 ≥0.8，真实检查点
                    # 漂移更小（tests/test_learned_upscale.py）。
                    context = min(_CONTEXT_FRAMES, first)
                    normalized = (video[:, :, first - context:last].to(device=device, dtype=dtype) - mean) / std
                    chunk = _dense_network_forward(
                        entry.model, normalized, effective_scale, tgt_latent_h, tgt_latent_w,
                    ) * std + mean
                    if context:
                        chunk = chunk[:, :, context:]
                    if not torch.isfinite(chunk).all():
                        raise RuntimeError(
                            f"The learned upscaler produced NaN/Inf output (window {order + 1}/{len(spans)})"
                        )
                    if cache_up and key12:
                        bundle_mod.save_upscale_chunk(bundle_dir, order, key12, chunk)
                parts.append(chunk.to(
                    device=comfy.model_management.intermediate_device(), dtype=video.dtype,
                ))
                del chunk
        # 无条件 cat（单窗也拷一次）：块内 .to() 产出的是 inference tensor，cat 在
        # 块外执行才让 output_video 回归普通张量——与旧实现的输出契约一致，下游
        # （本包 refine/AVDecode 之外还有任意第三方节点）可能对它做就地写。
        output_video = torch.cat(parts, dim=2)
        del parts, mean, std

        out = dict(av_latent)
        out["samples"] = comfy.nested_tensor.NestedTensor((output_video, audio))
        # mask 与前向共用同一批窗逐段重采样后 cat：nearest-exact 插值逐帧独立，
        # 拼装结果与整片一次逐位一致，只是峰值与大前向同步分批。非嵌套或畸形
        # （非 2-part）的 legacy mask 无法拆出音频半边——按 LKH3AVUpscale 的既有
        # 约定丢弃并留 debug 日志，绝不带着过期空间尺寸放行。
        masks = av_latent.get("noise_mask")
        mask_parts = tuple(masks.unbind()) if getattr(masks, "is_nested", False) else ()
        if len(mask_parts) == 2:
            video_mask, audio_mask = mask_parts
            resized_mask = torch.cat(
                [_upscale_video_chunk(
                    video_mask[:, :, first:last], tgt_latent_w, tgt_latent_h, "nearest-exact",
                ) for first, last in spans],
                dim=2,
            )
            out["noise_mask"] = comfy.nested_tensor.NestedTensor((resized_mask, audio_mask))
        elif masks is not None:
            # dict(av_latent) 已把旧 mask 带进 out——必须显式移除，否则下游会拿到
            # 空间尺寸不再匹配的过期 mask（比丢弃更糟）。
            out.pop("noise_mask", None)
            logging.debug(
                "LKH3AVLearnedUpscale dropped a non-nested/malformed noise_mask (%s); "
                "expected the 2-part nested AV mask from the long video sampler.",
                type(masks).__name__,
            )

        # 峰值/耗时口径覆盖前向 + 输出 cat + mask 拼装（mask 阶段也有一次全尺寸
        # cat）；release（模型回 CPU / 清缓存）不计入。
        if device.type == "cuda":
            peak_gib = torch.cuda.max_memory_allocated(device) / (1 << 30)
        elapsed = time.perf_counter() - started
    finally:
        if release_policy != "keep_loaded":
            entry.model.to(device="cpu")
            if release_policy == "clear_after":
                _CACHE.clear()
                entry = None  # 松开局部强引用，gc.collect() 才能真正回收 CPU 权重
                gc.collect()
                comfy.model_management.soft_empty_cache()

    layout["video_hw"] = [tgt_latent_h, tgt_latent_w]
    # 逐镜帧缓存章（2026-11-27）：放大产物是【新内容】——输入 layout 的一跑键
    # 不再描述本张量。segments 模式（窗≡段）用 us 块键重盖（键=实际前向输入
    # 切片+几何哈希=放大块的内容身份）；其余模式/键不齐 → 剥键，下游帧缓存
    # 臂安全回退整片解码（绝不拿旧键命中新内容的帧——缓存换模型后脏帧洞）。
    # 逐对象钉死：输出段为全新 dict，不与输入 layout 共享可变体。
    _segs_in = layout.get("segments") or []
    if _segs_in:
        _segs_out = [dict(e) for e in _segs_in]
        if (effective_mode == "segments" and len(_span_keys) == len(_segs_out)
                and all(k is not None for k in _span_keys)):
            for _e, _k in zip(_segs_out, _span_keys):
                _e["key"] = _k
        else:
            for _e in _segs_out:
                _e.pop("key", None)
        layout = dict(layout)
        layout["segments"] = _segs_out
    out["lk_layout"] = layout
    report = {
        # v2：target_px 从 [W,H] 翻转为 [H,W]（axis_order 字段同时标明）。
        "schema_version": 2, "node": "LKH3AVLearnedUpscale", "status": "ok",
        "mode": "dense", "scale_by": scale, "effective_scale": round(effective_scale, 4),
        # 全部 [H, W]（张量索引序）——不再混用 WxH/HxW，消费者无需猜。
        "axis_order": "[H, W]",
        "source_latent": [src_h, src_w], "target_latent": [tgt_latent_h, tgt_latent_w],
        "target_px": [tgt_h, tgt_w], "precision": precision,
        "anisotropy": round(achieved_anisotropy, 4),
        "chunks": {
            "mode": chunk_mode, "effective_mode": effective_mode,
            "fallback": effective_mode != chunk_mode, "count": len(spans),
            "frames": [last - first for first, last in spans],
        },
    }
    label = _CHUNK_MODE_LABELS.get(effective_mode, effective_mode)
    if effective_mode != chunk_mode:
        label += f" (requested {_CHUNK_MODE_LABELS.get(chunk_mode, chunk_mode)}, fell back)"
    peak_note = ""
    if peak_gib is not None:
        peak_note = f" 峰值显存={peak_gib:.2f}GiB"
    logging.info(
        "[LKH3] learned upscale (dense): latent %dx%d x%.3f->%dx%d (HxW) embed sigma=%.3f"
        " | target canvas %dx%d (WxH) | batching=%s %d window(s)%s took=%.1fs",
        src_h, src_w, scale, tgt_latent_h, tgt_latent_w, effective_scale, tgt_w, tgt_h,
        label, len(spans), peak_note, elapsed,
    )
    if cache_up and len(spans):
        logging.info("[LKH3] learned-upscale cache: %d/%d segments hit (bundle %s)",
                     cache_hits, len(spans), os.path.basename(bundle_dir or ""))
    return out, tgt_w, tgt_h, json.dumps(report, ensure_ascii=False, sort_keys=True)


class MiniMaxH3AVLearnedUpscaleGH(io.ComfyNode):
    """学习型放大（锚点推理 + 换算到目标画布）——LK 独立实现。"""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3AVLearnedUpscale",
            display_name="MiniMax-H3 AV Learned Upscale (LK)",
            category="LK/MiniMax H3 Integration",
            description=(
                "Learned 3D latent resizer driven through the DENSE continuous-coordinate "
                "path (phase-corrected grid_sample transport) at the REAL geometric scale. "
                    "Target = first-pass latent × scale_by — the aspect ratio is closely preserved by construction "
                    "(even-token snap ⇒ /32-aligned canvas).  Continuous-scale conditioning "
                    "avoids the concentric-ring artifacts of naive phase-split interpolation "
                    "(reviewed at 1.2x); the refine pass stays at the familiar working canvas. "
                "The forward is temporally chunked per shot by default (per-window "
                "VRAM peak, long films never OOM on shot count); chunk_mode=whole "
                "keeps the legacy single-pass behavior for A/B."
            ),
            inputs=[
                io.Latent.Input(
                    "av_latent",
                    tooltip="The full nested AV latent produced by the first pass (includes "
                            "lk_layout). Non-nested or malformed (non-2-part) legacy "
                            "noise_masks are dropped (debug log), not upscaled.",
                ),
                io.Custom(SEGMENT_TYPE).Input(
                    "segments", optional=True, display_name="Segment Plan",
                    tooltip="Connect the Segment Plan output of the Long-Video Composer — "
                            "provides lk_layout (shot-aligned windows) and the project bundle "
                            "directory (per-shot upscale cache: rerun cache hits skip the dense "
                            "forward). Falls back to fixed windows (legacy behavior) with no "
                            "cache when unwired.",
                ),
                io.Combo.Input("model_name", options=_upscale_model_options()),
                io.Float.Input(
                    "scale_by", default=1.5, min=1.0, max=4.0, step=0.05,
                    tooltip="target = first-pass latent × this factor (sizes snap to even "
                            "automatically → canvas auto-aligns to /32, aspect ratio closely "
                            "preserved). H05-reviewed factor = 1.2; any continuous factor works.",
                ),
                io.Combo.Input("precision", options=list(PRECISIONS), default="fp16"),
                io.Combo.Input("release_policy", options=list(RELEASE_POLICIES), default="offload_after",
                               tooltip="offload_after = weights move back to CPU after inference (cache kept); clear_after = clears the cache too; keep_loaded = stays resident in VRAM."),
                io.Combo.Input("chunk_mode", options=list(CHUNK_MODES), default="segments",
                               tooltip="Forward chunking: segments = forward one shot at a time along lk_layout shot boundaries (default; VRAM peak O(one shot), long films never OOM, per-shot GroupNorm stats fit the training distribution better); fixed = fixed windows; whole = the whole film in one pass (legacy behavior, for short-film A/B and bit-exact reproduction)."),
                io.Int.Input("chunk_window", default=DEFAULT_CHUNK_WINDOW, min=16, max=512, step=8,
                             tooltip="Latent frames per window in fixed-window mode (a 96-frame window ≈ 324 real frames, still within the checkpoint's training clip length); only effective in fixed mode, also used when a drifted layout falls back."),
            ],
            outputs=[
                io.Latent.Output("av_latent", display_name="AV Latent",
                                 tooltip="The upscaled and rescaled nested AV latent (with updated "
                                         "lk_layout) — connect to the second-pass refine av_latent."),
                io.Int.Output("width", display_name="Width"),
                io.Int.Output("height", display_name="Height"),
                io.String.Output("report_json", display_name="Report"),
                io.Custom(SEGMENT_TYPE).Output(
                    display_name="Segment Plan",
                    tooltip="Segment plan passthrough (returns the input unchanged; empty when "
                            "unwired) — lets the upscaled downstream consumer (second-pass "
                            "refine) wire locally instead of pulling a long wire from the "
                            "composer node.",
                ),
            ],
        )

    @classmethod
    def execute(cls, **kwargs):
        av_latent = kwargs.pop("av_latent")
        segments = kwargs.pop("segments", None)
        return io.NodeOutput(*learned_upscale_h3_av_latent(
            av_latent=av_latent, segments_plan=segments, **kwargs,
        ), segments)


NODES = [MiniMaxH3AVLearnedUpscaleGH]
