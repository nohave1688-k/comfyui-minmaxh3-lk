from __future__ import annotations

import gc
import json
import hashlib
import logging
import math
import os
import queue
import contextlib
import time
import shutil
import subprocess
import threading
import time
import weakref

import numpy as np
import torch
import torch.nn.functional as torch_functional
import torchaudio

import comfy.utils
import comfy.model_prefetch
import folder_paths
from comfy import model_management
from comfy_api.latest import VideoFromFile, io, ui
from comfy_extras.nodes_audio import vae_decode_audio

from .core import (
    CARRY_AUDIO_STEPS,
    CARRY_TOKENS,
    FPS,
    RUNTIME_TYPE,
    VramLedger,
    encode_audio_once,
    nested_av_parts,
    replace_audio_latent,
    runtime_parts,
    validate_audio,
)
from .sampling import _pixel_frames_from_latent_t
from . import bundle as bundle_mod

# ── 音频解码：分块与去重 ────────────────────────────────────────────────────
# 分块以 40 latent 步/秒 计：1200 步 = 30s 音频/块；块间带前后各 16 步
# （≈0.4s）的上下文、保留块内主体并丢弃上下文边——卷积感受野小于该边距，
# 保留区与整段解码差异为浮点噪声量级（无需羽化）。超过 60s（2400 步）才
# 分块，短音频整段解码更快。
_AUDIO_CHUNK_STEPS = 1200     # 30s 音频/块
_AUDIO_CHUNK_OVERLAP = 16     # 块前后各 16 步 ≈ 0.4s 上下文边（实测 BigVGAN 感受野 ≥ ±0.25s，此值下边界差异降到噪声底）
_AUDIO_CHUNK_THRESHOLD = 2400 # 60s（2400 步）以上才分块
# 单槽内容缓存：v14 两跑拓扑会对同一音频 latent 解码两次（精修 keep 语义
# 逐位透传一跑音频），第二次直接复用第一次的解码产物。
_AUDIO_DECODE_CACHE = {"key": None, "waveform": None, "sample_rate": None}


def clean_generated_audio_start(audio: dict) -> dict:
    """Remove the characteristic truncated-word burst at the start of H3 audio."""
    waveform, sample_rate = validate_audio(audio, "decoded_audio")
    analysis_samples = min(waveform.shape[-1], round(sample_rate * 0.9))
    window_samples = max(1, round(sample_rate * 0.01))
    window_count = analysis_samples // window_samples
    if window_count < 20:
        return audio

    analysis = waveform[..., : window_count * window_samples]
    mono = analysis.float().pow(2).mean(dim=(0, 1)).reshape(window_count, window_samples)
    rms = mono.mean(dim=1).sqrt()
    peak = float(rms.max().item())
    if peak < 0.01:
        return audio

    # Generated H3 audio can have a relatively quiet valid onset. Use softer
    # thresholds than the old detector, then require a strong energy contrast
    # and a genuine pause so ordinary soft speech is not removed.
    active_threshold = max(0.004, peak * 0.08)
    silence_threshold = max(0.0015, peak * 0.07)
    active = rms >= active_threshold
    quiet = rms <= silence_threshold

    # The artifact starts at (or essentially at) t=0 and is normally the tail
    # of a word lasting roughly 80-280 ms. Do not classify a later onset as a
    # start burst.
    initial_limit = min(window_count, 3)
    initial_indices = torch.nonzero(active[:initial_limit], as_tuple=False).flatten()
    if initial_indices.numel() == 0:
        return audio
    burst_start = int(initial_indices[0].item())

    quiet_run = 3
    burst_end = None
    burst_end_limit = min(window_count - quiet_run, 32)
    for index in range(max(burst_start + 6, 8), burst_end_limit + 1):
        if bool(quiet[index : index + quiet_run].all().item()):
            burst_end = index
            break
    if burst_end is None:
        return audio

    burst = rms[burst_start:burst_end]
    burst_active_count = int((burst >= active_threshold).sum().item())
    if burst_active_count < 5 or burst_active_count > 30:
        return audio

    # Require an abrupt drop after the initial fragment. This contrast check
    # is what distinguishes the artifact from a normal quiet lead-in.
    pause_end = min(window_count, burst_end + 12)
    pause = rms[burst_end:pause_end]
    if pause.numel() < 6:
        return audio
    burst_level = float(burst.mean().item())
    pause_level = float(pause.mean().item())
    if burst_level <= 0.0 or pause_level > burst_level * 0.42:
        return audio

    # Find the real program onset after a meaningful gap. Allow a gradual
    # recovery, but require most windows in a 60-100 ms region to be active.
    sustained_windows = 7
    main_onset = None
    search_start = burst_end + 8
    search_end = min(window_count - sustained_windows, 80)
    for index in range(search_start, search_end + 1):
        if int(active[index : index + sustained_windows].sum().item()) >= 5:
            main_onset = index
            break
    if main_onset is None:
        return audio

    gap = quiet[burst_end:main_onset]
    if gap.numel() < 10 or float(gap.float().mean().item()) < 0.55:
        return audio

    silence_end_sample = min(waveform.shape[-1], burst_end * window_samples)
    fade_end_sample = min(waveform.shape[-1], main_onset * window_samples)
    if fade_end_sample <= silence_end_sample:
        return audio

    cleaned = waveform.clone()
    cleaned[..., :silence_end_sample] = 0
    fade_length = fade_end_sample - silence_end_sample
    phase = torch.linspace(
        0.0, torch.pi / 2, fade_length,
        device=cleaned.device, dtype=cleaned.dtype,
    )
    fade = torch.sin(phase).square()
    cleaned[..., silence_end_sample:fade_end_sample] *= fade
    return {**audio, "waveform": cleaned}


# ── 镜内数字静音谷沿软化 v3（2026-11-26 取证 / 11-27 根治重构）──────────────
# 取证（_forensic_152.wav 全片波形分析 + 镜12 草稿 195ms 实锤）：H3 生成音频
# 原生散发「硬截断数字静音谷」——99s 成片实测 66 处（≤-47dB 数字零、30-600ms、
# 双沿为 0.3-0.67 幅度的单样本阶跃=可听「破音」），语音→笑声/掌声的过渡前
# 尤其密集（模型在观众反应处硬切音频的生成缺陷，无法在生成侧根治）。
# 历史教训：v1 判别式（挖洞拼接）→ 误修爆破音闭止（电流声事故）；v2 判别式
# （80-300ms + 沿特征闸门 + opt-in）→ 漏修（<80ms/>300ms/闸门外）+ 误修
# （笑声过渡谷同签名，实机 A/B 定案默认关）——判别式两头都输。
# v3 根治 = 【放弃判别，无条件沿软化】：凡是镜内 ≤-46dB 的数字静音谷
# （≥25ms），只软化它的两个边缘各 8ms（把单样本阶跃变成渐变）；谷内静音
# 原样保留（= 模型选择的停顿），时长不变、内容零改动。误修面 = 只可能碰
# 已经是数字静音的边界 8ms——自然停顿同样受益（硬切沿本身就是非自然产物）。
# v4（2026-11-27 实机回归）：v3 的 8ms 沿渐变仍听感「急促」——拉长到 50ms
# 广播切点级缓坡（响→渐弱→短停→渐起）。作用域=镜内（layout 段缩放样本跨度）：
# 跨分镜边界的静音是合法剪辑，不碰。LK_MUTE_REPAIR=off = 逃生舱（默认开启：
# 无误修面）。

def repair_mute_holes(audio, shot_spans):
    """数字静音谷沿软化 v3（根治重构 2026-11-27）。

    audio: {"waveform":[1,C,S],"sample_rate":int}；shot_spans: 每镜音频样本
    跨度 [(start,end),...]（layout 段按 wave_len/总 latent 步线性缩放）。

    谷判定（无判别门）：镜内连续 ≤-46dB（窗口峰值 |x|≤0.005）≥25ms 的数字
    静音区，完整落在单镜跨度内（距边缘 ≥40ms）。无长度上界；无沿特征门、
    无邻域基线门、无恢复门——【没有判别就没有误修】：软化只作用于「已经是
    数字静音的谷」的两个边缘各 50ms 缓坡（把 0.3-0.7 幅度的单样本阶跃变成
    50ms 渐变——8ms 在实机听感仍显「急促」，50ms = 广播切点级缓坡），谷内
    静音原样保留（= 模型选择的停顿），时长不变、内容零改动。边缘 50ms 内
    已是静音（峰值≤0.005）的边不重复处理。

    v5 谷内填充（2026-11-27）：数字零在连续音频中=剪辑痕迹——以 -50dBFS
    低通噪声填充谷内，使「绝对静音」变成「自然短停顿」（真录音永远有底噪）。

    历史（判别式时代，均已废）：v1 判别+挖洞拼接 → 误修爆破音闭止（电流声
    事故）；v2 判别+沿软化+opt-in → 笑声/掌声过渡谷误修（实机 A/B）+ 大量
    漏修（<80ms/>300ms/闸门外）。v3 的洞见：既然无法在 RMS 层区分「缺陷洞」
    与「自然谷」，就不区分——两者的硬沿都该软化，软化的代价（8ms 渐变）远
    低于硬沿阶跃（可听破音）。

    作用域=镜内（跨分镜边界的静音是合法剪辑）。LK_MUTE_REPAIR=off = 逃生舱
    （默认开启：无误修面）。"""
# v5 = 谷内房间底噪填充（-50dBFS 低通噪声）：数字零→自然短停顿。
    import os as _os

    waveform = audio.get("waveform")
    sr = int(audio.get("sample_rate") or 44100)
    if waveform is None or waveform.ndim != 3 or not shot_spans:
        return audio
    if _os.environ.get("LK_MUTE_REPAIR", "").strip().lower() == "off":
        return audio
    wf = waveform.detach().to("cpu").float()[0]  # [C, S]
    total = int(wf.shape[-1])
    hop = max(1, int(sr * 0.005))
    win = max(1, int(sr * 0.010))
    n = (total - win) // hop
    if n < 5:
        return audio
    mono = wf.mean(dim=0).numpy()
    # 谷判定用窗口峰值（非 RMS）：真数字静音（峰值≈0）与含噪底（峰值高于
    # 阈值）在此指标下天然分层——RMS 会被低电平能量糊掉分层。
    peak_win = np.array([np.max(np.abs(mono[i * hop:i * hop + win])) for i in range(n)])
    silent = peak_win <= 0.005
    spans_sorted = sorted((max(0, a), min(total, b)) for a, b in shot_spans if b > a)
    margin = int(0.04 * sr)

    def in_span(a, b):
        return any(a >= s0 + margin and b <= s1 - margin for s0, s1 in spans_sorted)

    min_run = max(3, int(0.025 / 0.005))   # ≥25ms（hop 粒度）
    fade = max(2, int(0.050 * sr))         # 边缘缓坡 50ms（广播切点级：响→渐弱→短停→渐起，无阶跃无急促）
    edge_gate = 0.005                      # 沿 8ms 内峰值超过它才算「有声边」

    valleys = []
    i = 0
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            if j - i >= min_run:
                s0 = i * hop
                s1 = min(total, (j - 1) * hop + win)
                if in_span(s0, s1):
                    valleys.append((s0, s1))
            i = j
        else:
            i += 1
    if not valleys:
        return audio

    # 沿软化：谷两边缘各 8ms 线性渐变（只在边缘确有可听内容时应用）。
    # 时长不变、谷内零改动、时间线不变 → 相邻谷互不影响。
    cleaned = wf.clone()
    touched = 0
    _prev_s1 = -total  # 上一谷右沿（R2 反查：A#8 残余根治——左沿长度再钳到
    # 与上一谷的间隔：左沿绝不越入上一谷自身跨度（谷体会被清零重填，越入
    # 本无害；可听的重叠只在两谷之间的间隙里）。间隙 ≲80ms（双 40ms 渐变
    # 上限）时两沿仍可在间隙内部分重叠——谷间突发的上坡×下坡双重乘法衰减
    # 在 gap≳80ms 时才完全消除）
    for s0, s1 in valleys:
        # edge_gate 读原始 wf（R1-A #8：读 cleaned 会吃到前谷已衰减的电平，
        # 顺序处理污染门判定）；fade 端点钳到 margin（R1-A #9：fade 50ms >
        # margin 40ms，不钳会越出镜跨度 ≤10ms，违背作用域声明）。
        f0 = min(fade, s0, margin, s0 - _prev_s1)
        if f0 >= 2 and float(np.max(np.abs(wf[:, s0 - f0:s0].numpy()))) > edge_gate:
            ramp = np.linspace(1.0, 0.0, f0, dtype=np.float32)[None, :]
            cleaned[:, s0 - f0:s0] *= torch.from_numpy(ramp)
            touched += 1
        f1 = min(fade, total - s1, margin)
        if f1 >= 2 and float(np.max(np.abs(wf[:, s1:s1 + f1].numpy()))) > edge_gate:
            ramp = np.linspace(0.0, 1.0, f1, dtype=np.float32)[None, :]
            cleaned[:, s1:s1 + f1] *= torch.from_numpy(ramp)
            touched += 1
        _prev_s1 = s1
    # v5 谷内填充（2026-11-27 根治）：数字零在连续音频中 = 剪辑痕迹（真录音
    # 永远有底噪）。以 -50dBFS 房间底噪（1ms 低通白噪声，去嘶嘶感→闷远音色）
    # 填充谷内，听感从「音频故障」变为「短暂安静」。确定性（位置种子）。
    fill_rms = 0.003   # ≈ -50dBFS：低于所有语音/笑声 20dB+，但高于数字零
    for s0, s1 in valleys:
        vlen = s1 - s0
        if vlen <= 0:
            continue
        gen = torch.Generator()
        gen.manual_seed(s0)
        noise = torch.randn(wf.shape[0], vlen, generator=gen)
        k = max(1, int(0.001 * sr))
        noise = torch.nn.functional.avg_pool1d(
            noise.unsqueeze(1), kernel_size=k, stride=1, padding=k // 2
        ).squeeze(1)[..., :vlen]
        cur_rms = float(torch.sqrt(torch.mean(noise ** 2) + 1e-12))
        noise *= fill_rms / max(cur_rms, 1e-12)
        cleaned[:, s0:s1] = noise.to(device=cleaned.device, dtype=cleaned.dtype)
    logging.info("[LKH3] mute-valley edge softening: %d digital mute valleys (%d edges) softened + noise-floor fill (duration unchanged)",
                 len(valleys), touched)
    return {**audio, "waveform": cleaned.unsqueeze(0)}


def _decode_audio_in_chunks(audio_vae, audio, chunk_steps, ov_steps):
    """BigVGAN 整段解码的激活 ∝ 时长（数 GB 级尖峰，长片必炸）——按时间块
    解码、保留块内主体、丢弃向前后各 ov_steps 的上下文边（上下文边 0.2s ≫
    卷积感受野，块内保留区与整段解码一致；边界 ±残留差异为浮点噪声量级）。
    尾部应用与 vae_decode_audio 相同的整段 std 归一化，返回同构的
    {"waveform": [1, C, S] fp32, "sample_rate": int}。"""
    total = int(audio.shape[-1])
    parts = []
    spp = None  # 每 latent 步的波形样本数（实测）
    start = 0
    sample_rate = int(getattr(audio_vae, "audio_sample_rate_output",
                              getattr(audio_vae, "audio_sample_rate", 44100)))
    # inference_mode：纯推理解码不需要 autograd 记账——开着会让激活显存翻倍
    # （2 分钟整段音频解码曾因此 OOM，并触发 comfy 的 tiled 回退二次崩溃）。
    with torch.inference_mode():
        while start < total:
            a = max(0, start - ov_steps)
            b = min(total, start + chunk_steps + ov_steps)
            wf = audio_vae.decode(audio[..., a:b]).movedim(-1, 1)[0]  # [C, S]
            if spp is None:
                spp = wf.shape[-1] / max(1, b - a)
            keep0 = int(round(start * spp))
            keep1 = int(round(min(total, start + chunk_steps) * spp))
            s0 = keep0 - int(round(a * spp))
            s1 = keep1 - int(round(a * spp))
            parts.append(wf[:, max(0, s0):max(0, s1)].clone())
            start += chunk_steps
    waveform = torch.cat(parts, dim=-1).unsqueeze(0)  # [1, C, S]
    # 与 vae_decode_audio 尾部相同的整段 std 归一化（分块产物 cat 之后再做，
    # 语义与整段解码完全一致）。
    std = torch.std(waveform, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    waveform = waveform / std
    return waveform, sample_rate


# ── 声音锚（音频版的锐度锚）与静音门 ──────────────────────────────────────
# 上一镜音频的最响窗解码为附加参考音频，给下一镜的生成一个显式的声音身份
# 样本（音色/声场），压制重跑 take 与续拍镜头的音色漂移。与锐度锚同构：
# 内容来自上游真实产物，子集跑与整片跑逐位一致。

# 静音门阈值（原始解码刻度的 dBFS）：低于它视为停顿/静音——声音锚不注入
# （静音参考没有身份信息）、治愈尾窗不钉扎（台词跨镜，钉扎会把旧句尾硬焊
# 进新句）。原始刻度 = 未做整段 std 归一化的 VAE 原生输出——归一化会把轻
# 声段放大到统一响度、破坏绝对门限，故门控与身份样本都用原始刻度。
# 实测校准点：听感判「停顿」的边界若误判，只改这一个数。
# 边界语义（R2 深审修正固化）：锚扫描提前停与锚最终放行（本文件）共用
# 「>= 判有声」；治愈尾窗钉扎取【反号】——静音才钉（见 heal_pin_foot）。
# 恰好 -45.0 一致判「有声」（三处同号，钉扎侧等效「不钉」）。
AUDIO_SILENCE_DB = -45.0


def heal_pin_foot(tail_db: float, *, probe_ok: bool) -> bool:
    """治愈尾窗钉扎判定：尾窗【静音】才钉回锚点。

    静音 = 与锚点尾可无损对齐（silence==silence），钉扎保持 carry_tail 逐位
    → 本镜键/台账/下游键全稳，级联在此收敛；尾窗有声（台词跨镜）不钉扎——
    钉扎会把旧句尾位级焊进新音频（可闻截句伪影，设计明令禁止），缝顺延下一镜。
    R2 深审：上线实现曾写成 >=（响才钉），与 5 处设计口径反义——探测失败
    （probe_ok=False）一律不钉扎。"""
    if not probe_ok:
        return False
    return tail_db < AUDIO_SILENCE_DB
# 声音锚窗口：160 音频步 ≈ 4s；从尾部向前最多扫 3 窗，取 RMS 最高的一窗
# （台词通常不贴镜尾，尾窗静音时向前找最近的说话段）。已知取舍：参考窗最远
# 覆盖末 480 步，超出 carry 哈希的 36 步尾窗口径——锚【内容】不进缓存键
# （键只记开关布尔，与锐度锚图同款语义），仅当缓存整体重建（同键 miss 重采）
# 时锚内容才可能变，属「同键内容非键纯函数」的已知重建分歧，不做键化。
AUDIO_ANCHOR_WINDOW_STEPS = 160
AUDIO_ANCHOR_MAX_WINDOWS = 3


def audio_rms_db(waveform: torch.Tensor) -> float:
    """波形 [C,S]（或 [1,C,S]）的 RMS 电平（dBFS，原始刻度）。全零 → -120。"""
    flat = waveform.detach().to("cpu").float().reshape(-1)
    rms = torch.sqrt(torch.mean(flat * flat)).item() if flat.numel() else 0.0
    if rms != rms:  # NaN 波形（数值异常）→ 视为最响（+inf）：锚扫描继续回看、
        rms = float("inf")  # 治愈静音门不钉扎——不可测 ≠ 静音，别靠 max 实参顺序侥幸
    return max(-120.0, 20.0 * math.log10(max(rms, 1e-6)))


def decode_audio_tail(audio_vae, audio_latent: torch.Tensor, steps: int):
    """解码音频 latent 的末窗（原地切片，不复制整镜）→ {"waveform","sample_rate"}。

    返回【原始刻度】波形（不做 std 归一化）：本函数服务于静音门与声音锚，
    两者都要绝对电平可比；播放侧归一化是解码输出路径的事（_decode_audio_in_chunks）。
    device/dtype 不预搬：comfy VAE.decode 内部对输入统一 to(device, vae_dtype)，
    与包内其余解码调用同款。"""
    total = int(audio_latent.shape[-1])
    if total < 1:
        raise ValueError("decode_audio_tail: empty audio latent")
    steps = min(int(steps), total)
    with torch.inference_mode():
        wf = audio_vae.decode(audio_latent[..., total - steps:]).movedim(-1, 1)[0]
    sample_rate = int(getattr(audio_vae, "audio_sample_rate_output",
                              getattr(audio_vae, "audio_sample_rate", 44100)))
    return {"waveform": wf.detach().to("cpu").float().unsqueeze(0), "sample_rate": sample_rate}


def voice_anchor_audio(audio_vae, prev_audio_latent: torch.Tensor):
    """上一镜音频的「声音锚」参考：末尾最多 3 窗内 RMS 最高的窗。

    返回 {"waveform","sample_rate"} 或 None（无可用 latent / 全程低于静音门）。
    台词通常不贴镜尾（边界落停顿是期望纪律），故从尾向前扫——找到最近的
    说话段即停（更早的窗不扫，扫满只费解码时间不改善身份代表性）。"""
    if not isinstance(prev_audio_latent, torch.Tensor) or prev_audio_latent.ndim != 4:
        return None
    total = int(prev_audio_latent.shape[-1])
    if total < 1:
        return None
    best = None
    for window in range(AUDIO_ANCHOR_MAX_WINDOWS):
        end = total - window * AUDIO_ANCHOR_WINDOW_STEPS
        if end <= 0:
            break
        start = max(0, end - AUDIO_ANCHOR_WINDOW_STEPS)
        audio = decode_audio_tail(audio_vae, prev_audio_latent[..., :end], end - start)
        db = audio_rms_db(audio["waveform"])
        if best is None or db > best[0]:
            best = (db, audio)
        if db >= AUDIO_SILENCE_DB:
            break  # 找到说话段即停
    if best is None or best[0] < AUDIO_SILENCE_DB:
        return None
    return best[1]


# ---------------------------------------------------------------- 写入替身
# 整片单次 decode_temporal + 输出缓冲替身：decode_temporal 对缓冲的全部操作 =
# 读 dec.shape[2] 与 dec[:, :, w:w+n, :, :].copy_(finalize 后的 fp32 part)
# （顺序、一次性、从不回读）。替身实现这两个接口，把每个写块立即转 uint8 喂给
# frame_consumer —— RAM = 一个写块，而解码环境（显存请求、装载、tiled 分块决策）
# 与用户实测不闪的整片官方路径完全相同：全局 chunk 格纹一字不差。


# AV解码 出帧/落盘策略：整片张量路径的输出缓冲 = 帧数×H×W×3×fp32。缓冲超过
# 上限（默认 2 GiB，环境变量 LKH3_AV_TENSOR_LIMIT 字节可调）时自动切换替身
# 流式落盘——解码数值与张量路径逐位一致（test_decode_sink 钉死），只是交付
# 形态不同。MODE 三值：auto=按缓冲判定；tensor=强制出帧；file=强制落盘。
DEFAULT_TENSOR_LIMIT = 2 << 30


def _av_decode_plan(video_vae, video):
    model = getattr(video_vae, "first_stage_model", None)
    if model is None or not callable(getattr(model, "decode_output_shape", None)):
        raise ValueError("AV Decode requires the MiniMax H3 video VAE of this pack (with the decode_output_shape protocol).")
    shape = (1, int(video.shape[1]), int(video.shape[2]), int(video.shape[3]), int(video.shape[4]))
    out = model.decode_output_shape(shape)
    total, out_h, out_w = int(out[2]), int(out[3]), int(out[4])
    buffer_bytes = total * out_h * out_w * 3 * 4  # fp32 中间缓冲（官方张量路径的形态）
    return total, out_h, out_w, buffer_bytes


def _choose_decode_mode(mode: str, buffer_bytes: int) -> str:
    import os as _os
    raw = _os.environ.get("LKH3_AV_TENSOR_LIMIT")
    limit = DEFAULT_TENSOR_LIMIT
    if raw:
        try:
            limit = int(raw)
        except ValueError:
            logging.warning(
                "[LKH3] LKH3_AV_TENSOR_LIMIT=%r is not an integer; falling back to the default %d bytes",
                raw, DEFAULT_TENSOR_LIMIT,
            )
    # limit ≤ 0 = 不设张量上限（auto 恒走流式落盘）——合法的强制落盘用法
    # 值同时接受旧中文画布值（2026-12-04 combo 值英文化后的存量 widgets_values）
    m = str(mode or "")
    if m.startswith(("张量", "Tensor")):
        return "tensor"
    if m.startswith(("落盘", "Disk")):
        return "file"
    return "tensor" if buffer_bytes <= limit else "file"


def _stall_timeout_default(value=None):
    """stall_timeout 缺省解析：LKH3_STALL_TIMEOUT 环境变量可调（秒，下限 30）。
    300s 守卫的误杀面 = 单帧摄入 >300s（约 0.13 帧/秒 @608x1056）——病态慢
    环境的逃生舱；正常环境（NVENC/libx264 veryfast 远快于此）勿动。"""
    if value is not None:
        return float(value)
    raw = os.environ.get("LKH3_STALL_TIMEOUT")
    if raw:
        try:
            return max(30.0, float(raw))
        except ValueError:
            logging.warning("[LKH3] LKH3_STALL_TIMEOUT=%r is not a number, falling back to 300s", raw)
    return 300.0


# NVENC 可用性探测结果缓存（进程级）：探测 = 跑一次 0.2s 的黑帧硬编，
# 编译带 nvenc + 驱动可用 + 会话能开 三者齐备才算可用。落盘分支的编码是
# 流水（帧边解边喂，无法中途换编码器），必须预先确定——不能编码失败再回退。
_NVENC_PROBE: dict[str, bool] = {}


def _video_encoder_args(ffmpeg: str, encoder: str, crf: int) -> tuple[list[str], str]:
    """按用户选择返回视频编码参数段；nvenc 不可用（探测失败）时回退
    libx264 并告警（进程级一次）。返回 (args, 实际使用的编码器名)。"""
    if str(encoder or "").startswith("h264_nvenc"):
        if _NVENC_PROBE.get(ffmpeg) is None:
            _reason = None
            try:
                import subprocess as _sp
                probe = _sp.run(
                    [ffmpeg, "-v", "error", "-f", "lavfi",
                     "-i", "color=black:s=256x256:d=0.2:r=24",
                     "-c:v", "h264_nvenc", "-preset", "p4",
                     "-rc", "vbr", "-cq", "18", "-b:v", "0",
                     "-f", "null", "-"],
                    stdin=_sp.DEVNULL, stdout=_sp.DEVNULL, stderr=_sp.PIPE,
                    timeout=30,
                )
                _NVENC_PROBE[ffmpeg] = (probe.returncode == 0)
                if not _NVENC_PROBE[ffmpeg]:
                    _reason = "ffmpeg built without nvenc / driver missing / session limit"
            except Exception as exc:  # noqa: BLE001 — 探测任何异常都按不可用
                _NVENC_PROBE[ffmpeg] = False
                _reason = f"probe error ({exc})"
            if _reason:
                logging.warning(
                    "[LKH3] h264_nvenc unavailable (%s) — falling back to libx264 CPU encoding.", _reason
                )
        if _NVENC_PROBE[ffmpeg]:
            # -cq 语义近似 x264 的 -crf（同值画质略有差异）；-b:v 0 = 纯质量模式
            return (["-c:v", "h264_nvenc", "-preset", "p4",
                     "-rc", "vbr", "-cq", str(int(crf)), "-b:v", "0"], "h264_nvenc")
        return (["-c:v", "libx264", "-preset", "veryfast",
                 "-crf", str(int(crf))], "libx264")
    return (["-c:v", "libx264", "-preset", "veryfast",
             "-crf", str(int(crf))], "libx264")


def _head_trim_from_layout(av_latent) -> tuple[int, int]:
    """读取单镜 run 的头裁剪标记（run_long_video 的整窗输出）：返回
    (头视频帧数, 头音频 latent 步数)。无标记返回 (0, 0)——多镜/外来 latent。"""
    layout = av_latent.get("lk_layout") or {}
    trim = layout.get("head_trim") or {}
    try:
        ht_f = max(0, int(trim.get("video_frames") or 0))
        ht_a = max(0, int(trim.get("audio_steps") or 0))
    except (TypeError, ValueError):
        return 0, 0
    return ht_f, ht_a


def _head_audio_samples(total_audio_steps: int, wave_len: int, head_steps: int) -> int:
    """头音频步数 → waveform 采样数（按整窗比例换算，无需知道确切步率）。"""
    if head_steps <= 0 or total_audio_steps <= 0 or wave_len <= 0:
        return 0
    return min(wave_len, int(round(wave_len * head_steps / total_audio_steps)))


def _node_hidden(cls) -> tuple[object, object]:
    """V3 hidden 读取：输出节点的 prompt/extra_pnginfo 由执行器注入类属性
    cls.hidden（HiddenHolder）——不走 execute kwargs（V1 语义）。"""
    hidden = getattr(cls, "hidden", None)
    if hidden is None:
        return None, None
    return getattr(hidden, "prompt", None), getattr(hidden, "extra_pnginfo", None)


def _save_workflow_png(path: str, frame_u8, prompt, extra_pnginfo) -> bool:
    """伴生工作流图：成片首帧画面 + PngInfo 嵌完整工作流（prompt = API 格式，
    workflow = 画布格式）——拖入 ComfyUI 即可恢复并复用该视频的生成工作流。
    写入失败不影响出片（告警不抛）。"""
    try:
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        img = Image.fromarray(frame_u8)
        meta = PngInfo()
        if prompt is not None:
            meta.add_text("prompt", json.dumps(prompt))
        if isinstance(extra_pnginfo, dict):
            for key, value in extra_pnginfo.items():
                if isinstance(value, (dict, list)):
                    meta.add_text(key, json.dumps(value))
        img.save(path, pnginfo=meta)
        return True
    except Exception as exc:  # noqa: BLE001 — 元数据图失败不影响出片
        logging.warning("[LKH3] companion workflow graph write failed (%s): %s",
                        os.path.basename(path), exc)
        return False


class _DecodeSinkView:
    def __init__(self, sink, start, frames):
        self._sink = sink
        self._start = int(start)
        self._frames = int(frames)

    def copy_(self, part, non_blocking=False):
        if self._frames > 0 and part is not None:
            if int(part.shape[2]) != self._frames:
                raise RuntimeError(
                    f"DecodeSink: written chunk frame count {int(part.shape[2])} does not match the requested {self._frames} "
                    "(outside the decode protocol; refusing misaligned delivery)")
            self._sink._emit(part, self._start)
        return self

    def __setitem__(self, key, value):
        self.copy_(value)
        return self


class _DecodeSink:
    """decode 缓冲替身 → 后台交付。写块从解码循环到达时只做一次 D2H 拷贝，
    像素转换（permute/clamp/uint8）与 on_part 交付在【单一后台工作线程】FIFO
    完成——解码线程立即回去喂下一块，GPU 不再在 CPU 转换期间闲置
    （2026-11-21 解码提速：每块 ~130MB fp32 的三次内存遍历移出解码热路径）。

    背压与失败语义（与 _BackgroundEncode 同哲学）：有界队列把慢编码器的压力
    传导回解码循环而不是无界吃 RAM；工作线程死亡（交付失败）经 _enqueue 的
    死亡轮询升格为解码循环内的异常，绝不在死消费者上永久阻塞；finish() 排空
    后才返回（返回时承诺不变：全部帧已交 on_part）；abort() 排空丢弃并收线程，
    供错误路径清理。"""

    _FEED_DONE = object()

    def __init__(self, total_frames, channels, height, width, on_part,
                 queue_depth=3, stall_timeout=None, health=None):
        self._total = int(total_frames)
        self._channels = int(channels)
        self._height = int(height)
        self._width = int(width)
        self._on_part = on_part
        self.shape = torch.Size((1, self._channels, self._total, self._height, self._width))
        self._stall_timeout = _stall_timeout_default(stall_timeout)
        # 健康探针（2026-11-21 残余#2）：每块到达时先问一次下游死活——消费者
        # 死亡的检测从「队列填满后 ≤3 块」收紧到 ≤1 块，失败路上少烧 GPU。
        self._health = health
        # 队列深度 3 ≈ 3 个写块的 fp32 中间体：一跑 608x1056 每块 ~125MiB
        # （≈375MiB）；2x 精修 1216x2112 每块 ~500MiB（≈1.5GiB）——慢编码器时
        # 封顶 RAM，快编码器时不构成瓶颈。
        self._queue = queue.Queue(maxsize=queue_depth)
        self._worker_error = None
        self._aborted = False
        self._worker = threading.Thread(target=self._convert_loop, daemon=True)
        self._worker.start()

    def _convert_loop(self):
        try:
            while True:
                item = self._queue.get()
                if item is self._FEED_DONE:
                    break
                part, start = item
                # inference_mode：part 是解码线程 inference 态产出的 inference
                # 张量，inplace clamp 在普通态会抛——转换必须同态执行。mul_/round_
                # 原地等效（part 为本块独占张量，copy_ 后模型不复用），省一块
                # fp32 中间分配（2x 精修下每块省 ~0.5GiB 瞬态）。
                with torch.inference_mode():
                    x = part[0].permute(1, 2, 3, 0).clamp_(0.0, 1.0)
                    x.mul_(255.0).round_()
                    frames = x.to(torch.uint8).numpy()
                self._on_part(frames, int(start))
        except BaseException as exc:  # noqa: BLE001 — 记录一切（含 SystemExit）：
            # 只记 Exception 会让 BaseException 静默杀死 worker 而 finish() 假成功
            # （「返回=全部帧已交」承诺的唯一洞），mp4 会无声缺帧。
            self._worker_error = exc

    def _enqueue(self, item):
        # 停滞守卫：解码中途下游假死（活着不取帧）时，model.decode 永不返回、
        # finish 的守卫够不着——此处必须有界（复审建议#1 的 sink 侧半边）。
        stall_since = time.time()
        while True:
            if self._worker_error is not None:
                raise RuntimeError(f"Decode delivery thread failed: {self._worker_error}")
            if self._aborted:
                raise RuntimeError("DecodeSink was aborted; refusing to deliver further")
            try:
                self._queue.put(item, timeout=0.5)
                return
            except queue.Full:
                if time.time() - stall_since > self._stall_timeout:
                    self.abort()
                    raise RuntimeError(
                        f"Decode delivery stalled for over {int(self._stall_timeout)}s (did the consumer stop taking frames?)")
                continue

    def finish(self):
        """排空交付线程后返回。等待有界（300s，同 _BackgroundEncode.finish 的
        停滞守卫哲学）：下游消费者假死（进程活着但停止取帧）时，DONE 入队与
        join 都会在期限内升格为异常，绝不挂死节点。"""
        deadline = time.time() + self._stall_timeout
        while True:
            if self._worker_error is not None:
                raise RuntimeError(f"Decode delivery thread failed: {self._worker_error}")
            try:
                self._queue.put(self._FEED_DONE, timeout=1.0)
                break
            except queue.Full:
                if time.time() > deadline:
                    self.abort()  # 自救先行：排空+收线程，非 _BackgroundEncode
                    # 消费者复用本 sink 时也不留悬挂线程（复审建议#3）
                    raise RuntimeError(
                        f"Decode delivery stalled for over {int(self._stall_timeout)}s (did the consumer stop taking frames?)"
                    )
        while self._worker.is_alive():
            self._worker.join(timeout=1.0)
            if time.time() > deadline:
                self.abort()
                raise RuntimeError(
                    f"Decode delivery thread stalled for over {int(self._stall_timeout)}s (did the consumer stop taking frames?)"
                )
        if self._worker_error is not None:
            raise RuntimeError(f"Decode delivery thread failed: {self._worker_error}")

    def abort(self):
        self._aborted = True
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(self._FEED_DONE)
        except queue.Full:  # 队列已被排空，此分支不可达；防御深度参数被改
            pass
        self._worker.join(timeout=10)

    def __getitem__(self, item):
        # decode_temporal：dec[:, :, w:w+n, :, :]（5 元组）；decode_noncausal：
        # dec[i:i+1, :, f0:f0+n]（3 元组）与 dec[i:i+1]（单 slice）。其余形态
        # （负步长/负起点/整数索引）不受支持，显式报错。
        t = None
        if isinstance(item, tuple) and len(item) >= 3 and isinstance(item[2], slice):
            t = item[2]
        elif isinstance(item, slice):
            t = item
        if t is None or t.step is not None:
            raise RuntimeError("DecodeSink: unexpected buffer access shape (outside the decode protocol)")
        start = 0 if t.start is None else int(t.start)
        stop = self._total if t.stop is None else int(t.stop)
        if start < 0 or stop < start:
            raise RuntimeError(f"DecodeSink: unsupported buffer slice [{start}:{stop}]")
        return _DecodeSinkView(self, start, max(0, min(stop, self._total) - start))

    def copy_(self, dec, non_blocking=False):
        # decode 的 T==1 still 分支（output_buffer.copy_(dec)）。分镜/长片 latent
        # 恒 T>=2 走不到这里；实现仅为协议完备性。
        self._emit(dec.detach(), 0)
        return self

    def _emit(self, part, start):
        # part: [B,C,F,H,W] fp32，已 _finalize_pixels（像素反归一 + clamp [0,1]）。
        # D2H 拷贝必须在解码线程（CUDA 上下文）；转换与交付在工作线程。
        if self._health is not None:
            self._health()  # 消费者死亡即刻升格（探针内 raise）
        x = part.detach()
        if x.device.type != "cpu":
            x = x.to("cpu", torch.float32)
        else:
            # CPU part 原地入队会有竞态面（R1 深审防御）：工作线程对它做
            # in-place permute/clamp_/mul_，若 CPU-VAE offload 的 decode_temporal
            # 复用输出缓冲，会与解码线程下一块写入相撞——clone 解耦（CUDA
            # 路径的 D2H 本就是拷贝，此分支不增加常态成本）。
            x = x.clone()
        self._enqueue((x, int(start)))


def _decode_streaming(video, video_vae, on_frames, health=None):
    """整片单次 decode_temporal + 写入替身。解码环境（load_models_gpu 的显存
    请求、装载模式、tiled 分块决策）与整片官方路径完全相同——A/B 实测不闪的
    数值环境。帧 finalize 后立即经 on_frames(frames_u8, start) 交出。
    health（可选零参探针）：每块到达时调用，死亡即刻升格——失败检测从
    「队列填满后 ≤3 块」收紧到 ≤1 块（2026-11-21 残余#2）。"""
    model = getattr(video_vae, "first_stage_model", None)
    if model is None or not callable(getattr(model, "decode", None)):
        raise ValueError("Streaming decode requires the MiniMax H3 video VAE of this pack.")
    if getattr(model, "noncausal", False):
        # Sol 系非因果解码器的缓冲访问形态（单 slice / 3 元组）不在替身协议内，
        # 且整 clip 一次前向的语义本就不该切——受控报错引导走张量路径。
        raise ValueError(
            "The current video VAE is a non-causal (Sol-family) decoder and does not support the sink streaming path — "
            "Set decode_mode to Tensor (force frames), or switch to the causal H3 video VAE."
        )
    _c, _t, _h, _w = (int(video.shape[1]), int(video.shape[2]),
                      int(video.shape[3]), int(video.shape[4]))
    plan_shape = (1, _c, _t, _h, _w)
    total = int(model.decode_output_shape(plan_shape)[2])
    sink = _DecodeSink(total, _c, _h, _w, on_frames, health=health)
    memory_used = video_vae.memory_used_decode(plan_shape, video_vae.vae_dtype)
    with comfy.model_prefetch.pause_malloc_graph():
        model_management.load_models_gpu(
            [video_vae.patcher], memory_required=memory_used,
            force_full_load=bool(video_vae.disable_offload),
        )
    try:
        with comfy.model_management.cuda_device_context(video_vae.device), torch.inference_mode():
            z = video.to(device=video_vae.device, dtype=video_vae.vae_dtype)
            model.decode(z, output_buffer=sink)
    except BaseException:
        sink.abort()  # 工作线程收尾先行——encoder abort 由调用方的错误路径做
        raise
    # finish（排空交付线程）：返回时全部帧已交 on_frames——调用方的 handle.finish
    # （等 ffmpeg moov）语义依赖这一点。
    sink.finish()
    return total


# ---------------------------------------------------------------- 逐镜帧缓存臂
# 出片导出按镜命中解码帧缓存（2026-11-27 基石实验 v4/v5 逐位认证，
# tools/exp_slice_decode_equiv.py；2026-12-03 全局相位补差 v6 认证，
# tools/exp_frame_cache_phase2.py）：decode_temporal 逐块（5 token/块，窗口
# 7=5+2 overlap）解码+跨块 blend → 独立解码须补齐「首块 blend 伙伴（前镜尾
# 上下文）+ 末块前瞻（后镜头 5t）」且切片起点落在全局 ≡0 块网格相位上，
# 两端上下文帧裁掉后与整片嵌入 uint8 逐位相等；首跨度整窗（head_trim 裁
# 22 帧）与末跨度「缺哪侧省哪侧」边缘协议已认证。真实成片首镜 ≡2（carry
# 头）→ 全部内点镜起点 vo≡2——prev 上下文补 2t 把切片起点拉回全局 ≡0
# （dv2，见 _frame_cache_plan 内注释）。
# 停用面（整片回退，升级零失效）：layout 无章（旧工作流/审片切片/一跑缓存
# 关闭）、LK_FRAME_CACHE=0、任一跨度几何不可认证（相位 ∈{1,3,4} 防御/键缺
# 失/补相上下文放不下/无上下文可前置）——绝不与整片解码混跑（逐位一致是
# 唯一交付承诺）。

_FRAME_CTX_HEAD = 10   # 前镜尾基础上下文 token 数（内点相位 2 时 +2=12 补相；
                       # 调此值必须翻 bundle.FRAME_CACHE_VERSION）
_FRAME_CTX_TAIL = 5    # 后镜头上下文 token 数（≥ token_overlap=2；≡0 mod 5）


def _aligned_ctx(want: int, have: int) -> int:
    """上下文 token 量：want 与 have 取小后向下取到 5 的倍数（保持块相位）。"""
    return (max(0, min(int(want), int(have))) // 5) * 5


def _frame_cache_plan(av_latent, video, head_trim_frames):
    """构建逐镜帧缓存计划；不可认证返回 None（调用方走原整片解码）。
    每个 span：{order, key12, vo, vt, prev_t, next_t, head_cut, span_frames}——
    协议解码输入=video[..., vo-prev_t : vo+vt+next_t]，交付帧=解码产物
    [head_cut : head_cut+span_frames]。"""
    if os.environ.get("LK_FRAME_CACHE", "").strip().lower() in ("0", "off", "false"):
        return None
    layout = (av_latent.get("lk_layout") if isinstance(av_latent, dict) else None) or {}
    bundle_dir = layout.get("bundle_dir")
    entries = layout.get("segments") or []
    if not isinstance(bundle_dir, str) or not bundle_dir or not entries:
        return None
    if any(not isinstance(e, dict) or not e.get("key") for e in entries):
        return None
    # layout 与张量同口径（offset 单调拼满整张量）——否则外来/畸形，回退
    _off = 0
    for e in entries:
        try:
            if int(e["video_offset"]) != _off:
                return None
            _off += int(e["video_tokens"])
        except (KeyError, TypeError, ValueError):
            return None  # 外来/畸形条目（R1-A #7：兑现注释承诺的回退，防 KeyError 崩节点）
    if _off != int(video.shape[2]):
        return None
    spans = []
    n = len(entries)
    for i, e in enumerate(entries):
        vo, vt = int(e["video_offset"]), int(e["video_tokens"])
        if vt < 1:
            return None
        first, last = i == 0, i == n - 1
        if vt % 5 == 2 and first:
            # 首跨度整窗（带 carry 头）：交付帧从 head_trim 裁头处起
            hc = int(head_trim_frames or 0)
        elif vt % 5 == 0:
            if first and int(head_trim_frames or 0) > 0:
                return None  # 裁剪跨度带裁头标记：认证协议未覆盖的矛盾形态
            hc = 0
        else:
            return None  # 网格不变量之外的相位形态，不认证
        # 全局相位补差（2026-12-03 v6 实验逐位认证，翻 dv2）：真实成片首镜
        # ≡2（carry 头整窗）→ 全部内点镜起点 vo%5=2——前置上下文须吸收相位
        # 把切片起点拉回全局 ≡0（块网格与整片 decode_temporal 同相；切片长
        # 随之 ≡2 mod 5 = 尾无 pad、末窗恰好整窗）。prev_t=10+p：p=0 与 v4
        # 认证逐字节同构；p=2 → 12t，head_cut=frames(12)=39 自动多裁 5 帧
        # （帧数公式按 token 逐个计 1/4/4/4/4，天然相位感知）；其余相位
        # （1/3/4——现形态门下前缀和不可达，防御未来形态门放宽）回退整片。
        _p = vo % 5
        if not first and _p not in (0, 2):
            return None
        if first:
            prev_t = 0
        elif _p == 2:
            if int(entries[i - 1]["video_tokens"]) < _FRAME_CTX_HEAD + 2:
                return None  # 前镜放不下 12t 补相上下文（≡2 前置不可缩到 10t）
            prev_t = _FRAME_CTX_HEAD + 2
        else:
            # p=0 补相上下文恒 10t（=v4/v5/v6 认证语料的唯一形态）；前镜
            # 5-9t 时 _aligned_ctx 会缩到 5t——机制上应逐位成立但从未进认证
            # 语料，宁回退整片不赌未认证解码（2026-12-04 深审收紧）。
            if int(entries[i - 1]["video_tokens"]) < _FRAME_CTX_HEAD:
                return None
            prev_t = _FRAME_CTX_HEAD
        next_t = 0 if last else _aligned_ctx(_FRAME_CTX_TAIL, int(entries[i + 1]["video_tokens"]))
        if not first and prev_t == 0:
            return None  # 前镜过短无 blend 伙伴可前置——首块帧不可认证
        if not last and next_t == 0:
            return None  # 后镜过短无前瞻可后置——末块窗口截断，不可认证
        key12 = bundle_mod.frame_cache_key(
            str(e["key"]),
            str(entries[i - 1]["key"]) if i > 0 else "",
            str(entries[i + 1]["key"]) if i < n - 1 else "",
            int(video.shape[3]), int(video.shape[4]),
            head_trim_frames=(hc if first else 0),
        )
        _span_frames = _pixel_frames_from_latent_t(vt) - (hc if first else 0)
        if _span_frames <= 0:
            return None  # 裁头量吃光整跨度=畸形/手改 layout，不认证（防短 mp4）
        spans.append({
            "order": i, "key12": key12, "vo": vo, "vt": vt,
            "prev_t": prev_t, "next_t": next_t,
            # 解码产物中本镜首帧位置：内点=前置上下文的帧数；首跨度=裁头量
            # （整窗 carry 头在其自身帧内）；末/首≡0 无前置=0
            "head_cut": hc if first else _pixel_frames_from_latent_t(prev_t),
            "span_frames": _span_frames,
        })
    return {"bundle_dir": bundle_dir, "spans": spans}


def decode_av_latent(av_latent: dict, video_vae, audio_vae, frame_consumer=None,
                     frame_health=None, video_span_decoder=None):
    """整片 AV 解码。frame_consumer=None 时走官方整片缓冲路径（返回 fp32 帧）；
    传入 frame_consumer(frames_u8, start_frame) 时走写入替身：整片单次
    decode_temporal（解码环境与官方逐位相同），帧 finalize 后立即流式交出，
    返回 images=None（超长片 RAM=一个写块）。
    video_span_decoder(video, frame_consumer, frame_health)→交付帧数：逐镜
    帧缓存臂（2026-11-27，认证协议见 _frame_cache_plan）——由调用方构建，
    接管视频解码（命中帧缓存/协议解码+落缓存），音频侧与本函数其余逻辑
    （分块解码/内容缓存/起始清理/消音谷修复）完全共用。"""
    ledger = VramLedger("AV decode")
    _t_node = time.perf_counter()
    try:
        video, audio = nested_av_parts(av_latent)
        images = None
        _t_stage = time.perf_counter()
        if frame_consumer is None:
            ledger.begin(
                "video decode (whole film)",
                tokens=int(video.shape[2]) * int(video.shape[3]) * int(video.shape[4]),
            )
            # inference_mode：VAE 权重保持 requires_grad=True，不关 autograd 会让
            # 激活显存翻倍（2 分钟音频整段解码曾因此 OOM）。
            with torch.inference_mode():
                images = video_vae.decode(video)
            ledger.end()
            if images.ndim == 5:
                images = images.reshape(-1, *images.shape[-3:])
            _n_frames = int(images.shape[0])
        elif video_span_decoder is not None:
            # 逐镜帧缓存臂：视频解码由调用方的协议解码器接管（命中读缓存/
            # miss 协议解码+落缓存），交付帧经同一 frame_consumer 流给单遍编码。
            ledger.begin(
                "video decode (per-shot cache)",
                tokens=int(video.shape[2]) * int(video.shape[3]) * int(video.shape[4]),
            )
            try:
                _n_frames = int(video_span_decoder(video, frame_consumer, frame_health))
            finally:
                ledger.end()
        else:
            ledger.begin(
                "video decode (whole-film streaming)",
                tokens=int(video.shape[2]) * int(video.shape[3]) * int(video.shape[4]),
            )
            try:
                _n_frames = _decode_streaming(video, video_vae, frame_consumer, health=frame_health)
            finally:
                ledger.end()
        _v_secs = time.perf_counter() - _t_stage
        logging.info("[LKH3] decode timing: video VAE %.1fs (%d frames, %.1f fps)",
                     _v_secs, _n_frames, (_n_frames / _v_secs) if _v_secs > 0 else 0.0)

        # ── 音频解码：分块（限峰）+ 内容缓存（去重）─────────────────────────
        # v14 两跑拓扑会对同一个音频 latent 解码两次（精修 keep 语义逐位透传
        # 一跑音频）——第二次直接命中缓存复用。缓存存"解码产物、清理之前"，
        # clean_generated_audio_start 仍按现状每次确定性执行。
        audio_steps = int(audio.shape[-1])
        _t_audio = time.perf_counter()
        ledger.begin("audio decode (whole film)", tokens=audio_steps)
        try:
            with torch.inference_mode():
                flat = audio.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()
                cache_key = hashlib.sha256(flat).hexdigest()
            slot_vae = _AUDIO_DECODE_CACHE.get("vae")
            if _AUDIO_DECODE_CACHE["key"] == cache_key and slot_vae is not None and slot_vae() is audio_vae:
                decoded_audio = {
                    "waveform": _AUDIO_DECODE_CACHE["waveform"].clone(),
                    "sample_rate": _AUDIO_DECODE_CACHE["sample_rate"],
                }
                logging.info("[LKH3] audio decode cache hit (reusing the first-pass decode)")
            else:
                if audio_steps > _AUDIO_CHUNK_THRESHOLD:
                    # 长音频：分块解码限峰（整段 BigVGAN 前向的激活随时长线性
                    # 增长，数分钟片会顶出数 GB 尖峰）。
                    waveform, sr = _decode_audio_in_chunks(
                        audio_vae, audio, _AUDIO_CHUNK_STEPS, _AUDIO_CHUNK_OVERLAP
                    )
                    decoded_audio = {"waveform": waveform, "sample_rate": sr}
                else:
                    decoded_audio = vae_decode_audio(audio_vae, {"samples": audio})
                if decoded_audio.get("waveform") is not None:
                    _AUDIO_DECODE_CACHE.update(
                        key=cache_key,
                        vae=weakref.ref(audio_vae),
                        waveform=decoded_audio["waveform"].detach().to("cpu").clone(),
                        sample_rate=int(decoded_audio.get("sample_rate", 32000)),
                    )
        finally:
            ledger.end()
        logging.info("[LKH3] decode timing: audio VAE %.1fs (%d steps)",
                     time.perf_counter() - _t_audio, audio_steps)
        if av_latent.get("gh_h3_audio_mode") in {"native", "reference_only"}:
            _t_clean = time.perf_counter()
            decoded_audio = clean_generated_audio_start(decoded_audio)
            # 数字静音谷沿软化 v3（2026-11-27 根治重构）：H3 生成音频原生的
            # 数字静音谷（99s 实测 66 处）→ 谷两边缘 8ms 渐变去破音。
            # 作用域=layout 段（跨分镜边界的静音是合法剪辑/停顿，不修）。
            _layout_segs = ((av_latent.get("lk_layout") or {}).get("segments") or [])
            if _layout_segs and audio.shape[-1] > 0:
                _scale = decoded_audio["waveform"].shape[-1] / max(1, int(audio.shape[-1]))
                _spans = []
                for _s in _layout_segs:
                    _a = int(round(float(_s.get("audio_offset") or 0) * _scale))
                    _b = int(round((float(_s.get("audio_offset") or 0)
                                    + float(_s.get("audio_steps") or 0)) * _scale))
                    if _b > _a:
                        _spans.append((_a, _b))
                decoded_audio = repair_mute_holes(decoded_audio, _spans)
            logging.info("[LKH3] decode timing: audio head trim %.1fs",
                         time.perf_counter() - _t_clean)

        video_latent = {key: value for key, value in av_latent.items() if key not in {"samples", "noise_mask"}}
        audio_latent = video_latent.copy()
        video_latent["samples"] = video
        audio_latent["samples"] = audio
        masks = av_latent.get("noise_mask")
        if getattr(masks, "is_nested", False):
            video_mask, audio_mask = masks.unbind()
            video_latent["noise_mask"] = video_mask
            audio_latent["noise_mask"] = audio_mask
        return images, decoded_audio, video_latent, audio_latent
    finally:
        # Release temporary decode allocations without unloading VAE models or
        # invalidating tensors that are returned to downstream nodes.
        ledger.end()  # 异常路径也收尾未成对的阶段（台账不丢数据）
        gc.collect()
        model_management.soft_empty_cache()
        ledger.log_summary()


def _resample(waveform: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    if source_rate == target_rate:
        return waveform
    return torchaudio.functional.resample(waveform, source_rate, target_rate)


def _match_channels(waveform: torch.Tensor, target_channels: int) -> torch.Tensor:
    channels = waveform.shape[1]
    if channels == target_channels:
        return waveform
    if channels == 1:
        return waveform.expand(-1, target_channels, -1)
    if target_channels == 1:
        return waveform.mean(dim=1, keepdim=True)
    # For uncommon multichannel inputs, make a deterministic stereo-compatible downmix.
    mono = waveform.mean(dim=1, keepdim=True)
    return mono.expand(-1, target_channels, -1)


def _slice_review_latent(av_latent, rehashed):
    """按 lk_layout 切出所选镜的 video/audio 跨度并按自然顺序拼接 → 审片 latent。

    首 segment（layout.range.start 的镜）若在列且 layout 带 head_trim：裁掉
    头帧/头音频——与正式解码同语义（整窗含续接头）。跨度缺失静默跳过。

    相位修复（2026-11-24 实测定案「一采审片无频闪、二采放大有频闪」）：二采
    臂的跨度经 relay 在 latent 域裁过头（裁剪跨度 video_tokens ≡0 mod 5，铁律
    整窗 ≡2）——独立解码裁剪跨度 = 内容网格相位 2 落在解码相位 0 → 17 帧周期
    频闪（草稿臂单镜 run 输出整窗+head_trim，相位对齐，所以一采无频闪）。修复
    = 仅【第一个追加跨度】为裁剪跨度时，从同一 latent 前置上一镜尾窗（7 token/
    36 音频步）作解码上下文，head_trim 标注「解码后裁头」——与正式解码同一
    代码路径。相位数学（R1 审查证实）：首个上下文 +7≡2 把审片起点抬到 ≡2，
    之后每个裁剪跨度自身 ≡0——全部后续裁剪跨度恒落在 ≡2 = 相位天然正确，
    多块/连续/混合配置全对（初版按每块首前置曾让第 k 块漂到相位 2k = 频闪
    +ghost 双伤，已废）。块间内容不连续（审片章节的固有剪辑），与正式成片
    无涉。返回 (review_latent 或 None, served 镜号列表)。"""
    layout = (av_latent.get("lk_layout") if isinstance(av_latent, dict) else None) or {}
    entries = {int(e["segment"]): e for e in (layout.get("segments") or [])}
    video, audio = nested_av_parts(av_latent)
    first_run_seg = int((layout.get("range") or {}).get("start") or 1)
    vids, auds, served = [], [], []
    review_segments = []
    _rv_off = _ra_off = 0
    first_pinned = False
    for n in sorted(int(x) for x in rehashed):
        e = entries.get(n)
        if e is None:
            logging.warning("[LKH3] draft review: shot %d has no layout span (skipped)", n)
            continue
        vo, vt = int(e["video_offset"]), int(e["video_tokens"])
        ao, at = int(e["audio_offset"]), int(e["audio_steps"])
        # 头裁剪不在 latent 域做：head_trim 的 video_frames 是【像素帧】数，
        # 在 token 维按它切是单位错（22 像素帧 ≈ 7 token，错切 22 token）。
        # carry 头原样保留在跨度里，head_trim 带进审片 layout——委托的
        # AV 解码按像素域裁，与正式解码同一条代码路径（逐位一致）。
        tv = video[..., vo:vo + vt, :, :]
        ta = audio[..., ao:ao + at]
        if int(tv.shape[2]) < 1 or int(ta.shape[-1]) < 1:
            continue
        pinned = False
        if not served and int(vt) % 5 == 0:
            # 审片首跨度为裁剪跨度（≡0 mod 5；整窗恒 ≡2）→ 前置上一镜尾窗
            # 恢复原生网格。仅首个追加跨度前置：后续裁剪跨度凭累计相位自对齐。
            pe = entries.get(n - 1)
            if pe is None:
                # 子集起跑（前镜不在本 layout）：无相位上下文可前置，独立解码
                # 该裁剪跨度内容相位 2 落解码相位 0 = 17 帧周期频闪（R1-C F13
                # 2026-11-27：原实现静默，与接力载入端的明警不对齐）。
                logging.warning(
                    "[LKH3] draft review: shot %d is a trimmed span and the previous shot is not in this layout (subset start) — "
                    "no phase context to prepend; decoding this span standalone may show 17-frame periodic flicker", n)
            if pe is not None:
                pvo, pvt = int(pe["video_offset"]), int(pe["video_tokens"])
                pao, pat = int(pe["audio_offset"]), int(pe["audio_steps"])
                ctx_t = min(CARRY_TOKENS, pvt)
                ctx_a = min(CARRY_AUDIO_STEPS, pat)
                if ctx_t > 0:
                    tv = torch.cat(
                        [video[..., pvo + pvt - ctx_t:pvo + pvt, :, :], tv], dim=2)
                    ta = torch.cat(
                        [audio[..., pao + pat - ctx_a:pao + pat], ta], dim=-1)
                    pinned = True
                    logging.info(
                        "[LKH3] review: shot %d is a trimmed span — prepended shot %d's tail window as decode phase context (head trimmed after decode)",
                        n, n - 1,
                    )
        if not served and pinned:
            first_pinned = True
        vids.append(tv)
        auds.append(ta)
        served.append(n)
        # 审片 layout 带上【拼接后时间线】的逐镜跨度（R1-C F3 2026-11-27）：
        # 消音洞修复按 layout 段划作用域——审片 latent 无 segments 时修复被
        # 跳过，审片信道（本修复的取证信道）与交付信道不一致。含前置上下文
        # 的首跨度整体计入本镜（上下文属解码输入；作用域误差 ≤0.9s 且受
        # 40ms 边距/硬沿门约束）。
        review_segments.append({
            "segment": n,
            "video_offset": _rv_off, "video_tokens": int(tv.shape[2]),
            "audio_offset": _ra_off, "audio_steps": int(ta.shape[-1]),
            "frames": _pixel_frames_from_latent_t(int(tv.shape[2])),
        })
        _rv_off += int(tv.shape[2])
        _ra_off += int(ta.shape[-1])
    if not served:
        return None, []
    review_layout = {"version": 1, "segments": review_segments}
    if served[0] == first_run_seg and layout.get("head_trim"):
        # 本轮首 segment 是审片第一跨度 → carry 头在其窗口头部，
        # head_trim 原样传递（委托解码按像素域裁，与正式解码一致）。
        review_layout["head_trim"] = layout["head_trim"]
    elif first_pinned:
        # 相位上下文前置的首跨度：解码整窗（含上下文头）后裁头——裁剪量与
        # 一跑续接头同源（22 像素帧/36 音频步）。
        review_layout["head_trim"] = {
            "video_frames": _pixel_frames_from_latent_t(CARRY_TOKENS),
            "audio_steps": int(CARRY_AUDIO_STEPS),
        }
    review = {
        "samples": comfy.nested_tensor.NestedTensor(
            (torch.cat(vids, dim=2), torch.cat(auds, dim=-1))),
        "gh_h3_audio_mode": av_latent.get("gh_h3_audio_mode") or "native",
        "lk_layout": review_layout,
    }
    return review, served


def _apply_runtime_layout(av_latent, runtime):
    """T8 契约补章（2026-12-03）：一跑分段 guider 经 SamplerCustomAdvanced 交
    出的是裸张量——SCA 的输出 dict = 输入【空白模板】copy + 换 samples（
    nodes_custom_sampler.py latent.copy()），真实装配 layout（逐镜键/束目录/
    重跑章/裁头跨度）到不了本节点；模板章（无键、未裁 carry 的满跨度）让帧
    缓存臂按「缺键」拒绝（恒整片解码）、审片章恒空（审片静默回落全片）。
    guider 已把真实章随 runtime dict 随行（_SegmentedAVGuider.sample，SCA 每
    队列必重跑=章与张量恒同代次）。

    换章只对【空白模板】章（pass="template"，composer 现建=全仓唯一产地）
    生效（2026-12-04 深审收敛）：诚实章一律让位——二跑精修章（pass=second）
    被一跑章覆盖会让帧缓存键退化为一代内容身份（只改二跑参数→静默命中旧
    帧=脏帧洞）；接力臂诚实章被跨队列陈旧 runtime 章覆盖会让审片按陈旧跨
    度切片（镜号错内容）。runtime 章只补模板的缺，不覆盖任何人的真章。"""
    if not isinstance(av_latent, dict) or not isinstance(runtime, dict):
        return av_latent
    _rt = runtime.get("lk_layout")
    if (not isinstance(_rt, dict) or _rt.get("pass") != "first"
            or not _rt.get("segments")):
        return av_latent
    _in = av_latent.get("lk_layout")
    if not (isinstance(_in, dict) and _in.get("pass") == "template"):
        return av_latent  # 诚实章（精修/接力/放大剥键产物）让位，绝不覆盖
    out = dict(av_latent)
    out["lk_layout"] = _rt
    if runtime.get("gh_h3_audio_mode"):
        out["gh_h3_audio_mode"] = runtime["gh_h3_audio_mode"]
    return out


class MiniMaxH3AVDecodeGH(io.ComfyNode):
    """Decodes the packed AV latent back to frames + audio.

    The downstream half of the sampler's output contract: the long-video
    sampler no longer decodes internally, so chain this node wherever frames /
    audio are actually needed (one decode per consumption point).
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LKH3AVDecode",
            display_name="MiniMax-H3 AV Decode & Save (LK)",
            category="LK/MiniMax H3 Integration",
            # is_output_node：本节点即保存器（自带 mp4 落盘 + 节点内预览）——
            # 没有它，下游无消费者时整节点被惰性求值跳过，队列也会报
            # 「工作流未包含任何输出节点」。
            is_output_node=True,
            description="Decode + save in one node: unpacks the packed AV latent into frames/audio AND writes the finished MP4 itself (self-saving; no extra save node needed).",
            inputs=[
                io.Latent.Input(
                    "av_latent",
                    tooltip="The nested AV latent output by segmented long-video sampling (or a downstream sampling chain). This node streams the mp4 to disk and previews it itself — no save node is needed downstream.",
                ),
                io.Custom(RUNTIME_TYPE).Input(
                    "runtime", display_name="Decode Settings",
                    tooltip="CLIP + video/audio VAE bundle — connect one wire from MiniMaxH3 Composer's Decode Settings.",
                ),
                io.String.Input(
                    "filename_prefix", default="LK_H3/MiniMaxH3",
                    tooltip="Output filename prefix in stream-to-disk mode (may include subdirectories), following ComfyUI's counter naming.",
                ),
                io.Int.Input(
                    "crf", default=18, min=0, max=51, step=1,
                    tooltip="H.264 quality in stream-to-disk mode (lower = better quality), 0 = lossless.",
                ),
                io.Combo.Input(
                    "decode_mode",
                    options=["Auto (short → frames, long → stream to mp4)", "Tensor (force frames)", "Disk (force mp4 streaming)"],
                    default="Auto (short → frames, long → stream to mp4)",
                    tooltip="auto: short clips decode to frame tensors; extra-long films automatically fall back to streaming to disk (bit-identical decode, RAM = one write block, no OOM) — "
                            "in disk mode the images output stays empty and the final cut goes out through the Video (mp4) output. Each clip automatically gets a companion {<final cut name>}_workflow.png (drag it into ComfyUI to restore that workflow). "
                            "The threshold can be tuned via the LKH3_AV_TENSOR_LIMIT environment variable.",
                ),
                io.Combo.Input(
                    "video_encoder",
                    options=["h264_nvenc (NVIDIA GPU, speed-first)", "libx264 (CPU, quality-first)"],
                    default="h264_nvenc (NVIDIA GPU, speed-first)",
                    tooltip="Video encoder. h264_nvenc = NVIDIA GPU hardware encoding (default: on RTX cards it encodes roughly 5-10x faster — "
                            "about 7-9 minutes saved on a 4-minute film; the CRF value maps to NVENC's -cq, and image quality at the same value differs slightly from libx264, fine-tune as needed); "
                            "libx264 = CPU software encoding (best quality at the same CRF; pick it when chasing maximum quality). If probing fails (no NVIDIA card / no driver / "
                            "an ffmpeg without nvenc), it automatically falls back to libx264 with a single warning — no manual action needed.",
                ),
                io.Combo.Input(
                    "decode_scope",
                    options=["Full film (default)", "Review (rerolled shots only)"],
                    default="Full film (default)",
                    tooltip="Decode scope. review = automatically decodes only the shots rerun this round (the single-shot reroll node's rerun-shot list — "
                            "the runner stamps it into the layout, zero manual entry), assembling them in natural order into a review clip (named independently, never touches the official final cut) "
                            "for quick inspection during reroll iterations; if no shots were rerun, it warns and falls back to the full film (deliverables are never silently shrunk). "
                            "Remember to switch back to full-film decode before delivering the final cut.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    "frames", display_name="Images",
                    tooltip="All decoded frames (tensor mode; in stream-to-disk mode this output is empty — an extra-long film's frames cannot fit in memory in one piece).",
                ),
                io.Audio.Output(
                    "audio", display_name="Audio",
                    tooltip="The decoded audio track.",
                ),
                io.Video.Output(
                    "video_mp4", display_name="Video (mp4)",
                    tooltip="The final-cut mp4 (with audio track, in the output directory) — both modes deliver a file; in stream-to-disk mode an extra-long film never occupies whole-film memory.",
                ),
            ],
        )

    @classmethod
    def execute(cls, av_latent, runtime, filename_prefix="LK_H3/MiniMaxH3",
                crf=18, decode_mode="Auto (short → frames, long → stream to mp4)",
                video_encoder="h264_nvenc (NVIDIA GPU, speed-first)",
                decode_scope="Full film (default)"):
        # V3 hidden（输出节点自动注入）：工作流元数据经类属性读取
        prompt, extra_pnginfo = _node_hidden(cls)
        _clip, video_vae, audio_vae = runtime_parts(runtime)
        if video_vae is None or audio_vae is None:
            raise ValueError(
                "AV Decode is missing its decode settings — connect the MiniMaxH3 Composer's decode-settings output to this node."
            )
        # 解码范围（审片定案）：审片=按 layout.rehashed 自动切出本轮重跑镜
        # （零录入），head_trim 随审片 layout 传递（首镜裁头与正式解码同路径）。
        # 无重跑镜 → 告警回落全片：交付物绝不静默缩水。
        av_latent = _apply_runtime_layout(av_latent, runtime)
        _layout_in = (av_latent.get("lk_layout") if isinstance(av_latent, dict) else None) or {}
        # 审片切片标记（成片出口卸载的门，2026-12-04）：审片→精修循环频繁，
        # 切片交付不值得每轮白付 DiT 重载——只有全片交付才在出口卸模型。
        _is_review_slice = False
        if str(decode_scope or "").startswith(("审片", "Review")):
            _rehashed = [int(n) for n in (_layout_in.get("rehashed") or [])]
            if not _rehashed:
                logging.warning(
                    "[LKH3] decode scope=review but no rerolled shots this run — decoding and delivering the whole film (no silent shrinkage)")
            else:
                _sliced, _served = _slice_review_latent(av_latent, _rehashed)
                if _sliced is None:
                    # 审片#3：所选镜均无可用跨度（如全是本轮 range 外的休眠镜）
                    # → 告警回落全片，绝不崩节点。
                    logging.warning(
                        "[LKH3] decode scope=review but none of the selected shots has a usable span — decoding and delivering the whole film")
                else:
                    av_latent = _sliced
                    _is_review_slice = True
                    _tag = "_".join(str(n) for n in _served[:5])
                    if len(_served) > 5:
                        _tag += f"_plus{len(_served)}shots"  # #5：超长镜号表防路径爆
                    filename_prefix = filename_prefix + "_review_" + _tag
                    logging.info("[LKH3] review decode: rerolled shots %s -> %s", _served, filename_prefix)
        video, _audio_probe = nested_av_parts(av_latent)
        total, out_h, out_w, buffer_bytes = _av_decode_plan(video_vae, video)
        branch = _choose_decode_mode(decode_mode, buffer_bytes)

        # 张量分支（小片，与旧版逐位相同的已验证路径）。交付与落盘分支同构：
        # 帧→mp4 文件（秒级），视频口恒为文件对象——下游 SaveVideo 对长短片
        # 完全同构（文件流复制/转码皆可），不再有内存组件/文件两种形态。
        if branch == "tensor":
            _t_node = time.perf_counter()
            frames, audio, _vl, _al = decode_av_latent(av_latent, video_vae, audio_vae)
            frames = frames.detach().to("cpu")
            # 单镜 run 的整窗输出：裁掉头帧/头音频（run_long_video 的 head_trim
            # 标记）。裁在解码之后——解码按整窗网格对齐，画面与整片逐位一致。
            ht_f, ht_a = _head_trim_from_layout(av_latent)
            if ht_f > 0 and frames.shape[0] > ht_f:
                frames = frames[ht_f:]
            if audio is not None and audio.get("waveform") is not None:
                audio = dict(audio)
                audio["waveform"] = audio["waveform"].detach().to("cpu")
                if ht_a > 0:
                    wave_len = int(audio["waveform"].shape[-1])
                    steps_total = int(_al["samples"].shape[-1]) if _al else 0
                    hs = _head_audio_samples(steps_total, wave_len, ht_a)
                    if hs > 0:
                        audio["waveform"] = audio["waveform"][..., hs:]
            ffmpeg = _resolve_ffmpeg()
            full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
                filename_prefix, folder_paths.get_output_directory()
            )
            os.makedirs(full_output_folder, exist_ok=True)
            base_name = f"{filename}_{counter:05}"
            encode_path = os.path.join(full_output_folder, f"{base_name}_video.mp4")
            final_path = os.path.join(full_output_folder, f"{base_name}.mp4")
            wave, sample_rate = validate_audio(audio, "decoded_audio")
            _fh, _fw = int(frames.shape[1]), int(frames.shape[2])
            _codec_args, _enc_used = _video_encoder_args(ffmpeg, video_encoder, crf)

            def _frame_bytes():
                # 逐 slab 非原地转换：frames 本体还要从图像口交付（fp32 [0,1]）
                slab = 16
                for s in range(0, int(frames.shape[0]), slab):
                    f8 = frames[s:s + slab].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
                    yield f8.numpy().tobytes()

            def _encode_and_mux():
                _run_ffmpeg(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{_fw}x{_fh}", "-r", str(FPS),
                        "-i", "pipe:",
                        "-an", *_codec_args, "-pix_fmt", "yuv420p",
                        encode_path,
                    ],
                    feed=_frame_bytes(),
                )
                _run_ffmpeg(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", encode_path,
                        "-f", "f32le", "-ar", str(sample_rate),
                        "-ac", str(int(wave.shape[1])), "-i", "pipe:",
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart",
                        final_path,
                    ],
                    feed=_pcm_bytes(wave),
                )
                with contextlib.suppress(OSError):
                    os.remove(encode_path)

            try:
                _t_mux = time.perf_counter()
                _encode_and_mux()
                logging.info("[LKH3] decode timing: tensor path encode+mux %.1fs", time.perf_counter() - _t_mux)
            except BaseException:
                # 失败取证：保留非空 encode_path，只清空文件（同落盘分支）。
                with contextlib.suppress(OSError):
                    if os.path.isfile(encode_path) and os.path.getsize(encode_path) == 0:
                        os.remove(encode_path)
                raise
            logging.info("[LKH3] AV decode: %d frames whole film (buffer %.2f GiB), tensor-path output %s (encoder %s)",
                         total, buffer_bytes / (1 << 30), os.path.basename(final_path), _enc_used)
            logging.info("[LKH3] decode timing: node total %.1fs", time.perf_counter() - _t_node)
            # 伴生工作流图（首帧 + 嵌 prompt/workflow）：拖入 ComfyUI 即恢复
            # 该视频的生成工作流。与成片同目录同名 + _workflow 后缀。
            frame0 = frames[0].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
            _wf_png = os.path.join(full_output_folder, f"{base_name}_workflow.png")
            if _save_workflow_png(_wf_png, frame0, prompt, extra_pnginfo):
                logging.info("[LKH3] companion workflow graph: %s (drag into ComfyUI to reuse the workflow)",
                             os.path.basename(_wf_png))
            return io.NodeOutput(
                frames, audio,
                VideoFromFile(final_path),
                ui=ui.PreviewVideo([ui.SavedResult(f"{base_name}.mp4", subfolder, io.FolderType.output)]),
            )

        # 落盘分支（超长片）：整片单次 decode_temporal + 写入替身——解码环境与
        # 张量路径完全相同（数值逐位一致），帧 finalize 后立即流式喂编码器
        #（RAM = 一个写块）。
        ffmpeg = _resolve_ffmpeg()
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        os.makedirs(full_output_folder, exist_ok=True)
        base_name = f"{filename}_{counter:05}"
        encode_path = os.path.join(full_output_folder, f"{base_name}_video.mp4")
        final_path = os.path.join(full_output_folder, f"{base_name}.mp4")
        progress = comfy.utils.ProgressBar(total)
        _t_node = time.perf_counter()
        _codec_args, _enc_used = _video_encoder_args(ffmpeg, video_encoder, crf)
        logging.info("[LKH3] disk encoder: %s (CRF/cq=%d, %d frames)", _enc_used, int(crf), total)
        handle = _BackgroundEncode([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{out_w}x{out_h}", "-r", str(FPS),
            "-i", "pipe:",
            "-an", *_codec_args, "-pix_fmt", "yuv420p",
            encode_path,
        ])

        # 单镜 run 的整窗输出：裁头帧（run_long_video 的 head_trim 标记）。
        # 裁在写入侧——解码按整窗网格对齐（不闪），头帧不进 mp4。
        ht_f, ht_a = _head_trim_from_layout(av_latent)

        def _consumer(frames_u8, _start):
            offset = max(0, ht_f - int(_start)) if ht_f > 0 else 0
            kept = frames_u8.shape[0] - offset
            if kept > 0:
                for k in range(offset, frames_u8.shape[0]):
                    handle.put(frames_u8[k].tobytes())
                progress.update(kept)

        first_frame_u8 = None

        def _first_frame_grab(frames_u8, _start):
            # 伴生工作流图用：抓成片首帧（头裁剪后的第一帧；uint8 [H,W,3]）
            nonlocal first_frame_u8
            if first_frame_u8 is None:
                offset = max(0, ht_f - int(_start)) if ht_f > 0 else 0
                if frames_u8.shape[0] > offset:
                    first_frame_u8 = frames_u8[offset].copy()

        # 逐镜帧缓存臂（2026-11-27）：layout 带章且全部跨度几何可认证 →
        # 按镜命中读缓存 / miss 走认证协议解码后写缓存；否则 _span_plan=None
        # 走原整片解码（升级零失效，老工作流行为逐位不变）。
        _span_plan = _frame_cache_plan(av_latent, video, ht_f)
        if _span_plan is not None:
            _sp_bundle = _span_plan["bundle_dir"]
            _sp_total = sum(sp["span_frames"] for sp in _span_plan["spans"])
            progress = comfy.utils.ProgressBar(_sp_total)
            logging.info("[LKH3] frame-cache arm: plan for %d shots (delivering %d frames, bundle %s)",
                         len(_span_plan["spans"]), _sp_total, os.path.basename(_sp_bundle))

            def _span_consumer(frames_u8, _start):
                # 逐镜臂的帧已按镜裁好（head_trim/上下文帧剔除）——直接交付
                kept = int(frames_u8.shape[0])
                if kept > 0:
                    for k in range(kept):
                        handle.put(frames_u8[k].tobytes())
                    progress.update(kept)

            def _span_first_grab(frames_u8, _start):
                nonlocal first_frame_u8
                if first_frame_u8 is None and frames_u8.shape[0] > 0:
                    first_frame_u8 = frames_u8[0].copy()

            def _span_decoder(video_tensor, on_frames, health):
                delivered = 0
                for sp in _span_plan["spans"]:
                    frames = bundle_mod.load_frame_cache(_sp_bundle, sp["order"], sp["key12"])
                    if frames is None:
                        logging.info("[LKH3] frame-cache miss -> protocol decode shot %d (key %s...)",
                                     sp["order"] + 1, sp["key12"])
                        parts = []
                        _decode_streaming(
                            video_tensor[..., sp["vo"] - sp["prev_t"]:
                                         sp["vo"] + sp["vt"] + sp["next_t"], :, :],
                            video_vae,
                            lambda u8, s, _p=parts: _p.append((int(s), u8)),
                            health=health,
                        )
                        parts.sort(key=lambda x: x[0])
                        full = torch.from_numpy(
                            np.concatenate([p[1] for p in parts], axis=0).copy())
                        frames = full[sp["head_cut"]:sp["head_cut"] + sp["span_frames"]]
                        bundle_mod.save_frame_cache(_sp_bundle, sp["order"], sp["key12"], frames)
                    else:
                        logging.info("[LKH3] frame-cache hit: shot %d (key %s..., %d frames)",
                                     sp["order"] + 1, sp["key12"], int(frames.shape[0]))
                    on_frames(frames.numpy(), delivered)
                    delivered += int(frames.shape[0])
                return delivered

        try:
            if _span_plan is not None:
                _frames, audio, _vl, _al = decode_av_latent(
                    av_latent, video_vae, audio_vae,
                    frame_consumer=lambda f, s: (_span_first_grab(f, s), _span_consumer(f, s)),
                    frame_health=handle.check_alive,
                    video_span_decoder=_span_decoder,
                )
            else:
                _frames, audio, _vl, _al = decode_av_latent(
                    av_latent, video_vae, audio_vae,
                    frame_consumer=lambda f, s: (_first_frame_grab(f, s), _consumer(f, s)),
                    frame_health=handle.check_alive,
                )
            _t_decoded = time.perf_counter()
            # finish（而非 close）：等待 feeder 排空 + ffmpeg 退出 + 校验退出码
            # ——mp4 的 moov atom 在收尾时才写，不等完成就 mux 必报
            # "moov atom not found"（R1-A 发现1）。
            handle.finish("AV decode disk write")
            logging.info("[LKH3] decode timing: waited %.1fs for encoding to finish (encode and decode run in parallel; only the tail wait shows here)",
                         time.perf_counter() - _t_decoded)
            wave, sample_rate = validate_audio(audio, "decoded_audio")
            if ht_a > 0:
                steps_total = int(_al["samples"].shape[-1]) if _al else 0
                hs = _head_audio_samples(steps_total, int(wave.shape[-1]), ht_a)
                if hs > 0:
                    wave = wave[..., hs:]
            _t_mux = time.perf_counter()
            _run_ffmpeg(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", encode_path,
                    "-f", "f32le", "-ar", str(sample_rate),
                    "-ac", str(int(wave.shape[1])), "-i", "pipe:",
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart",
                    final_path,
                ],
                feed=_pcm_bytes(wave),
            )
            logging.info("[LKH3] decode timing: A/V mux %.1fs", time.perf_counter() - _t_mux)
            logging.info("[LKH3] decode timing: node total %.1fs (%d frames, encoder %s)",
                         time.perf_counter() - _t_node, total, _enc_used)
            if _span_plan is not None:
                # 容量上限 LRU（2026-12-04 深审改版）：多解码链共存下按当前
                # plan 键集引用计数会互删邻链刚写的缓存——改总量超限才按最旧
                # 先删。成功出口才清——失败路径留下的已写镜缓存内容有效，
                # 下轮照常命中。
                _removed = bundle_mod.gc_frame_cache(_sp_bundle)
                if _removed:
                    logging.info("[LKH3] frame-cache GC: removed %d oldest frame-cache files over the cap", _removed)
            with contextlib.suppress(OSError):
                os.remove(encode_path)
            # 伴生工作流图（首帧 + 嵌 prompt/workflow）：拖入 ComfyUI 即恢复
            # 该视频的生成工作流。与成片同目录同名 + _workflow 后缀。
            if first_frame_u8 is not None:
                _wf_png = os.path.join(full_output_folder, f"{base_name}_workflow.png")
                if _save_workflow_png(_wf_png, first_frame_u8, prompt, extra_pnginfo):
                    logging.info("[LKH3] companion workflow graph: %s (drag into ComfyUI to reuse the workflow)",
                                 os.path.basename(_wf_png))
            # 成片交付出口卸载（2026-12-04 崩杀根治批）：两例 0xC0000005 进程
            # 崩杀同签名——重负载精修全片（~1h）完成后，同一进程下一条工作流的
            # load_unet 重读 19GB DiT 时原生 AV（aimdo 在场/完全缺席各一例
            # → aimdo 排除；launcher 旗标在场也一样崩 → 旗标也排除）。
            # 机制=精修全程 ~32GB offload 权重驻留 RAM + 13GB pinned 双流
            # async offload 锤击 1.5h，下一条大读发生在脏内存态上。整片交付
            # 完成即卸载全部模型+清缓存：下一条工作流本来就要重读模型，代价
            # ≈VAE 秒级重载，换下一队列干净内存起步。审片切片不解（
            # _is_review_slice）——审片→精修循环不值得每轮白付 DiT 重载。
            if not _is_review_slice and os.environ.get("LK_EXIT_UNLOAD", "").strip() != "0":
                try:
                    import comfy.model_management as _mm
                    _mm.unload_all_models()
                    _mm.soft_empty_cache()
                    logging.info(
                        "[LKH3] final delivery complete: all models unloaded to free VRAM/RAM — the next workflow starts clean (disable with LK_EXIT_UNLOAD=0)")
                except Exception as _exc:
                    logging.info("[LKH3] final-output unload failed (non-blocking): %s", _exc)
        except BaseException:
            handle.abort()
            # 失败取证：保留 encode_path（半截片可定位出错段），只清空文件。
            with contextlib.suppress(OSError):
                if os.path.isfile(encode_path) and os.path.getsize(encode_path) == 0:
                    os.remove(encode_path)
            raise
        logging.info(
            "[LKH3] AV decode: %d frames whole film (buffer %.2f GiB over the limit) — sink streaming to disk; same decode environment as the tensor path",
            total, buffer_bytes / (1 << 30),
        )
        # 回传音频与张量分支同口径（R1-审片 P2-4）：mux 用的是裁头后的 wave，
        # 回传 dict 必须同步——否则头 22 帧/36 步的续接头音频漏进下游消费口
        # （张量分支 1085-1093 已裁，此处补齐落盘分支的不对称）。
        if ht_a > 0:
            audio = dict(audio)
            audio["waveform"] = wave.detach().to("cpu")
        return io.NodeOutput(
            None, audio,
            VideoFromFile(final_path),
            ui=ui.PreviewVideo([ui.SavedResult(f"{base_name}.mp4", subfolder, io.FolderType.output)]),
        )


def _resolve_ffmpeg() -> str:
    """Same resolution chain as the audio-compat fallback in gh/nodes.py."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            raise RuntimeError(
                "AV Decode output needs ffmpeg: install a system ffmpeg, "
                f"or pip install imageio-ffmpeg in this environment. ({exc})"
            ) from exc
    return ffmpeg


_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)



def _run_ffmpeg(command, feed=None):
    """Run an ffmpeg command to completion; ``feed`` is an iterable of bytes.

    stderr is drained from a daemon thread so a chatty ffmpeg can never fill
    its stderr pipe and block while we are still feeding stdin (deadlock).
    A broken pipe while feeding means ffmpeg died early; the nonzero
    returncode branch surfaces its stderr.
    """
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE if feed is not None else subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=_SUBPROCESS_FLAGS,
    )
    error_chunks = []

    def _drain_stderr():
        try:
            error_chunks.append(process.stderr.read() or b"")
        except Exception:
            pass
        finally:
            try:
                process.stderr.close()
            except Exception:
                pass

    reader = threading.Thread(target=_drain_stderr, daemon=True)
    reader.start()
    try:
        if feed is not None:
            try:
                for block in feed:
                    process.stdin.write(block)
            except BrokenPipeError:
                pass
    finally:
        # Close stdin on EVERY exit path: a feed generator that raises
        # mid-stream must not leave ffmpeg waiting for EOF (wait() would hang
        # forever).  The original exception then propagates after reaping.
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            code = process.wait()
        except BaseException:
            # Cancel/interrupt while waiting: never orphan the encoder.
            process.kill()
            raise
        reader.join(timeout=5)
    if code != 0:
        details = b"".join(error_chunks).decode("utf-8", errors="replace").strip()[-1200:]
        raise RuntimeError(f"ffmpeg failed (code {code}): {details or 'no error output'}")


def _pcm_bytes(wave, chunk_samples=1 << 20):
    """Yield interleaved f32le PCM bytes from a validated [1, C, S] waveform."""
    interleaved = wave[0].transpose(0, 1).contiguous()
    for start in range(0, int(interleaved.shape[0]), chunk_samples):
        block = interleaved[start:start + chunk_samples]
        yield block.numpy().astype("<f4", copy=False).tobytes()


_FEED_DONE = object()


class _BackgroundEncode:
    """One ffmpeg encode running beside the main thread.

    The main thread stays on the GPU — decoding the next chunk — while this
    process's x264 works.  Frame bytes reach stdin through a bounded queue,
    so a slow encode throttles the producer instead of ballooning RAM, and
    the tail of segment k keeps encoding while segment k+1 is already
    decoding.

    Failure semantics (a video writer dies realistically often — disk full,
    OOM, killed process): ``put`` polls the process while the queue is full
    and raises with the stderr digest instead of blocking forever on a dead
    encoder; ``abort`` kills FIRST and then drains the queue, so cleanup can
    never wedge behind a wedged encoder; ``finish`` reaps and surfaces
    nonzero exits, recorded feeder errors, and the stderr digest.
    """

    def __init__(self, command, queue_depth=4, stall_timeout=None):
        self._stall_timeout = _stall_timeout_default(stall_timeout)
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_SUBPROCESS_FLAGS,
        )
        self._queue = queue.Queue(maxsize=queue_depth)
        self._error = bytearray()
        self._feed_error = None
        self._closed = False
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._feed_thread = threading.Thread(target=self._feed_stdin, daemon=True)
        self._stderr_thread.start()
        self._feed_thread.start()

    def _drain_stderr(self):
        try:
            self._error.extend(self._process.stderr.read() or b"")
        except Exception:
            pass
        finally:
            try:
                self._process.stderr.close()
            except Exception:
                pass

    def _feed_stdin(self):
        try:
            while True:
                block = self._queue.get()
                if block is _FEED_DONE:
                    break
                self._process.stdin.write(block)
        except Exception as exc:  # recorded; finish() decides whether it matters
            self._feed_error = exc
        finally:
            try:
                self._process.stdin.close()
            except OSError:
                pass

    def _failure(self, label):
        details = bytes(self._error).decode("utf-8", errors="replace").strip()[-1200:]
        code = self._process.poll()
        return RuntimeError(
            f"ffmpeg failed (code {code if code is not None else '?'}, {label}): {details or 'no error output'}"
        )

    def put(self, block):
        # 停滞守卫（2026-11-21 复审建议#1）：进程活着但不再取帧的「假死」ffmpeg
        # 会让本轮询无界挂住调用方，且 finish 的 300s 守卫在喂帧返回前永不启动。
        # 连续 stall_timeout 无进展（队列恒满、进程存活）升格异常——真死（poll）
        # 与假死（停滞）都从此有界。
        stall_since = time.time()
        while True:
            if self._process.poll() is not None:
                # The encoder died mid-segment; feeding further would block
                # forever on a full queue that nobody drains.
                raise self._failure(f"encoder process interrupted; remaining frames not written")
            try:
                self._queue.put(block, timeout=0.5)
                return
            except queue.Full:
                if time.time() - stall_since > self._stall_timeout:
                    raise self._failure(
                        f"Encoder stalled for over {int(self._stall_timeout)}s (alive but not taking frames); giving up")
                continue

    def close(self):
        if not self._closed:
            self._closed = True
            # put_nowait + 死亡轮询（abort 同款）：无界 put(_FEED_DONE) 在
            # "最后一次 put 通过 poll 后 ffmpeg 立即死亡"的窄竞态下会永久
            # 挂死（队列满、feeder 已死、无消费者）——R1-A 发现4。
            stall_since = time.time()
            while True:
                if self.is_dead() or self._feed_error is not None:
                    return
                try:
                    self._queue.put_nowait(_FEED_DONE)
                    return
                except Exception:
                    if time.time() - stall_since > self._stall_timeout:
                        raise self._failure(
                            f"Encoder stalled for over {int(self._stall_timeout)}s (alive but not taking frames); giving up")
                    time.sleep(0.01)

    def is_dead(self):
        return self._process.poll() is not None

    def check_alive(self):
        """健康探针：进程已死即升格（供 _DecodeSink 每块调用，收紧失败检测）。"""
        if self.is_dead():
            raise self._failure("encoder process interrupted (probe)")

    def finish(self, label):
        self.close()
        # The feeder stays alive while ffmpeg is still ingesting bytes, which
        # is normal for a slow encode — but a genuinely wedged encoder stops
        # consuming entirely.  Bound the wait so that can never hang the node.
        ingest_deadline = time.time() + 300
        while self._feed_thread.is_alive():
            self._feed_thread.join(timeout=1.0)
            if self._process.poll() is not None:
                # Dead encoder: the feeder exits via the broken pipe.
                break
            if time.time() > ingest_deadline:
                self._process.kill()
                raise RuntimeError(
                    f"ffmpeg encoder stalled for over 300s ({label}); terminated: "
                    f"{bytes(self._error).decode('utf-8', errors='replace').strip()[-400:] or 'no error output'}"
                )
        code = self._process.wait()
        self._stderr_thread.join(timeout=5)
        if code != 0:
            raise self._failure(label)
        if self._feed_error is not None:
            # Bytes were dropped without a nonzero exit — the segment would
            # quietly come out short.
            raise RuntimeError(f"ffmpeg encode thread error ({label}): {self._feed_error!r}")

    def abort(self):
        # Kill FIRST: close()'s sentinel would block on a full queue whose
        # consumer is the process being killed.
        self._closed = True
        try:
            self._process.kill()
        except OSError:
            pass
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._feed_thread.is_alive():
            try:
                self._queue.put_nowait(_FEED_DONE)
            except queue.Full:
                pass  # the feeder dies on the broken pipe anyway
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
