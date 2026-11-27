"""声音锚：最响窗选择、静音门、窗界切片、守卫。

伪 VAE 注入：decode 把 latent 切片映射为「幅值 = 切片内指定通道最大绝对值」
的常量波形——窗口的响度由 latent 内容直接控制，无 GPU、无真实 VAE。
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)
import torch
from gh.audio_ops import (
    AUDIO_ANCHOR_MAX_WINDOWS,
    AUDIO_ANCHOR_WINDOW_STEPS,
    AUDIO_SILENCE_DB,
    audio_rms_db,
    decode_audio_tail,
    voice_anchor_audio,
)

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


class FakeVAE:
    """decode(latent[..., w]) → [1, S, C] 常量幅值波形，幅值 = latent 切片
    通道 0 的最大绝对值 × 每步 S samples 的占位长度（窗口越长波形越长）。"""

    def __init__(self, sample_rate=24000):
        self.sample_rate = sample_rate
        self.device = torch.device("cpu")
        self.audio_sample_rate = sample_rate
        self.calls = []

    def decode(self, latent_slice):
        steps = int(latent_slice.shape[-1])
        self.calls.append(steps)
        amp = float(latent_slice[0, 0, 0, :].abs().max().item())
        wf = torch.full((1, steps * 8, 2), amp)  # [B, S, C]，每步 8 样本占位
        return wf


# ── audio_rms_db ────────────────────────────────────────────────────────────
check("全零波形 → -120 地板", audio_rms_db(torch.zeros(1, 2, 100)) == -120.0)
check("响波形 dB 高于静音门", audio_rms_db(torch.full((1, 2, 100), 0.5)) > AUDIO_SILENCE_DB)
check("轻波形 dB 可低于静音门", audio_rms_db(torch.full((1, 2, 100), 1e-5)) < AUDIO_SILENCE_DB)
check("[C,S] 输入同值（decode_audio_tail 的解码后形状）",
      audio_rms_db(torch.full((2, 100), 0.5)) == audio_rms_db(torch.full((1, 2, 100), 0.5)))

# ── decode_audio_tail：末窗切片 + 原始刻度（无整段归一化）───────────────────
vae = FakeVAE()
latent = torch.randn(1, 32, 2, 200)
audio = decode_audio_tail(vae, latent, 36)
check("返回 waveform [1,C,S] + sample_rate",
      audio["waveform"].ndim == 3 and audio["sample_rate"] == 24000)
check("解码切片 = 末 36 步", vae.calls == [36])
# 原始刻度钉死（R1 审查：旧断言只查长度，归一化改动不会被抓）：波形必须与
# 伪 VAE 输出逐位相等 = 无任何 std 归一化
_amp = float(latent[0, 0, 0, -36:].abs().max().item())
check("原始刻度：波形与 VAE 输出逐位相等（无归一化）",
      bool(torch.equal(audio["waveform"][0], torch.full((2, 36 * 8), _amp))))
check("steps 超长钳位到总步数", decode_audio_tail(vae, latent, 999)["waveform"].shape[-1] == 200 * 8)
try:
    decode_audio_tail(FakeVAE(), torch.zeros(1, 32, 2, 0), 36)
    check("空 latent 应抛 ValueError", False)
except ValueError:
    check("空 latent 应抛 ValueError", True)

# ── voice_anchor_audio：窗界与选择 ──────────────────────────────────────────
W = AUDIO_ANCHOR_WINDOW_STEPS
check("窗口常量 = 160 步 ≈ 4s / 最多 3 窗", W == 160 and AUDIO_ANCHOR_MAX_WINDOWS == 3)

# 尾窗有台词 → 直接取尾窗，不向前扫
vae = FakeVAE()
speech = torch.randn(1, 32, 2, W) * 0.3
quiet = torch.zeros(1, 32, 2, W)
audio_latent = torch.cat([quiet, quiet, speech], dim=-1)  # 末窗 = 台词
va = voice_anchor_audio(vae, audio_latent)
check("尾窗有台词 → 取尾窗且不再前扫",
      va is not None and vae.calls == [W])

# 尾窗静音、前一窗有台词 → 向前找到说话段即停
vae = FakeVAE()
audio_latent = torch.cat([quiet, speech, quiet], dim=-1)
va = voice_anchor_audio(vae, audio_latent)
check("尾窗静音 → 向前扫到说话段",
      va is not None and vae.calls == [W, W])
check("选中的是说话窗（幅值还原）",
      va is not None and float(va["waveform"].abs().max().item()) > 0.2)

# 全程静音 → None
vae = FakeVAE()
va = voice_anchor_audio(vae, torch.zeros(1, 32, 2, W * 3))
check("全程静音 → None", va is None)

# 非 tensor / 空 latent → None
check("非 tensor → None", voice_anchor_audio(FakeVAE(), "not-a-tensor") is None)
check("空 latent → None", voice_anchor_audio(FakeVAE(), torch.zeros(1, 32, 2, 0)) is None)

# 短音频（< 一窗）：单窗解码
vae = FakeVAE()
short = torch.randn(1, 32, 2, 65) * 0.3
va = voice_anchor_audio(vae, short)
check("短音频单窗", va is not None and vae.calls == [65])

# 全部窗都低于静音门但非全零 → None（门限语义：best 竞争不越过门）
vae = FakeVAE()
faint1 = torch.full((1, 32, 2, W), 1e-4)
faint2 = torch.full((1, 32, 2, W), 3e-4)
va = voice_anchor_audio(vae, torch.cat([faint1, faint2, faint2], dim=-1))
check("三窗皆低于门 → None（不越门放行）", va is None and len(vae.calls) == 3)

# 三窗全静音 → 停在三窗
vae = FakeVAE()
va = voice_anchor_audio(vae, torch.zeros(1, 32, 2, W * 5))
check("三窗全静音恰好扫 3 窗", va is None and vae.calls == [W, W, W])

# 说话段在最老的回看窗（第 3 窗）→ 找到
vae = FakeVAE()
audio_latent = torch.cat([speech, quiet, quiet], dim=-1)
va = voice_anchor_audio(vae, audio_latent)
check("说话段在最老回看窗 → 找到", va is not None and vae.calls == [W, W, W])

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
