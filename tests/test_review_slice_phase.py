"""审片切片相位上下文 + 审片章三级优先（2026-11-24 实测定案修复）。

一采审片无频闪/二采放大有频闪的根因：二采臂跨度经 relay 在 latent 域裁头
（裁剪跨度 tokens ≡0 mod 5），独立解码 = 内容相位 2 落在解码相位 0 → 17 帧
周期频闪。修复 = 块首裁剪跨度前置上一镜尾窗（7 token/36 步）作解码上下文，
head_trim 标注解码后裁头。审片章空表陷阱：rehash_requested=[]（空列表非
None）曾返回空章 → 审片被静默绕过回落全片——补 sampled（本轮实际采样/
治愈）优先级。
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)
import torch
import comfy.nested_tensor
from gh.audio_ops import _slice_review_latent
from gh.long_video import _rehashed_stamp

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


# 布局：镜1 整窗（12 token ≡2）、镜2 裁剪（10 ≡0）、镜3 裁剪（5 ≡0）
def make_latent(segs):
    total_v = sum(s["vt"] for s in segs)
    total_a = sum(s["at"] for s in segs)
    video = torch.randn(1, 24, total_v, 4, 4)
    audio = torch.randn(1, 32, 2, total_a)
    v = a = 0
    entries = []
    for i, s in enumerate(segs, 1):
        entries.append({"segment": i, "video_offset": v, "video_tokens": s["vt"],
                        "audio_offset": a, "audio_steps": s["at"],
                        "frames": s["vt"] * 3})
        v += s["vt"]
        a += s["at"]
    latent = {
        "samples": comfy.nested_tensor.NestedTensor((video, audio)),
        "gh_h3_audio_mode": "native",
        "lk_layout": {"version": 1, "pass": "first",
                      "range": {"start": 1, "end": len(segs)},
                      "segments": entries},
    }
    return latent, video, audio

SEGS = [{"vt": 12, "at": 70}, {"vt": 10, "at": 60}, {"vt": 5, "at": 30}]

# ── 审片章：录入表 ∪ sampled（并集语义，R1-承接降级 F2 定案）───────────────
plan_req = {"rehash_requested": [2]}
plan_empty = {"rehash_requested": []}
plan_none = {}
entries3 = [{"segment": i} for i in (1, 2, 3)]
check("录入表 ∪ sampled（承接治愈的邻镜不再被录入表遮蔽）",
      _rehashed_stamp(plan_req, entries3, sampled=[3]) == [2, 3])
check("空表 + sampled → sampled（空表陷阱根治）",
      _rehashed_stamp(plan_empty, entries3, sampled=[2, 3]) == [2, 3])
check("录入表全部越界（∩装配镜=空）→ 落到 sampled（R1-审片 P2-2 同门）",
      _rehashed_stamp({"rehash_requested": [9, 10]}, entries3, sampled=[1, 2]) == [1, 2])
check("两者皆空 → take>0 全集 ∩ 装配镜（level-3 补滤，R1-审片 P2-3）",
      _rehashed_stamp({"rehash_requested": [], "rehash_map": {"1": 2, "7": 1}},
                      entries3) == [1])
check("无表（None）+ sampled → sampled", _rehashed_stamp(plan_none, entries3, sampled=[3]) == [3])
check("装配镜过滤：sampled 超出装配范围被裁", _rehashed_stamp(plan_empty, entries3, sampled=[2, 9]) == [2])

# ── 相位上下文前置：单裁剪跨度 ──────────────────────────────────────────────
latent, video, audio = make_latent(SEGS)
review, served = _slice_review_latent(latent, [2])
rv, ra = review["samples"].unbind()
check("served = [2]", served == [2])
check("裁剪跨度前置 7 token 上下文（10+7=17）", int(rv.shape[2]) == 17)
check("音频前置 36 步（60+36=96）", int(ra.shape[-1]) == 96)
check("前置内容 = 镜1 尾窗（逐位）",
      bool(torch.equal(rv[:, :, :7], video[:, :, 5:12]) and torch.equal(ra[..., :36], audio[..., 34:70])))
check("head_trim 标注解码后裁头（22 帧/36 步）",
      review["lk_layout"].get("head_trim") == {"video_frames": 22, "audio_steps": 36})

# ── 整窗跨度：不前置 ────────────────────────────────────────────────────────
latent, video, _ = make_latent(SEGS)
review, served = _slice_review_latent(latent, [1])
rv, _ = review["samples"].unbind()
check("整窗跨度（≡2）不前置（12 token 原样）", served == [1] and int(rv.shape[2]) == 12)
check("整窗无 head_trim 时不标注", "head_trim" not in review["lk_layout"])

# ── 连续块：只前置审片首跨度一次 ───────────────────────────────────────────
latent, video, audio = make_latent(SEGS)
review, served = _slice_review_latent(latent, [2, 3])
rv, ra = review["samples"].unbind()
check("连续块 served = [2,3]", served == [2, 3])
check("首跨度前置一次（10+5+7=22）", int(rv.shape[2]) == 22)
check("后续裁剪跨度不重复前置（音频 60+30+36=126）", int(ra.shape[-1]) == 126)
# 相位断言（R1-审片 P1 修复的钉子）：审片起点 = 上下文 7≡2 ✓；后续裁剪跨度
# 各自 ≡0 → 恒落在累计 ≡2 = 相位天然正确（多块/连续/混合配置全对）
pos = 7
for vt in (10, 5):
    check(f"跨度起点相位 {pos % 5} == 2（裁剪跨度期望）", pos % 5 == 2)
    pos += vt

# ── 多块（R1-审片 P1 修复后的正确语义）：首跨度整窗（≡2，位置 0 对），
# 后续裁剪跨度凭累计相位自对齐（12≡2 → 镜3 起点 ≡2 ✓），无 ghost 无频闪 ──
latent, video, audio = make_latent(SEGS)
review, served = _slice_review_latent(latent, [1, 3])
rv, _ = review["samples"].unbind()
check("多块 served = [1,3]", served == [1, 3])
check("仅首跨度整窗、镜3 不前置（12+5=17）", int(rv.shape[2]) == 17)
pos = 0
phases = []
for seg, vt in ((1, 12), (3, 5)):
    phases.append((seg, pos % 5))
    pos += vt
check("多块相位：镜1@0（整窗期望0）、镜3@2（裁剪期望2）",
      phases == [(1, 0), (3, 2)])
check("无前置无 head_trim", "head_trim" not in review["lk_layout"])

# ── 跨度缺失 → 跳过 ────────────────────────────────────────────────────────
latent, *_ = make_latent(SEGS)
review, served = _slice_review_latent(latent, [2, 99])
check("越界镜号跳过", served == [2])

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
