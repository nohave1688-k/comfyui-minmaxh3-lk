"""单镜 run 的头裁剪标记（_head_trim_from_layout/_head_audio_samples）+ 网格对齐。

2026-11-20 定案：单镜重跑带续接头采样后，输出若裁头（旧行为）则成片以裁剪
跨度起步 → 解码网格错位 → 17 帧频闪。修复=单镜输出整窗 + layout 记 head_trim，
AVDecode 解码整窗（相位对齐）后裁掉头帧/头音频。
"""
import os, sys, json

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, r"F:/ComfyUI-aki-v3.2/ComfyUI")

import torch
import comfy.nested_tensor  # noqa: F401 — gh.long_video 依赖
from gh.audio_ops import _head_trim_from_layout, _head_audio_samples
from gh.long_video import _clip_grid_misaligned, CARRY_FRAMES, CARRY_AUDIO_STEPS

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

# 1) layout 读取
lat_with = {"lk_layout": {"head_trim": {"video_frames": 22, "audio_steps": 36}}}
lat_without = {"lk_layout": {"segments": []}}
lat_bad = {"lk_layout": {"head_trim": {"video_frames": "x", "audio_steps": None}}}
check("有标记 → (22, 36)", _head_trim_from_layout(lat_with) == (22, 36))
check("无标记 → (0, 0)", _head_trim_from_layout(lat_without) == (0, 0))
check("无 layout → (0, 0)", _head_trim_from_layout({}) == (0, 0))
check("坏值 → (0, 0)", _head_trim_from_layout(lat_bad) == (0, 0))

# 2) 音频采样换算（比例制）
check("36 步/192 步 × 48000 采样 = 9000", _head_audio_samples(192, 48000, 36) == 9000)
check("零步 → 0", _head_audio_samples(0, 48000, 36) == 0)
check("零波形 → 0", _head_audio_samples(192, 0, 36) == 0)
check("超界钳位", _head_audio_samples(10, 100, 36) == 100)

# 3) 常量一致性：头 7 token = CARRY_FRAMES 帧（网格换算的单一事实来源）
check("CARRY_FRAMES == 22", CARRY_FRAMES == 22)
check("CARRY_AUDIO_STEPS == 36", CARRY_AUDIO_STEPS == 36)

# 4) 单镜整窗的网格对齐：起点 0 + cropped=False → 零违规；
#    （旧行为）裁剪跨度起步 → 起点相位 0 ≠ 期望 2 → 违规（这正是被修掉的频闪）
spans_single_whole = [(1, 42, False)]
check("单镜整窗（cropped=False）零违规", _clip_grid_misaligned(spans_single_whole) == [])
spans_single_trimmed = [(1, 35, True)]
check("单镜裁剪跨度起步（旧行为）→ 违规(1,2,0)", _clip_grid_misaligned(spans_single_trimmed) == [(1, 2, 0)])

# 5) 多镜行为不变：裁剪跨度链起点 0/2/2 → 零违规
check("多镜裁剪链不受影响", _clip_grid_misaligned(
    [(1, 32, False), (2, 40, True), (3, 30, True)]) == [])

# 6) 区间 run（首段整窗 + 后续裁剪）：首段整窗 ≡2、后续跨度 ≡0 →
#    后续段起点恒 ≡2 = 裁剪段期望相位，全链零违规（2026-11-20 区间频闪根治）。
#    真实尺寸：镜8 整窗 97/裁后 90、镜9 82/75、镜10 87/80、镜11 82/75。
def _interval_spans():
    whole = [97, 82, 87, 82]
    spans = []
    offset = 0
    for i, w in enumerate(whole):
        cropped = i > 0
        spans.append((i + 1, w if not cropped else w - 7, cropped, offset))
        offset += (w if not cropped else w - 7)
    return spans

spans6 = _interval_spans()
check("区间链相位链（起点 0/97/172/252）",
      [s[3] for s in spans6] == [0, 97, 172, 252])
check("区间链全对齐（首段整窗+后续裁剪）",
      _clip_grid_misaligned([(s[0], s[1], s[2]) for s in spans6]) == [])
# 旧行为（首段裁头）对照：区间成片以裁剪跨度起步——首段起点 0≠2，且后续段
# 起点恒 ≡0≠2（跨度链），全区间四段全部错位（= 用户实测 8-11 全闪的旧形态）
check("区间链首段裁头（旧行为）→ 全区间违规",
      _clip_grid_misaligned([(1, 90, True), (2, 75, True), (3, 80, True), (4, 75, True)]) ==
      [(1, 2, 0), (2, 2, 0), (3, 2, 0), (4, 2, 0)])

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
