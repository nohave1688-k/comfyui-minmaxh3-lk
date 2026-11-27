"""二跑精修键音频口径拆分 + head_trim 透传 + 回放音频口径（2026-11-24 时间审查）。

keep（默认）语义下精修输出的音频=一跑音频原样拼回——内容/carry 指纹只取
视频半：音频治愈不再打掉精修键（该窗视频未变就应命中）。regenerate 键零
变化。旧口径键由 legacy 指纹复算命中（零采样迁移通道）。
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)
import torch
from gh import bundle as bundle_mod
from gh.long_video import (
    _refine_content_fp,
    _refine_content_fp_legacy,
    _refine_hit_audio,
    _refine_head_trim_out,
)

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


v = torch.randn(1, 24, 57, 8, 8)
a1 = torch.randn(1, 32, 2, 160)
a2 = torch.randn(1, 32, 2, 160)  # 治愈后的音频（同形状不同内容）
v2 = torch.randn(1, 24, 57, 8, 8)

# ── 内容指纹：keep 语义拆分 ─────────────────────────────────────────────────
fp_keep_1 = _refine_content_fp(v, a1, audio_locked=True)
fp_keep_2 = _refine_content_fp(v, a2, audio_locked=True)
check("keep：音频变 → 指纹不变（治愈不打掉键）", fp_keep_1 == fp_keep_2)
check("keep：视频变 → 指纹变", fp_keep_1 != _refine_content_fp(v2, a1, audio_locked=True))
check("keep 指纹格式 = 视频哈希 + :keep", fp_keep_1.endswith(":keep")
      and fp_keep_1.split(":")[0] == bundle_mod.sha256_tensor(v)[:16])

fp_regen_1 = _refine_content_fp(v, a1, audio_locked=False)
fp_regen_2 = _refine_content_fp(v, a2, audio_locked=False)
check("regenerate：音频变 → 指纹变（键零变化的另一面=音频参与）", fp_regen_1 != fp_regen_2)
check("regenerate 指纹 = 旧口径 pair_hash（升级零失效）",
      fp_regen_1 == bundle_mod.pair_hash(v, a1) == _refine_content_fp_legacy(v, a1))

# carry 指纹同通道（chained/hybrid 的上一镜尾窗）：
tv, ta = bundle_mod.carry_tail(v, a1)
tv2, _ = bundle_mod.carry_tail(v2, a1)
check("keep：carry 指纹音频无关", _refine_content_fp(tv, ta, True) == _refine_content_fp(tv, a2, True))
check("keep：carry 指纹视频敏感", _refine_content_fp(tv, ta, True) != _refine_content_fp(tv2, ta, True))
check("regenerate：carry 指纹 = 旧口径（升级零失效）",
      _refine_content_fp(tv, ta, False) == bundle_mod.pair_hash(tv, ta))

# ── chained 迁移回归（R1 深审 P1）：HEAD 时代精修 carry = 【整窗对】哈希
# （当时还没有 carry_tail 尾窗口径）——迁移复算必须按整窗对，尾窗恒失配 = 非
# 首 chained 镜迁移通道整段死路（首版 bug 形状）。
prev_v = torch.randn(1, 24, 57, 8, 8)
prev_a = torch.randn(1, 32, 2, 160)
spec_s = "d" * 64
old_chained_key = bundle_mod.key_of(
    spec_s + ":" + bundle_mod.pair_hash(v, a1), bundle_mod.pair_hash(prev_v, prev_a))
migrated_key = bundle_mod.key_of(
    spec_s + ":" + _refine_content_fp_legacy(v, a1),
    bundle_mod.pair_hash(prev_v, prev_a))  # 修复后：整窗对复算
check("chained 迁移键 = HEAD 旧键（整窗对口径）", migrated_key == old_chained_key)
tail_only_key = bundle_mod.key_of(
    spec_s + ":" + _refine_content_fp_legacy(v, a1),
    bundle_mod.pair_hash(*bundle_mod.carry_tail(prev_v, prev_a)))
check("尾窗口径复算 ≠ 旧键（bug 形状存证）", tail_only_key != old_chained_key)

# 完整键稳定性账（键 = key_of(spec+":" + fp, carry)）：
spec = "d" * 64
key_keep_healed = bundle_mod.key_of(spec + ":" + _refine_content_fp(v, a2, True), "anchor")
key_keep_orig = bundle_mod.key_of(spec + ":" + _refine_content_fp(v, a1, True), "anchor")
check("治愈前后 keep 键全等（台账 key 字段直命中，无需迁移）", key_keep_healed == key_keep_orig)

# ── 回放音频口径 ────────────────────────────────────────────────────────────
check("keep：回放取当前一跑音频（缓存快照治愈后过期）",
      _refine_hit_audio(a1, a2, True) is a2)
check("regenerate：回放缓存原样（音频属精修产物）",
      _refine_hit_audio(a1, a2, False) is a1)

# ── head_trim 透传判据 ──────────────────────────────────────────────────────
ht = {"video_frames": 22, "audio_steps": 36}
check("start=0 且布局带标记 → 透传",
      _refine_head_trim_out({"head_trim": ht}, 0) == ht)
check("start>0（输出不含影片头）→ 不透传",
      _refine_head_trim_out({"head_trim": ht}, 2) is None)
check("布局无标记 → 不透传", _refine_head_trim_out({}, 0) is None)
check("标记非 dict → 不透传", _refine_head_trim_out({"head_trim": "x"}, 0) is None)
check("透传返回副本（不共享内层可变引用）",
      _refine_head_trim_out({"head_trim": ht}, 0) is not ht)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
