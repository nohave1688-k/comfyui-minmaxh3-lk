"""逐镜帧缓存臂·计划构建器（gh/audio_ops._frame_cache_plan）。

钉死：① 无章/无键/长度不符/LK_FRAME_CACHE=0 → None（整片回退，升级零失效）；
② 认证通过的计划切片数学与 v4/v5 实测值精确一致（内点 head_cut=frames(前
上下文)、首跨度整窗 head_cut=head_trim、span_frames=frames(vt)-裁头）；
③ 认证门：中段非 ≡0 相位/首跨度矛盾形态（≡0+head_trim）/邻镜过短无上下文
→ None（绝不与整片解码混跑）。
协议依据：tools/exp_slice_decode_equiv.py v4/v5（2026-11-27 实机逐位认证）。
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, _REPO)
sys.path.insert(0, COMFY)

import torch
from gh import audio_ops as ao
from gh.sampling import _pixel_frames_from_latent_t as frames_of

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


def make_latent(vts, keys=None, head_trim=0, bundle_dir="bd", hw=(8, 8)):
    """按跨度 token 数构造带章 av_latent（layout 与张量严格同口径）。"""
    entries, off = [], 0
    for i, vt in enumerate(vts):
        _k = keys[i] if keys else f"k{i}"  # keys=[…, None, …] 显式制造缺键
        entries.append({"segment": i + 1, "video_offset": off, "video_tokens": vt,
                        "audio_offset": 0, "audio_steps": vt * 7,
                        "frames": frames_of(vt),
                        **({"key": _k} if _k else {})})
        off += vt
    layout = {"version": 1, "segments": entries}
    if bundle_dir:
        layout["bundle_dir"] = bundle_dir
    if head_trim:
        layout["head_trim"] = {"video_frames": head_trim, "audio_steps": 36}
    total = sum(vts)
    video = torch.zeros(1, 24, total, hw[0], hw[1])
    return {"samples": None, "lk_layout": layout}, video


# ── ① 停用面（全部 → None，整片回退）────────────────────────────
check("无章（旧工作流）→ None",
      ao._frame_cache_plan({"samples": None, "lk_layout": {"version": 1}},
                           torch.zeros(1, 24, 10, 8, 8), 0) is None)
av, video = make_latent([10, 15], keys=["k0", None])
check("任一跨度缺键 → None", ao._frame_cache_plan(av, video, 0) is None)
av, video = make_latent([10, 15])
bad = dict(av)
bad["lk_layout"] = dict(av["lk_layout"], bundle_dir=None)
check("bundle_dir 空 → None", ao._frame_cache_plan(bad, video, 0) is None)
av, video = make_latent([10, 15])
wrong = torch.zeros(1, 24, 99, 8, 8)
check("layout 与张量长度不符 → None", ao._frame_cache_plan(av, wrong, 0) is None)
os.environ["LK_FRAME_CACHE"] = "0"
av, video = make_latent([10, 15])
check("LK_FRAME_CACHE=0 → None", ao._frame_cache_plan(av, video, 0) is None)
os.environ["LK_FRAME_CACHE"] = "1"

# ── ③ 认证门（矛盾/不可认证几何 → None）─────────────────────────
av, video = make_latent([10, 7, 15])  # 中段 ≡2 相位（网格不变量之外）
check("中段非 ≡0 相位 → None", ao._frame_cache_plan(av, video, 0) is None)
av, video = make_latent([10, 15], head_trim=22)  # ≡0 首跨度 + 裁头标记=矛盾形态
check("首跨度 ≡0 带 head_trim → None", ao._frame_cache_plan(av, video, 22) is None)
av, video = make_latent([3, 15])  # 前镜 3t → 前置上下文取整后 0 → 不可认证
check("前镜过短无 blend 伙伴 → None", ao._frame_cache_plan(av, video, 0) is None)
av, video = make_latent([10, 15, 2])  # 后镜 2t → 前瞻取整后 0 → 不可认证
check("后镜过短无前瞻 → None", ao._frame_cache_plan(av, video, 0) is None)

# ── ② 认证通过：切片数学对齐 v4/v5 实测值 ────────────────────────
# 中段镜10 场景复刻（v4 D7）：前 10t + 本 30t + 后 5t，head_cut=34，交付 102
av, video = make_latent([10, 30, 15], keys=["kA", "kB", "kC"])
plan = ao._frame_cache_plan(av, video, 0)
check("三镜计划通过", plan is not None and len(plan["spans"]) == 3)
sp = plan["spans"][1] if plan else None
check(f"内点 head_cut=34（frames(10)）实得 {sp and sp['head_cut']}",
      sp is not None and sp["head_cut"] == 34)
check(f"内点 span_frames=102（frames(30)）实得 {sp and sp['span_frames']}",
      sp is not None and sp["span_frames"] == frames_of(30))
check(f"内点 prev_t=10/next_t=5 实得 {sp and (sp['prev_t'], sp['next_t'])}",
      sp is not None and sp["prev_t"] == 10 and sp["next_t"] == 5)
k_mid = sp["key12"] if sp else ""
check("键对邻键敏感（改后键 → 内点键变）",
      k_mid != ao._frame_cache_plan(make_latent([10, 30, 15], keys=["kA", "kB", "kX"])[0],
                                    make_latent([10, 30, 15])[1], 0)["spans"][1]["key12"])

# 首跨度整窗（v5 P-first 复刻）：单镜 47t（≡2，first=last 无内点跨）——
# 首跨从全局 0 起、块网格同相，认证覆盖。head_trim=22
av, video = make_latent([47], head_trim=22)
plan = ao._frame_cache_plan(av, video, 22)
sp0 = plan["spans"][0] if plan else None
check("首跨度整窗（≡2+head_trim）通过认证", sp0 is not None)
check(f"首跨度 head_cut=22 实得 {sp0 and sp0['head_cut']}",
      sp0 is not None and sp0["head_cut"] == 22)
check(f"首跨度 span_frames={frames_of(47) - 22}（frames(47)-22）实得 {sp0 and sp0['span_frames']}",
      sp0 is not None and sp0["span_frames"] == frames_of(47) - 22)
check("首跨度键内嵌 head_trim（ht 22 vs 0 → 键变）",
      sp0 is not None
      and ao._frame_cache_plan(av, video, 22)["spans"][0]["key12"]
      != ao._frame_cache_plan(av, video, 0)["spans"][0]["key12"])

# 末跨度（v5 P-last 复刻）：前 10t + 本 30t，无后置
av, video = make_latent([10, 30])
plan = ao._frame_cache_plan(av, video, 0)
spl = plan["spans"][1] if plan else None
check(f"末跨度 head_cut=34/span_frames=102 实得 {spl and (spl['head_cut'], spl['span_frames'])}",
      spl is not None and spl["head_cut"] == 34 and spl["span_frames"] == frames_of(30))
check("末跨度 next_t=0（无后置）", spl is not None and spl["next_t"] == 0)

# 全局相位门（2026-11-28 R1-A P1 止血）：真实成片首镜 ≡2（carry 头）→ 内点
# 镜 vo%5=2 → 切片起点与整片 decode_temporal 块网格错相（帧数公式亦无相位
# 参数）→ 交付帧错位。非零全局相位的内点跨一律回退整片解码（慢但正确）。
# 完整修复=prev_t 动态补相+帧数相位感知差分+翻 FRAME_CACHE_VERSION（欠账）。
av, video = make_latent([47, 15], head_trim=22)
plan = ao._frame_cache_plan(av, video, 22)
check("真实成片形态（首镜≡2→内点 vo%5=2）→ 回退整片解码", plan is None)

# 交付长度守恒（全相位 0 形态：Σspan_frames = 全片帧数）
av, video = make_latent([10, 30])
plan = ao._frame_cache_plan(av, video, 0)
total_deliver = sum(s["span_frames"] for s in plan["spans"])
check(f"交付守恒：Σ={total_deliver} = frames(40)={frames_of(40)}",
      total_deliver == frames_of(40))

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
