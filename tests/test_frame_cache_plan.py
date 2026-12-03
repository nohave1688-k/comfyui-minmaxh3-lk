"""逐镜帧缓存臂·计划构建器（gh/audio_ops._frame_cache_plan）。

钉死：① 无章/无键/长度不符/LK_FRAME_CACHE=0 → None（整片回退，升级零失效）；
② 认证通过的计划切片数学与 v4/v5/v6 实测值精确一致（内点 head_cut=frames(
前上下文)——相位 0→34、相位 2（12t 补相）→39；首跨度整窗 head_cut=head_trim、
span_frames=frames(vt)-裁头）；
③ 认证门：中段非 {0,2} 相位/首跨度矛盾形态（≡0+head_trim）/补相上下文放不
下/邻镜过短无上下文 → None（绝不与整片解码混跑）。
协议依据：tools/exp_slice_decode_equiv.py v4/v5（2026-11-27）+ 
tools/exp_frame_cache_phase2.py v6（2026-12-03，相位 2 逐位认证）实机跑通。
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
av, video = make_latent([3, 15])  # 首跨 3t≡3 相位（网格不变量之外）→ 相位门拒
check("首跨非 {0,2} 相位 → None", ao._frame_cache_plan(av, video, 0) is None)
av, video = make_latent([5, 10, 15])  # p=0 内点前镜 5t<10t 补相上下文 → 不可认证
check("p=0 内点前镜过短（<10t 补相上下文）→ None",
      ao._frame_cache_plan(av, video, 0) is None)
av, video = make_latent([10, 15, 2])  # 末跨 2t≡2 非首跨（网格不变量之外）
check("末跨相位 2 → None", ao._frame_cache_plan(av, video, 0) is None)
av, video = make_latent([40, 15, 3, 15])  # 内点的后镜 3t → 前瞻取整后 0 → 不可认证
check("内点后镜过短无前瞻 → None", ao._frame_cache_plan(av, video, 0) is None)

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

# 全局相位补差（2026-12-03 dv2，tools/exp_frame_cache_phase2.py v6 实验逐位
# 认证）：真实成片首镜 ≡2（carry 头）→ 全部内点镜 vo%5=2——prev_t=10+2=12
# 把切片起点拉回全局 ≡0（块网格与整片同相），head_cut=frames(12)=39 自动
# 多裁 5 帧（=前镜尾 blend 写出帧），切片长 ≡2 mod 5 尾无 pad。
av, video = make_latent([47, 15], head_trim=22)
plan = ao._frame_cache_plan(av, video, 22)
check("真实成片形态（首镜≡2→内点 vo≡2）→ 补相计划通过",
      plan is not None and len(plan["spans"]) == 2)
sp0 = plan["spans"][0] if plan else None
sp1 = plan["spans"][1] if plan else None
check(f"首跨整窗原样（head_cut=22/span={frames_of(47) - 22}）实得 "
      f"{sp0 and (sp0['head_cut'], sp0['span_frames'])}",
      sp0 is not None and sp0["head_cut"] == 22
      and sp0["span_frames"] == frames_of(47) - 22 and sp0["prev_t"] == 0)
check(f"内点补相 prev_t=12 实得 {sp1 and sp1['prev_t']}",
      sp1 is not None and sp1["prev_t"] == 12)
check(f"内点 head_cut=39（frames(12)=34+5，相位自动吸收）实得 {sp1 and sp1['head_cut']}",
      sp1 is not None and sp1["head_cut"] == 39)
check(f"内点 span_frames=51（frames(15)）实得 {sp1 and sp1['span_frames']}",
      sp1 is not None and sp1["span_frames"] == frames_of(15))
# [47,15] 的 15t 跨是末跨：next_t=0（v6 A2 认证形态）；带后置的相位 2 内点
# 另用 [47,15,30] 断言（v6 A1/B 认证形态）。
check("末跨相位 2 next_t=0", sp1 is not None and sp1["next_t"] == 0)
av, video = make_latent([47, 15, 30], head_trim=22)
plan = ao._frame_cache_plan(av, video, 22)
sp_mid = plan["spans"][1] if plan else None
check("三跨真实形态计划通过", plan is not None and len(plan["spans"]) == 3)
check(f"相位2内点（带后置）prev_t=12/next_t=5 实得 {sp_mid and (sp_mid['prev_t'], sp_mid['next_t'])}",
      sp_mid is not None and sp_mid["prev_t"] == 12 and sp_mid["next_t"] == 5)
check(f"相位2内点（带后置）head_cut=39/span=51 实得 {sp_mid and (sp_mid['head_cut'], sp_mid['span_frames'])}",
      sp_mid is not None and sp_mid["head_cut"] == 39 and sp_mid["span_frames"] == frames_of(15))
check("交付守恒：head_trim+Σspan = 全片帧数",
      22 + (sp0["span_frames"] if sp0 else 0) + (sp1["span_frames"] if sp1 else 0)
      == frames_of(47 + 15))

# 补相边界：前镜放不下 12t 上下文（7t ≡2 首跨 + 内点 vo≡2）→ 回退整片
av, video = make_latent([7, 15], head_trim=22)
check("前镜 7t < 12t 补相上下文 → None", ao._frame_cache_plan(av, video, 22) is None)
# 补相下限恰好够：前镜 12t（≡2 首跨）+ 内点 vo≡2 → prev_t=12 通过
av, video = make_latent([12, 15], head_trim=22)
plan = ao._frame_cache_plan(av, video, 22)
check("前镜恰 12t → 补相通过",
      plan is not None and plan["spans"][1]["prev_t"] == 12
      and plan["spans"][1]["head_cut"] == 39)

# 交付长度守恒（全相位 0 形态：Σspan_frames = 全片帧数）
av, video = make_latent([10, 30])
plan = ao._frame_cache_plan(av, video, 0)
total_deliver = sum(s["span_frames"] for s in plan["spans"])
check(f"交付守恒：Σ={total_deliver} = frames(40)={frames_of(40)}",
      total_deliver == frames_of(40))

# ── ④ T8 契约补章（2026-12-03）：一跑 guider 经 SCA 交出裸张量，输出 dict =
# 空白模板 copy——真实章随 runtime dict 随行，解码侧 _apply_runtime_layout 换章
_tmpl_layout = {"version": 1, "pass": "template", "segments": [
    {"segment": 1, "video_offset": 0, "video_tokens": 54, "audio_offset": 0, "audio_steps": 54 * 7},
    {"segment": 2, "video_offset": 54, "video_tokens": 37, "audio_offset": 54 * 7, "audio_steps": 37 * 7},
]}
_tmpl_latent = {"samples": None, "gh_h3_audio_mode": "native", "lk_layout": _tmpl_layout}
_honest = {"version": 1, "pass": "first", "bundle_dir": "bd", "segments": [
    {"segment": 1, "video_offset": 0, "video_tokens": 47, "audio_offset": 0, "audio_steps": 47 * 7, "key": "k0"},
    {"segment": 2, "video_offset": 47, "video_tokens": 30, "audio_offset": 47 * 7, "audio_steps": 30 * 7, "key": "k1"},
]}
_rt = {"clip": None, "video_vae": None, "audio_vae": None,
       "lk_layout": _honest, "gh_h3_audio_mode": "native"}
merged = ao._apply_runtime_layout(_tmpl_latent, _rt)
check("补章：模板章被真实章替换", merged["lk_layout"] is _honest)
check("补章：输入模板 dict 不被原地改写", _tmpl_latent["lk_layout"] is _tmpl_layout)
check("补章：gh_h3_audio_mode 随行", merged.get("gh_h3_audio_mode") == "native")
check("补章：无 stash（runtime 无 lk_layout）→ 原样",
      ao._apply_runtime_layout(_tmpl_latent, {"clip": None})["lk_layout"] is _tmpl_layout)
check("补章：stash 是模板章（pass!=first）→ 不采信",
      ao._apply_runtime_layout(_tmpl_latent, {"lk_layout": _tmpl_layout})["lk_layout"] is _tmpl_layout)
check("补章：runtime 非 dict → 原样",
      ao._apply_runtime_layout(_tmpl_latent, None) is _tmpl_latent)
check("补章：换章后计划可认证（模板章下必拒）",
      ao._frame_cache_plan(_tmpl_latent, torch.zeros(1, 24, 77, 8, 8), 0) is None
      and ao._frame_cache_plan(merged, torch.zeros(1, 24, 77, 8, 8), 0) is not None)

# ── ④b 诚实章让位（2026-12-04 深审收敛）：换章只补模板的缺，绝不覆盖真章
# ——二跑真章被一跑章覆盖=帧缓存键退化一代身份（脏帧洞）；接力真章被跨队列
# 陈旧 runtime 章覆盖=审片按陈旧跨度切片（镜号错内容）。
_second = {"version": 1, "pass": "second", "bundle_dir": "bd", "segments": [
    {"segment": 1, "video_offset": 0, "video_tokens": 47, "audio_offset": 0, "audio_steps": 47 * 7, "key": "r0"},
    {"segment": 2, "video_offset": 47, "video_tokens": 30, "audio_offset": 47 * 7, "audio_steps": 30 * 7, "key": "r1"},
]}
_second_latent = {"samples": None, "gh_h3_audio_mode": "native", "lk_layout": _second}
check("诚实章让位：二跑真章不被 runtime 一跑章覆盖",
      ao._apply_runtime_layout(_second_latent, _rt)["lk_layout"] is _second)
_relay = {"version": 1, "pass": "first", "bundle_dir": "bd", "segments": [
    {"segment": 1, "video_offset": 0, "video_tokens": 47, "audio_offset": 0, "audio_steps": 47 * 7, "key": "f0"},
    {"segment": 2, "video_offset": 47, "video_tokens": 30, "audio_offset": 47 * 7, "audio_steps": 30 * 7, "key": "f1"},
]}
_relay_latent = {"samples": None, "gh_h3_audio_mode": "native", "lk_layout": _relay}
check("诚实章让位：接力真章不被（跨队列陈旧）runtime 章覆盖",
      ao._apply_runtime_layout(_relay_latent, _rt)["lk_layout"] is _relay)
_stripped = {"version": 1, "pass": "first", "bundle_dir": "bd", "segments": [
    {"segment": 1, "video_offset": 0, "video_tokens": 47, "audio_offset": 0, "audio_steps": 47 * 7},
    {"segment": 2, "video_offset": 47, "video_tokens": 30, "audio_offset": 47 * 7, "audio_steps": 30 * 7},
]}
_stripped_latent = {"samples": None, "gh_h3_audio_mode": "native", "lk_layout": _stripped}
check("诚实章让位：放大剥键产物不被重新盖章（缺键→整片回退）",
      ao._apply_runtime_layout(_stripped_latent, _rt)["lk_layout"] is _stripped)

# 源码级钉死（接线防漂移）：guider 回填 + 解码侧换章必须双双在场
_lv_src = open(os.path.join(_REPO, "gh", "long_video.py"), encoding="utf-8").read()
check("源码钉死：guider sample() 回填真实章到 runtime",
      'self._runtime["lk_layout"] = av_latent["lk_layout"]' in _lv_src
      and "runtime=runtime" in _lv_src)
check("源码钉死：AVDecode execute 调用 _apply_runtime_layout",
      "av_latent = _apply_runtime_layout(av_latent, runtime)" in
      open(os.path.join(_REPO, "gh", "audio_ops.py"), encoding="utf-8").read())

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
