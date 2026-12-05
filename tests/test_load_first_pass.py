"""一跑接力（束）：从项目束重建打包 AV latent 的正确性。

钉死三件事：① 裁头规则与一跑缓存语义一致（carry_hash != none → 裁 7 token/36 音频步）；
② layout Σ == 张量长度、偏移连续；③ 缺镜/缺文件给出可行动的报错。
"""
import os, sys, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, _REPO)
sys.path.insert(0, COMFY)

import torch
import comfy.nested_tensor
from gh import bundle as bundle_mod
from gh import long_video

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

V = lambda t: torch.randn(1, 24, t, 8, 8)
A = lambda s: torch.randn(1, 32, 2, s)

with tempfile.TemporaryDirectory() as d:
    os.environ["LK_BUNDLE_ROOT"] = d
    # 三镜束（网格真实值：未裁剪跨度 ≡2 mod5、裁剪后跨度 ≡0 mod5，起点相位
    # 0/2/2 满足解码网格不变量）：镜1 无续接（32 tok），镜2/3 带续接头
    # （37 = 30+7 存量）
    shots = [
        {"index": 0, "carry": "none", "v": 32, "av": 36},
        {"index": 1, "carry": "a" * 64, "v": 37, "av": 72},
        {"index": 2, "carry": "b" * 64, "v": 37, "av": 72},
    ]
    manifest = {"first": {}}
    for s in shots:
        key = f"key{s['index']:02d}" * 8
        bundle_mod.save_segment(d, bundle_mod.PASS_FIRST, s["index"],
                                V(s["v"]), A(s["av"]), key=key)
        bundle_mod.note_segment(
            manifest, bundle_mod.PASS_FIRST, s["index"],
            key=key, spec_hash=f"spec{s['index']}", carry_hash=s["carry"],
            seed=1, audio_mode="reference_only",
        )
    bundle_mod.save_manifest(d, manifest)

    plan = {
        "segments": [{"segment": i + 1} for i in range(3)],
        "count": 3,
        # 编排节点的真实形状：1 基闭区间（R1-C 发现1 曾按 0 基读 → 全片必报错）
        "range": {"start": 1, "end": 3},
        "latent_continue": True,
        "audio_mode": "reference_only",
        "bundle_dir": d,
        "cache_enabled": True,
    }
    out = long_video.LKH3LoadFirstPassGH.execute(segments=plan)[0]
    v, a = out["samples"].unbind()
    lay = out["lk_layout"]

    check("裁头：Σtokens = 32+30+30 = 92", int(v.shape[2]) == 92)
    check("裁头：Σaudio = 36*3 = 108", int(a.shape[-1]) == 108)
    check("layout Σ == 张量", sum(e["video_tokens"] for e in lay["segments"]) == int(v.shape[2]))
    check("layout 音频 Σ == 张量", sum(e["audio_steps"] for e in lay["segments"]) == int(a.shape[-1]))
    offs = [(e["video_offset"], e["video_offset"] + e["video_tokens"]) for e in lay["segments"]]
    check("偏移连续无缝", offs[0][0] == 0 and all(offs[i][1] == offs[i+1][0] for i in range(2)) and offs[-1][1] == 92)
    check("解码网格对齐（起点相位 0/2/2）",
          [e["video_offset"] % 5 for e in lay["segments"]] == [0, 2, 2])
    check("段号 1-3", [e["segment"] for e in lay["segments"]] == [1, 2, 3])
    check("pass=first / video_hw", lay["pass"] == "first" and lay["video_hw"] == [8, 8])
    check("audio_mode 透传", out["gh_h3_audio_mode"] == "reference_only")
    parts = []
    for s in shots:
        dseg = bundle_mod.load_segment(d, bundle_mod.PASS_FIRST, s["index"],
                                       key=f"key{s['index']:02d}" * 8)
        trim = 7 if s["carry"] != "none" else 0
        parts.append(dseg["video"][..., trim:, :, :])
    expected_video = torch.cat(parts, dim=2)
    check("逐位 = 手工裁头拼接", bool(torch.equal(v, expected_video)))

    # 子范围：range {2,3} → 只载镜 2-3（1 基）。注意：两镜皆裁剪跨度，片段
    # 解码网格从自身 0 重启 → 按设计触发「片段网格重启」告警（不阻断）。
    plan_sub = dict(plan, range={"start": 2, "end": 3})
    out_sub = long_video.LKH3LoadFirstPassGH.execute(segments=plan_sub)[0]
    vs, _as = out_sub["samples"].unbind()
    check("子范围 1 基：只载镜 2-3（各 30 token）", int(vs.shape[2]) == 60
          and [e["segment"] for e in out_sub["lk_layout"]["segments"]] == [2, 3])

    # 解码网格检查器（纯函数）：三种布局的判定钉死
    check("检查器：整片对齐布局零违规", long_video._clip_grid_misaligned(
        [(1, 32, False), (2, 40, True), (3, 30, True)]) == [])
    check("检查器：冷启动跨度漂移其后边界", long_video._clip_grid_misaligned(
        [(1, 32, False), (2, 37, False), (3, 37, True)]) ==
        [(2, 0, 2), (3, 2, 4)])
    check("检查器：片段重启使裁剪首镜错位", long_video._clip_grid_misaligned(
        [(2, 30, True), (3, 30, True)]) == [(2, 2, 0), (3, 2, 0)])

    # 缺镜报错可行动（range 指向超出草稿的镜）
    plan_bad = dict(plan, range={"start": 1, "end": 6})
    try:
        long_video.LKH3LoadFirstPassGH.execute(segments=plan_bad)
        check("缺镜抛错", False)
    except RuntimeError as e:
        check("缺镜抛错且提示先跑草稿", "run the draft (first pass) once first" in str(e))

    # 无缓存束报错可行动
    plan_nocache = dict(plan, bundle_dir=None, cache_enabled=False)
    try:
        long_video.LKH3LoadFirstPassGH.execute(segments=plan_nocache)
        check("无缓存抛错", False)
    except ValueError as e:
        check("无缓存抛错且提示开启缓存", "needs the project bundle cache" in str(e))

# 解码网格不变量（2026-11-18 频闪根因）：冷启动镜（无续接头、全长 ≡2 mod5）
# 使其后镜头边界相位漂移——全片接力（start==0）必须受控中止并指认镜头。
with tempfile.TemporaryDirectory() as d2:
    os.environ["LK_BUNDLE_ROOT"] = d2
    shots_bad = [
        {"index": 0, "carry": "none", "v": 32, "av": 36},
        # 镜2 冷启动（carry=none、全长 37 ≡2）：其后所有边界相位漂移
        {"index": 1, "carry": "none", "v": 37, "av": 72},
        {"index": 2, "carry": "c" * 64, "v": 37, "av": 72},
    ]
    manifest = {"first": {}}
    for s in shots_bad:
        key = f"kbad{s['index']:02d}" * 8
        bundle_mod.save_segment(d2, bundle_mod.PASS_FIRST, s["index"],
                                V(s["v"]), A(s["av"]), key=key)
        bundle_mod.note_segment(
            manifest, bundle_mod.PASS_FIRST, s["index"],
            key=key, spec_hash=f"spec{s['index']}", carry_hash=s["carry"],
            seed=1, audio_mode="reference_only",
        )
    bundle_mod.save_manifest(d2, manifest)
    plan_bad = {
        "segments": [{"segment": i + 1} for i in range(3)],
        "count": 3,
        "range": {"start": 1, "end": 3},
        "latent_continue": True,
        "audio_mode": "reference_only",
        "bundle_dir": d2,
        "cache_enabled": True,
    }
    try:
        long_video.LKH3LoadFirstPassGH.execute(segments=plan_bad)
        check("错位束全片接力抛错", False)
    except RuntimeError as e:
        check("错位束全片接力抛错且指认镜头/给 remedy",
              "decode grid alignment" in str(e) and "shot2" in str(e) and "Rerun the draft arm" in str(e))
    # 同一错位束按片段接力（start>0）：告警放行，不抛错
    plan_frag = dict(plan_bad, range={"start": 2, "end": 3})
    out_frag = long_video.LKH3LoadFirstPassGH.execute(segments=plan_frag)[0]
    check("错位束片段接力放行（告警不阻断）",
          int(out_frag["samples"].unbind()[0].shape[2]) == 67)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
