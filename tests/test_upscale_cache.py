"""逐镜放大缓存：接力队列里没改的段命中缓存，跳过最贵的 dense 前向。

钉死：① 首跑每段一次前向 + 缓存文件落盘；② 二跑全命中（0 次前向）且输出与
首跑逐位一致；③ 固定窗回退模式不缓存（键不稳定）。
"""
import os, sys, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, _REPO)
sys.path.insert(0, COMFY)

import json
import torch
import comfy.model_management
from gh import learned_upscale as lu

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

# CPU + 随机权重假模型（与 test_learned_upscale 同款做法）
comfy.model_management.get_torch_device = lambda: torch.device("cpu")
model = lu.MiniMaxH3LearnedResizer3D()
model.eval()

class _Entry:
    def __init__(self, m):
        self.model = m

lu._load_model = lambda name, precision: _Entry(model)

calls = []
_orig_forward = lu._dense_network_forward
def _counting_forward(model, normalized, eff, th, tw):
    calls.append(1)
    return _orig_forward(model, normalized, eff, th, tw)
lu._dense_network_forward = _counting_forward

def build_latent(seed=1):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(1, 24, 16, 8, 8, generator=g)
    audio = torch.randn(1, 32, 2, 128, generator=g)
    layout = {"version": 1, "pass": "first", "segments": [
        {"segment": 1, "video_offset": 0, "video_tokens": 8, "audio_offset": 0, "audio_steps": 64},
        {"segment": 2, "video_offset": 8, "video_tokens": 8, "audio_offset": 64, "audio_steps": 64},
    ]}
    return {"samples": __import__("comfy.nested_tensor", fromlist=["x"]).NestedTensor((video, audio)),
            "gh_h3_audio_mode": "reference_only", "lk_layout": layout}

def run(bundle_dir):
    plan = {"segments": [{"segment": i} for i in range(2)],
            "bundle_dir": bundle_dir, "cache_enabled": True}
    calls.clear()
    out, w, h, report = lu.learned_upscale_h3_av_latent(
        av_latent=build_latent(), model_name="fake.safetensors", scale_by=1.5,
        precision="fp32", release_policy="keep_loaded",
        chunk_mode="segments", chunk_window=96, segments_plan=plan,
    )
    return out, len(calls), json.loads(report)

with tempfile.TemporaryDirectory() as d:
    os.environ["LK_BUNDLE_ROOT"] = d
    out1, calls1, rep1 = run(d)
    check(f"首跑：每段一次前向（{calls1} 次 / 2 段）", calls1 == 2)
    check("首跑 report count=2", rep1["chunks"]["count"] == 2)
    files = [f for f in os.listdir(d) if f.endswith("_us_") or "_us_" in f]
    check("缓存文件落盘 2 个", len(files) == 2)

    v1, a1 = out1["samples"].unbind()
    out2, calls2, rep2 = run(d)
    check(f"二跑：全命中 0 次前向（{calls2} 次）", calls2 == 0)
    v2, a2 = out2["samples"].unbind()
    check("二跑输出与首跑逐位一致", bool(torch.equal(v1, v2) and torch.equal(a1, a2)))

    # 换 seed（内容变）→ 该段重算
    calls.clear()
    lu.learned_upscale_h3_av_latent(
        av_latent=build_latent(seed=2), model_name="fake.safetensors", scale_by=1.5,
        precision="fp32", release_policy="keep_loaded",
        chunk_mode="segments", chunk_window=96,
        segments_plan={"segments": [{"segment": i} for i in range(2)],
                       "bundle_dir": d, "cache_enabled": True},
    )
    check(f"内容变化 → 重算（{len(calls)} 次 / 2 段）", len(calls) == 2)

    # 模板布局治愈（R1-C 发现2）：plan 线携带 template 全时长布局（SCA 透传
    # 形态）且潜空间无自带布局 → 7×n 治愈重推导真实分段 → segments 模式 +
    # 缓存生效（修复前此处恒回退 fixed、缓存死路）
    calls.clear()
    with tempfile.TemporaryDirectory() as d3:
        os.environ["LK_BUNDLE_ROOT"] = d3
        g = torch.Generator().manual_seed(3)
        video_t = torch.randn(1, 24, 16, 8, 8, generator=g)
        audio_t = torch.randn(1, 32, 2, 128, generator=g)
        # template 形状：窗口跨度 = 诚实跨度 + 每续接镜 7 token（2 段全携带 → Σ=30 vs 张量 16）
        tmpl_layout = {"version": 1, "pass": "template", "segments": [
            {"segment": 1, "video_offset": 0, "video_tokens": 9, "audio_offset": 0, "audio_steps": 72},
            {"segment": 2, "video_offset": 9, "video_tokens": 21, "audio_offset": 72, "audio_steps": 56},
        ]}
        latent_tmpl = {"samples": __import__("comfy.nested_tensor", fromlist=["x"]).NestedTensor((video_t, audio_t)),
                       "gh_h3_audio_mode": "reference_only", "lk_layout": tmpl_layout}
        plan_tmpl = {"segments": [{"segment": i} for i in range(2)],
                     "bundle_dir": d3, "cache_enabled": True,
                     "lk_layout": tmpl_layout}
        out_t, calls_t, _rt1, _rt2 = lu.learned_upscale_h3_av_latent(
            av_latent=latent_tmpl, model_name="fake.safetensors", scale_by=1.5,
            precision="fp32", release_policy="keep_loaded",
            chunk_mode="segments", chunk_window=96, segments_plan=plan_tmpl,
        )
        rep = json.loads(_rt2)
        check(f"template 布局治愈 → segments 模式（{rep['chunks']['effective_mode']}，{len(calls)} 前向=2 段）",
              rep["chunks"]["effective_mode"] == "segments" and len(calls) == 2)
        calls.clear()
        lu.learned_upscale_h3_av_latent(
            av_latent=latent_tmpl, model_name="fake.safetensors", scale_by=1.5,
            precision="fp32", release_policy="keep_loaded",
            chunk_mode="segments", chunk_window=96, segments_plan=plan_tmpl,
        )
        check(f"治愈后第二轮全命中（{len(calls)} 次）", len(calls) == 0)
        v_t1 = out_t["samples"].unbind()[0]

    # 固定窗回退：不缓存（键随窗口漂移不稳定）
    with tempfile.TemporaryDirectory() as d2:
        os.environ["LK_BUNDLE_ROOT"] = d2
        plan2 = {"segments": [{"segment": i} for i in range(2)],
                 "bundle_dir": d2, "cache_enabled": True}
        calls.clear()
        lu.learned_upscale_h3_av_latent(
            av_latent=build_latent(), model_name="fake.safetensors", scale_by=1.5,
            precision="fp32", release_policy="keep_loaded",
            chunk_mode="whole", chunk_window=96, segments_plan=plan2,
        )
        check(f"固定窗首跑正常前向（{len(calls)} 次 = 1 窗）", len(calls) == 1)
        check("固定窗不落缓存文件", not [f for f in os.listdir(d2) if "_us_" in f])
        calls.clear()
        lu.learned_upscale_h3_av_latent(
            av_latent=build_latent(), model_name="fake.safetensors", scale_by=1.5,
            precision="fp32", release_policy="keep_loaded",
            chunk_mode="whole", chunk_window=96, segments_plan=plan2,
        )
        check(f"固定窗二跑同样重算（{len(calls)} 次）", len(calls) == 1)

    # ── us 键出口语义（2026-12-04 深审 A-P3-3 钉守：帧缓存脏帧洞的承重墙）──
    # 放大产物是【新内容】——segments 模式出口段键必须重盖为 us 键（前向输
    # 入切片哈希）；fixed/whole 模式与键不齐情形出口剥键（下游帧缓存臂回退
    # 整片）；输出 layout 逐对象钉死，绝不与输入共享可变体。
    with tempfile.TemporaryDirectory() as d5:
        os.environ["LK_BUNDLE_ROOT"] = d5
        lat5 = build_latent()
        in_segs = lat5["lk_layout"]["segments"]
        in_segs[0]["key"] = "one_run_in0"
        in_segs[1]["key"] = "one_run_in1"
        plan5 = {"segments": [{"segment": i} for i in range(2)],
                 "bundle_dir": d5, "cache_enabled": True}
        out5, _w5, _h5, _r5 = lu.learned_upscale_h3_av_latent(
            av_latent=lat5, model_name="fake.safetensors", scale_by=1.5,
            precision="fp32", release_policy="keep_loaded",
            chunk_mode="segments", chunk_window=96, segments_plan=plan5)
        out_segs = out5["lk_layout"]["segments"]
        check("segments 模式：出口段键=us 键重盖（存在、非空、≠输入键）",
              len(out_segs) == 2
              and all(isinstance(e.get("key"), str) and e["key"] for e in out_segs)
              and out_segs[0]["key"] != "one_run_in0"
              and out_segs[1]["key"] != "one_run_in1")
        check("逐对象钉死：输入 layout 段（dict 身份与键值）不被污染",
              in_segs[0]["key"] == "one_run_in0" and in_segs[1]["key"] == "one_run_in1"
              and out5["lk_layout"] is not lat5["lk_layout"]
              and out_segs[0] is not in_segs[0])
    with tempfile.TemporaryDirectory() as d6:
        os.environ["LK_BUNDLE_ROOT"] = d6
        lat6 = build_latent()
        lat6["lk_layout"]["segments"][0]["key"] = "whole_in0"
        lat6["lk_layout"]["segments"][1]["key"] = "whole_in1"
        plan6 = {"segments": [{"segment": i} for i in range(2)],
                 "bundle_dir": d6, "cache_enabled": True}
        out6, _w6, _h6, _r6 = lu.learned_upscale_h3_av_latent(
            av_latent=lat6, model_name="fake.safetensors", scale_by=1.5,
            precision="fp32", release_policy="keep_loaded",
            chunk_mode="whole", chunk_window=96, segments_plan=plan6)
        check("whole 模式：出口段键已剥（下游帧缓存臂安全回退整片）",
              all("key" not in e for e in out6["lk_layout"]["segments"]))
        check("whole 模式：输入 layout 段键不被顺手剥掉",
              lat6["lk_layout"]["segments"][0]["key"] == "whole_in0")

lu._dense_network_forward = _orig_forward  # 恢复（套件若被聚合收集不串味）
print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
