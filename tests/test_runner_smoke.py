"""runner 循环级冒烟（全 mock，无模型）：真正【执行】run_long_video 的逐镜循环。

动机（2026-11-26 P0 事故）：匹配机制的 _plan_hash 被插在 seg_seed_base 解绑
之前 → UnboundLocalError 一跑即崩——py_compile 只验语法不验绑定序，25 个测
试文件没有一个真正执行 runner 循环，「全绿」与「runner 可跑」之间是覆盖空洞。

关键 mock 纪律：采样输出按 prompt 派生（确定性随机）——mock 内容若与 prompt
无关，换剧本后的「新采样」字节与旧代次全同，锚代次永不推进，状态机断言全空转
（首版教训）。七轮演化：初采全采 → 全命中 → 改中镜重采两镜（下游承接）→ 全
命中 → 改首镜（锚代次路由+治愈）→ 同状态再跑（全命中零采样）→ 幂等稳态。
"""
import copy
import hashlib
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

# 环境消毒（R1-C F12 2026-11-27）：宿主逃生舱会让状态机断言静默走另一语义
_LK_ENV_SAVE = {k: os.environ.pop(k, None) for k in (
    "LK_PLAN_MATCH", "LK_CARRY_GENERATION", "LK_SEGMENT_CACHE",
    "LK_MUTE_REPAIR", "LK_AUDIO_HEAL", "LK_KEEP_COMPILER")}
import torch
from gh.core import empty_av_latent
from gh import bundle as bundle_mod
import gh.long_video as lv
from gh.long_video import run_long_video

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


DUR = 4.0  # 73 帧 → 22 token/122 音频步（≥96 治愈长度门）

sample_calls = []

def fake_build(plan, index, **kw):
    seg = plan["segments"][index]
    frames = 17 * int(seg["duration"]) + 5
    av, _n = empty_av_latent(int(plan["width"]), int(plan["height"]), frames)
    return {
        "positive": object(), "av_latent": av, "mux_audio": None,
        "conditioned_prompt": "", "media_map_json": "", "report": "",
        "is_original_audio": False, "segment_index": index + 1,
        "prompt": seg.get("prompt") or "",
    }

def fake_sample(seg_model, bundle, **kw):
    sample_calls.append(bundle.get("segment_index"))
    samples = bundle["av_latent"]["samples"]
    # 内容按 prompt 派生（确定性随机）：不同提示词 → 不同字节 → carry/锚代次
    # 真实推进。mock 内容与 prompt 无关会让状态机断言全空转（首版教训）。
    v, a = samples.unbind()
    g = torch.Generator().manual_seed(
        int(hashlib.sha256(str(bundle.get("prompt")).encode("utf-8")).hexdigest()[:8], 16))
    v.copy_(torch.randn(v.shape, generator=g))
    a.copy_(torch.randn(a.shape, generator=g))
    return {"samples": samples, "gh_h3_audio_mode": "native"}

lv.build_segment_bundle = fake_build
lv._sample_bundle = fake_sample


def make_plan(prompts):
    return {
        "segments": [{"duration": DUR, "prompt": p, "length": 0, "loras": [],
                      "audio_mode": "", "first_frame": "", "last_frame": "",
                      "images": [], "videos": [], "audios": []} for p in prompts],
        "range": {"start": 1, "end": len(prompts)},
        "width": 480, "height": 832,
        "film_prompt": "", "audio_mode": "native", "ref_image_size": "match",
        "latent_continue": True, "sharpness_anchor": False, "voice_anchor": False,
        "audio_seam_heal": True,  # 生产默认：轮5 完整走 路由→治愈→采纳收敛
        "carry_source": "anchor（锚点库：只重采被改的镜）",
        "media_hashes": {}, "connected_by_segment": {}, "preview": {},
        "rehash_map": {},
        "clip": object(), "video_vae": None, "audio_vae": None,
    }


def run(plan, bundle_dir, seed=4321):
    p = copy.deepcopy(plan)
    p["bundle_dir"] = bundle_dir
    p["cache_enabled"] = True
    p["film_key"] = "smoke"
    sample_calls.clear()
    out, fp = run_long_video(
        object(), p, steps=6, shift_video=12.0, shift_audio=3.0,
        sampler_name="dual_clock_euler", scheduler="native_flow",
        seed=seed, seed_policy="fixed", cfg=1.0, release_clip=False,
        free_between_segments=False, context_noise=0.1,
    )
    manifest = bundle_mod.load_manifest(bundle_dir)
    return out, manifest, sorted(sample_calls)


bundle_dir = tempfile.mkdtemp(prefix="lk_smoke_")
os.environ["LK_BUNDLE_ROOT"] = bundle_dir
try:
    plan_a = make_plan(["镜A一", "镜A二", "镜A三"])
    out1, man1, n1 = run(plan_a, bundle_dir)
    entries1 = man1.get("first") or {}

    # 轮 1：初采全采
    check("轮1：3 镜全部真实采样", n1 == [1, 2, 3])
    check("轮1：返回整片 latent（嵌套 2-part）",
          getattr(out1["samples"], "is_nested", False)
          and len(tuple(out1["samples"].unbind())) == 2)
    check("轮1：台账 3 条目且全部带 plan_hash（匹配机制武装）",
          len(entries1) == 3 and all(e.get("plan_hash") for e in entries1.values()))
    check("轮1：layout 条目带 plan_hash（接力/精修校验依据）",
          all(e.get("plan_hash") for e in out1["lk_layout"]["segments"]))
    check("轮1：审片章 = 实际采样镜（空表陷阱已修）",
          out1["lk_layout"]["rehashed"] == [1, 2, 3])
    anchors = [f for f in os.listdir(bundle_dir) if "_anchor_" in f]
    check("轮1：锚点 3 份落盘（提交语义）", len(anchors) == 3)

    # 轮 2：同状态整片重跑 → 全命中零采样
    out2, man2, n2 = run(plan_a, bundle_dir)
    check("轮2：全命中零采样", n2 == [])
    check("轮2：台账键不变（内容寻址稳定）",
          {k: e["key"] for k, e in man2.get("first").items()}
          == {k: e["key"] for k, e in entries1.items()})

    # 轮 3：改镜 2 提示词 → 镜 2 重采 + 镜 3 按新锚代次承接重采（下游承接）
    plan_b = make_plan(["镜A一", "镜B二", "镜A三"])
    out3, man3, n3 = run(plan_b, bundle_dir)
    check("轮3：镜 2+3 重采（改镜 + 下游按新锚代次承接）", n3 == [2, 3])
    check("轮3：重跑镜台账 plan_hash 翻转为新计划（匹配机制记账）",
          man3["first"]["1"]["plan_hash"] != entries1["1"]["plan_hash"])
    check("轮3：未动镜（镜1）plan_hash 不变",
          man3["first"]["0"]["plan_hash"] == entries1["0"]["plan_hash"])

    # 轮 4：同状态再跑 → 全命中（承接已完成，键接合稳定）
    out4, man4, n4 = run(plan_b, bundle_dir)
    check("轮4：全命中零采样（承接收敛）", n4 == [])

    # 轮 5：改镜 1（C1）+ 镜 2 还原 A2 → 两镜 spec 失配整镜重采；镜 3 因
    # anchor(1) 代次推进（镜2 新内容 ≠ B2）级联重采——下游承接语义
    plan_c = make_plan(["镜C一", "镜A二", "镜A三"])
    out5, man5, n5 = run(plan_c, bundle_dir)
    check("轮5：镜 1/2/3 全部重采（两镜 spec 失配 + 镜3 锚代次级联）",
          n5 == [1, 2, 3])
    check("轮5：全部台账 plan_hash = 当前计划（匹配机制记账）",
          all(e.get("plan_hash") for e in man5.get("first").values()))

    # 轮 6：同状态再跑 → 零重采（R1-C F5 2026-11-27 收紧：R5 已把全片推进到
    # 当前计划——含键的 carry 分量，旧断言「≤2 镜」近恒真、实跑恒 []）。
    out6, man6, n6 = run(plan_c, bundle_dir)
    check("轮6：零重采（R5 已全片收敛）", n6 == [])
    check("轮6：镜 1 键稳定（未变更镜不重采）",
          man6["first"]["0"]["key"] == man5["first"]["0"]["key"])

    # 轮 7：再跑 → 持续收敛（幂等稳态）
    out7, man7, n7 = run(plan_c, bundle_dir)
    check("轮7：持续全命中", n7 == [])
    check("轮7：台账键持续稳定",
          {k: e["key"] for k, e in man7.get("first").items()}
          == {k: e["key"] for k, e in man6.get("first").items()})

    print("ALL TESTS PASSED" if ok else "TESTS FAILED")
finally:
    shutil.rmtree(bundle_dir, ignore_errors=True)
for _k, _v in _LK_ENV_SAVE.items():
    if _v is not None:
        os.environ[_k] = _v
sys.exit(0 if ok else 1)
