"""run_refine_segments runner 级冒烟（全 mock，无模型）——精修循环首次测试触达。

动机（2026-12-04）：精修预构建（阶段A）与采样循环此前零测试触达
（grep run_refine_segments tests/ 零命中）。条件化落盘缓存挂在预构建循环内，
必须真执行验证五轮状态机：
①首轮全构建+落盘 → ②同参二轮全命中（build 计数不变、采样零次、输出逐位一致）
→ ③rehash 单镜换种（条件化仍全命中、仅该镜重采样=收益主场景）
→ ④改单镜 prompt（仅该镜重建+重采）→ ⑤LK_COND_CACHE=0 时全构建（零失效门）。

mock 纪律（同 test_runner_smoke 教训）：条件化/采样内容按 prompt 派生确定性
随机——内容与 prompt 无关会让「改 prompt 重建」断言空转。fake bundle 必须
torch.save 可序列化（写臂会真落盘）：positive=[[张量, dict]]，禁 object()。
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

# 环境消毒：宿主残留旋钮会让状态机断言静默走另一语义
_LK_ENV_SAVE = {k: os.environ.pop(k, None) for k in (
    "LK_COND_CACHE", "LK_COND_CACHE_GB", "LK_SEGMENT_CACHE",
    "LK_PLAN_MATCH", "LK_CARRY_GENERATION", "LK_KEEP_COMPILER")}
import torch
import comfy.nested_tensor
from gh.core import empty_av_latent
from gh import bundle as bundle_mod
import gh.long_video as lv
from gh.long_video import run_refine_segments

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


DUR = 4.0
FRAMES = 17 * int(DUR) + 5  # 73 帧

build_calls = []
sample_calls = []
sigma_calls = []

def _phash(text):
    return int(hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:8], 16)

def fake_build(plan, index, **kw):
    build_calls.append(index)
    seg = plan["segments"][index]
    frames = 17 * int(seg["duration"]) + 5
    av, _n = empty_av_latent(int(plan["width"]), int(plan["height"]), frames)
    g = torch.Generator().manual_seed(_phash(seg.get("prompt") or ""))
    # torch.save 可序列化载荷（写臂真落盘）：positive=[[张量, dict]]
    return {
        "positive": [[torch.randn(4, 8, generator=g),
                      {"minimax_frame_count": frames,
                       "minimax_keyframes": [], "minimax_refs": []}]],
        "av_latent": av, "mux_audio": None,
        "conditioned_prompt": "", "media_map_json": "", "report": "",
        "video_vae": None, "audio_vae": None,
        "width": int(plan["width"]), "height": int(plan["height"]),
        "length": frames, "duration_seconds": seg["duration"],
        "resolved_mode": "all_reference", "is_original_audio": False,
        "segment_index": index + 1, "prompt": seg.get("prompt") or "",
    }

def fake_sample(seg_model, bundle, **kw):
    sample_calls.append(bundle.get("segment_index"))
    sigma_calls.append(kw.get("external_sigmas"))
    samples = bundle["av_latent"]["samples"]
    v, a = samples.unbind()
    # 种子=prompt+输入窗口内容：草稿臂换代次（内容变）必须推出新采样字节，
    # 否则「重采镜内容真实推进」断言空转（runner_smoke 同款教训的精修版）。
    seed_val = (_phash("sample|" + str(bundle.get("prompt")))
                ^ int(v.detach().float().abs().sum().item() * 1000)) & 0x7FFFFFFF
    g = torch.Generator().manual_seed(seed_val)
    # 返回全新张量（不 copy_ 进窗口）：窗口可能是输入 refined 的视图，
    # 原地写会污染跨轮内容指纹（轮 2 键漂移假象）。
    nv = torch.randn(v.shape, generator=g, dtype=v.dtype)
    na = torch.randn(a.shape, generator=g, dtype=a.dtype)
    return {"samples": comfy.nested_tensor.NestedTensor((nv, na)),
            "gh_h3_audio_mode": "native"}

lv._load_clip = lambda plan: object()
lv.build_segment_bundle = fake_build
lv._sample_bundle = fake_sample


def make_plan(prompts, rehash=None):
    return {
        "segments": [{"duration": DUR, "prompt": p, "length": 0, "loras": [],
                      "audio_mode": "", "first_frame": "", "last_frame": "",
                      "images": [], "videos": [], "audios": []} for p in prompts],
        "range": {"start": 1, "end": len(prompts)},
        "width": 480, "height": 832,
        "film_prompt": "", "audio_mode": "native", "ref_image_size": "match",
        "latent_continue": False,  # 跳过续接跨度校验（测试布局是全时长直排）
        "sharpness_anchor": False, "voice_anchor": False, "audio_seam_heal": False,
        "media_hashes": {}, "connected_by_segment": {}, "preview": {},
        "rehash_map": (rehash or {}),
        "clip": None, "video_vae": None, "audio_vae": None,
    }


def make_refined(n=3, mutate=None):
    """仿真放大后的整片嵌套 AV latent + lk_layout（全时长跨度直排）。
    mutate=镜序号（0 基）：该镜切片换新随机内容——仿真草稿臂抽卡换了代次
    （精修臂 take 恒不推进（allow_advance=False），抽卡的精修侧形态=上游
    内容变更→内容键失配单镜重采）。"""
    v_parts, a_parts, segs = [], [], []
    v_off = a_off = 0
    for i in range(n):
        av, _n = empty_av_latent(480, 832, FRAMES)
        v, a = av["samples"].unbind()
        if mutate is not None and i == mutate:
            g = torch.Generator().manual_seed(99000 + i)
            v = torch.randn(v.shape, generator=g, dtype=v.dtype)
            a = torch.randn(a.shape, generator=g, dtype=a.dtype)
        vt, at = int(v.shape[2]), int(a.shape[-1])
        segs.append({"video_offset": v_off, "video_tokens": vt,
                     "audio_offset": a_off, "audio_steps": at, "frames": FRAMES})
        v_off += vt
        a_off += at
        v_parts.append(v)
        a_parts.append(a)
    video = torch.cat(v_parts, dim=2)
    audio = torch.cat(a_parts, dim=-1)
    return {
        "samples": comfy.nested_tensor.NestedTensor((video, audio)),
        "lk_layout": {"version": 1, "pass": "second",
                      "range": {"start": 1, "end": n},
                      "video_hw": [int(video.shape[3]), int(video.shape[4])],
                      "segments": segs},
    }


def run(plan, bundle_dir, refined, seed=4321):
    p = copy.deepcopy(plan)
    p["bundle_dir"] = bundle_dir
    p["cache_enabled"] = True
    p["film_key"] = "smoke_refine"
    build_calls.clear()
    sample_calls.clear()
    sigma_calls.clear()
    out, fp = run_refine_segments(
        object(), p, refined, base_steps=8, coarse_steps=2,
        shift_video=12.0, shift_audio=3.0, sampler_name="lcm", scheduler="native_flow",
        seed=seed, seed_policy="fixed", cfg=1.0, release_clip=False,
        free_between_segments=False, audio_policy="keep",
        external_sigmas=torch.tensor([0.5, 0.25, 0.0]),
    )
    return out


def out_parts(out):
    v, a = out["samples"].unbind()
    return v.detach().clone(), a.detach().clone()


bundle_dir = tempfile.mkdtemp(prefix="lk_refine_smoke_")
os.environ["LK_BUNDLE_ROOT"] = bundle_dir
try:
    plan_a = make_plan(["镜A一", "镜A二", "镜A三"])
    refined = make_refined(3)

    # ── 轮 1：首跑全构建 + 全采样 + cond 落盘 ────────────────────
    b1 = list(build_calls)
    out1 = run(plan_a, bundle_dir, refined)
    check("轮1：3 镜全部真实条件构建", build_calls == [0, 1, 2] and b1 == [])
    check("轮1：3 镜全部真实采样", sample_calls == [1, 2, 3])
    cond_files = [f for f in os.listdir(bundle_dir) if "_cond_" in f and f.endswith(".pt")]
    check("轮1：3 份条件化缓存落盘", len(cond_files) == 3)
    check("轮1：无 .tmp 残留", not [f for f in os.listdir(bundle_dir) if f.endswith(".tmp")])
    v1, a1 = out_parts(out1)

    # ── 轮 2：同参重跑 → 条件化全命中 + 采样全命中（零构建零采样）──
    out2 = run(plan_a, bundle_dir, refined)
    check("轮2：条件化零构建（3 镜全命中）", build_calls == [])
    check("轮2：采样零次（锚命中预构建前判定）", sample_calls == [])
    v2, a2 = out_parts(out2)
    check("轮2：输出与首轮逐位一致", bool(torch.equal(v1, v2) and torch.equal(a1, a2)))
    check("轮2：cond 文件仍 3 份（同键跳过写）",
          len([f for f in os.listdir(bundle_dir) if "_cond_" in f]) == 3)

    # ── 轮 3：草稿臂抽卡换代次（镜 2 上游内容变）→ 条件化全命中、仅该镜重采
    # （精修臂 take 恒不推进 allow_advance=False；抽卡的精修侧形态=上游内容
    # 变更→内容键失配。prompt/媒体不变 ⇒ 探针键不变 ⇒ 零 TE/VAE=收益主场景）──
    refined_r = make_refined(3, mutate=1)
    out3 = run(plan_a, bundle_dir, refined_r)
    check("轮3：条件化零构建（上游换代次不翻探针键）", build_calls == [])
    check("轮3：仅镜 2 重采样", sample_calls == [2])
    v3, a3 = out_parts(out3)
    check("轮3：重采镜内容真实推进（≠旧代次）",
          not bool(torch.equal(v1, v3)))
    check("轮3：未动镜逐位不变",
          bool(torch.equal(v1[:, :, :v1.shape[2] // 3, :], v3[:, :, :v3.shape[2] // 3, :])))

    # ── 轮 4：改镜 2 提示词 → 仅该镜重建 + 重采 ──────────────────
    plan_b = make_plan(["镜A一", "镜B二", "镜A三"])
    out4 = run(plan_b, bundle_dir, refined)
    check("轮4：仅镜 2 条件重建（prompt 进探针键）", build_calls == [1])
    check("轮4：仅镜 2 重采样", sample_calls == [2])
    check("轮4：cond 文件 4 份（旧代次保留，LRU 兜底）",
          len([f for f in os.listdir(bundle_dir) if "_cond_" in f]) == 4)

    # ── 轮 5：LK_COND_CACHE=0 → 全构建（零失效门，独立束目录）────
    bundle_dir2 = tempfile.mkdtemp(prefix="lk_refine_smoke_off_")
    os.environ["LK_BUNDLE_ROOT"] = bundle_dir2
    try:
        build_calls.clear()
        os.environ["LK_COND_CACHE"] = "0"
        out5 = run(plan_a, bundle_dir2, refined)
        check("轮5：缓存停用时 3 镜全构建", build_calls == [0, 1, 2])
        check("轮5：停用时零 cond 落盘",
              len([f for f in os.listdir(bundle_dir2) if "_cond_" in f]) == 0)
        v5, _a5 = out_parts(out5)
        check("轮5：停用时输出与启用时逐位一致（缓存透明）",
              bool(torch.equal(v1, v5)))
    finally:
        shutil.rmtree(bundle_dir2, ignore_errors=True)
        os.environ["LK_BUNDLE_ROOT"] = bundle_dir
        if _LK_ENV_SAVE.get("LK_COND_CACHE") is None:
            os.environ.pop("LK_COND_CACHE", None)
        else:
            os.environ["LK_COND_CACHE"] = _LK_ENV_SAVE["LK_COND_CACHE"]

    # ── 轮 6：回零再跑 → 全命中收敛（3/4 轮后的稳态）─────────────
    out6 = run(plan_b, bundle_dir, refined)
    check("轮6：全命中（构建+采样双零）", build_calls == [] and sample_calls == [])
    v6, _a6 = out_parts(out6)
    check("轮6：输出与轮 4 逐位一致", bool(torch.equal(v6, out_parts(out4)[0])))

    # ── 轮 7：pi_flow 档（内接网格，model=object() 不触模型）──────
    # pi-H3 蒸馏适配器配方：base=4/coarse=2 → piflow_sigmas(4,12) 截尾
    # [0.9, 2/3, 0]。内接块对 pi_flow 免 model_sampling（纯代数），这正是
    # model=object() 冒烟能跑通的原因本身。调度换档 = spec 换键 → 三镜全重采。
    def run_pi_flow(plan, bundle_dir_, refined_):
        p = copy.deepcopy(plan)
        p["bundle_dir"] = bundle_dir_
        p["cache_enabled"] = True
        p["film_key"] = "smoke_refine_piflow"
        build_calls.clear()
        sample_calls.clear()
        sigma_calls.clear()
        out, _fp = run_refine_segments(
            object(), p, refined_, base_steps=4, coarse_steps=2,
            shift_video=12.0, shift_audio=3.0, sampler_name="euler", scheduler="pi_flow",
            seed=4321, seed_policy="fixed", cfg=1.0, release_clip=False,
            free_between_segments=False, audio_policy="keep",
            external_sigmas=None,
        )
        return out

    out7 = run_pi_flow(plan_b, bundle_dir, refined)
    check("轮7：调度换档换键 → 三镜全重采", sample_calls == [1, 2, 3])
    _tail = torch.tensor([0.9, 2.0 / 3.0, 0.0])
    check("轮7：三窗 σ 表 = piflow(4,12) 截尾 [0.9, 2/3, 0]",
          all(s is not None and s.shape == (3,) and bool(torch.allclose(s, _tail, atol=1e-6))
              for s in sigma_calls))
    out7b = run_pi_flow(plan_b, bundle_dir, refined)
    check("轮7b：pi_flow 键稳定（同参二跑全命中零采样）", sample_calls == [])

    print("ALL TESTS PASSED" if ok else "TESTS FAILED")
finally:
    shutil.rmtree(bundle_dir, ignore_errors=True)
for _k, _v in _LK_ENV_SAVE.items():
    if _v is not None:
        os.environ[_k] = _v
sys.exit(0 if ok else 1)
