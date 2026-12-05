"""条件化落盘缓存原语：抽卡/改调度轮跳过 TE/VAE 条件构建（2026-12-04）。

钉死：① strip/reinject 对称——落盘前剥净 VAE 对象引用（bundle 顶层 +
每个 keyframe dict），读回后从 plan 回注同一对象，张量逐位一致；payload
严格张量+原始类型（weights_only=True 读回成功即证明无任意对象逃逸）；
② save/load 往返 + 已存在跳过 + 原子写不留 .tmp + 缺文件 None；③ 损坏/
版本翻牌自愈（删除坏文件→本镜重建可再写）；④ GC 双命名族隔离：
_cond_ 只归 gc_cond_cache 管（LK_COND_CACHE_GB，默认 8GB），frames/
first/second/anchor/us 一律不碰，反向亦然。

存储格式= torch.save（payload 嵌套 dict+张量，safetensors 平面格式装不下）。
"""
import os, sys, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, _REPO)
sys.path.insert(0, COMFY)

import torch
from gh import bundle as bd
from gh import long_video as lv

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


def fake_bundle(seed=1):
    """仿真精修预构建 bundle：positive（cond+pooled+keyframes+refs）、
    av_latent 模板（samples 已 pop）、mux_audio、元数据、VAE 对象引用。"""
    g = torch.Generator().manual_seed(seed)
    vae = object()          # 任意对象 = 剥除目标
    kf_vae = object()
    return {
        "positive": [[
            torch.randn(4, 16, generator=g),
            {
                "pooled_output": torch.randn(8, generator=g),
                "minimax_frame_count": 121,
                "minimax_keyframes": [
                    {"resolved_frame_index": 0,
                     "latent": torch.randn(1, 4, 8, 8, generator=g),
                     "source_image": torch.rand(1, 3, 64, 64, generator=g),
                     "video_vae": kf_vae},
                ],
                "minimax_refs": [
                    {"kind": "ref_image", "latent": torch.randn(1, 16, 8, 8, generator=g),
                     "latent_h": 8, "latent_w": 8, "latent_t": 1,
                     "audio_latent": None, "ref_audio_t": 0},
                ],
            },
        ]],
        "av_latent": {"gh_h3_audio_mode": "reference_only", "video_values": 16},
        "mux_audio": torch.randn(1, 2400, generator=g),
        "conditioned_prompt": "a cat <Picture 1>",
        "media_map_json": "{}",
        "report": "segment=1\ntask=ref2va",
        "video_vae": vae, "audio_vae": vae,
        "width": 704, "height": 1216, "length": 121,
        "duration_seconds": 5.0, "resolved_mode": "all_reference",
        "is_original_audio": False, "segment_index": 1, "prompt": "a cat",
    }


base = "0123456789ab"

# ── ① strip / reinject 对称 ──────────────────────────────────────
bundle = fake_bundle()
stripped = lv._cond_cache_strip(bundle)
check("strip：顶层 video_vae 已剥", "video_vae" not in stripped)
check("strip：顶层 audio_vae 已剥", "audio_vae" not in stripped)
check("strip：keyframe 的 video_vae 已剥",
      all("video_vae" not in kf for kf in stripped["positive"][0][1]["minimax_keyframes"]))
check("strip：原 bundle 未被改动",
      bundle.get("video_vae") is not None and "video_vae" in bundle["positive"][0][1]["minimax_keyframes"][0])
check("strip：返回副本（非原对象）", stripped is not bundle)

with tempfile.TemporaryDirectory() as d:
    os.environ["LK_BUNDLE_ROOT"] = d
    check("首次写入成功", bd.save_cond_cache(d, 3, base, stripped))
    got = bd.load_cond_cache(d, 3, base)
    check("读回非空", got is not None)
    check("读回张量逐位一致：cond", bool(torch.equal(got["positive"][0][0], bundle["positive"][0][0])))
    check("读回张量逐位一致：pooled",
          bool(torch.equal(got["positive"][0][1]["pooled_output"], bundle["positive"][0][1]["pooled_output"])))
    check("读回张量逐位一致：keyframe latent",
          bool(torch.equal(got["positive"][0][1]["minimax_keyframes"][0]["latent"],
                           bundle["positive"][0][1]["minimax_keyframes"][0]["latent"])))
    check("读回张量逐位一致：mux_audio", bool(torch.equal(got["mux_audio"], bundle["mux_audio"])))
    check("读回标量一致", got["length"] == 121 and got["prompt"] == "a cat"
          and got["positive"][0][1]["minimax_frame_count"] == 121
          and got["av_latent"]["gh_h3_audio_mode"] == "reference_only")
    # 回注：从 plan 恢复同一对象引用
    vae2, kf_vae2 = object(), object()
    plan = {"video_vae": vae2, "audio_vae": vae2}
    lv._cond_cache_reinject(got, plan)
    check("回注：顶层 video_vae=plan 同一对象", got["video_vae"] is vae2)
    check("回注：顶层 audio_vae=plan 同一对象", got["audio_vae"] is vae2)
    check("回注：keyframe 的 video_vae=plan 同一对象",
          got["positive"][0][1]["minimax_keyframes"][0]["video_vae"] is vae2)
    check("同键再写跳过（False）", bd.save_cond_cache(d, 3, base, stripped) is False)
    check("无 .tmp 残留", not [f for f in os.listdir(d) if f.endswith(".tmp")])
    check("缺文件读 None", bd.load_cond_cache(d, 4, base) is None)

    # ── ② 损坏 / 版本翻牌自愈 ────────────────────────────────────
    path = bd.cond_cache_path(d, 3, base)
    with open(path, "wb") as f:
        f.write(b"garbage-not-torch-save")
    check("损坏文件读 None（自愈）", bd.load_cond_cache(d, 3, base) is None)
    check("坏文件已删除", not os.path.isfile(path))
    check("删除后可重新写入", bd.save_cond_cache(d, 3, base, stripped))
    # 版本翻牌：旧版本 payload 一律视作损坏（DV 翻牌语义）
    import gh.bundle as _b
    _t = torch.save({"v": "cnd0-legacy", "bundle": stripped}, path)
    check("旧版本 payload 读 None（翻牌失效）", bd.load_cond_cache(d, 3, base) is None)
    check("旧版本文件已删除", not os.path.isfile(path))
    check("翻牌后可重写新版本", bd.save_cond_cache(d, 3, base, stripped))

    # ── ③ GC 双命名族隔离（独立临时目录）────────────────────────
    with tempfile.TemporaryDirectory() as g:
        os.environ["LK_BUNDLE_ROOT"] = g
        c2 = "aaaaaaaaaaaa"
        c3 = "bbbbbbbbbbbb"
        bd.save_cond_cache(g, 0, base, stripped)   # newest
        bd.save_cond_cache(g, 1, c2, stripped)
        bd.save_cond_cache(g, 2, c3, stripped)     # oldest
        frames = torch.randint(0, 256, (4, 8, 8, 3), dtype=torch.uint8)
        bd.save_frame_cache(g, 0, "f0f0f0f0f0f0", frames)
        bd.save_frame_cache(g, 1, "f1f1f1f1f1f1", frames)
        for name in ("seg002_x_first.safetensors", "seg002_x_second.safetensors",
                     "seg003_anchor_film.safetensors", "seg004_us_abc.safetensors"):
            open(os.path.join(g, name), "wb").close()
        open(os.path.join(g, "seg003_cond_deadbeef0000.pt.tmp"), "wb").close()
        open(os.path.join(g, "seg001_frames_000000000000.safetensors.tmp"), "wb").close()
        _now = 1700000000
        for order, key, off in ((0, base, 300), (1, c2, 200), (2, c3, 100)):
            os.utime(bd.cond_cache_path(g, order, key), (_now + off, _now + off))

        # 预算解析：默认 8GB / 显式值 / 非法回落 / 0=不设上限
        _env = os.environ.get("LK_COND_CACHE_GB")
        try:
            os.environ.pop("LK_COND_CACHE_GB", None)
            check("预算：默认 8GB", bd.cond_cache_budget_bytes() == 8 * 10 ** 9)
            os.environ["LK_COND_CACHE_GB"] = "3"
            check("预算：显式 3GB", bd.cond_cache_budget_bytes() == 3 * 10 ** 9)
            os.environ["LK_COND_CACHE_GB"] = "abc"
            check("预算：非法回落 8GB", bd.cond_cache_budget_bytes() == 8 * 10 ** 9)
            os.environ["LK_COND_CACHE_GB"] = "0"
            check("预算：0=不设上限", bd.cond_cache_budget_bytes() == 0)
        finally:
            if _env is None:
                os.environ.pop("LK_COND_CACHE_GB", None)
            else:
                os.environ["LK_COND_CACHE_GB"] = _env

        # 上限 0（显式传参）→ 只清 cond .tmp，cond 全留；frames .tmp 不归它管
        removed = bd.gc_cond_cache(g, max_bytes=0)
        check(f"cond GC 上限 0：只清 cond .tmp（实删 {removed}）", removed == 1)
        check("cond GC 上限 0：3 枚 cond 全在",
              all(os.path.isfile(bd.cond_cache_path(g, o, k)) for o, k in ((0, base), (1, c2), (2, c3))))
        check("frames .tmp 不归 cond GC 管",
              os.path.isfile(os.path.join(g, "seg001_frames_000000000000.safetensors.tmp")))

        # 上限 = 总量-最小单文件 → 只删最旧一枚（c3）
        _size = os.path.getsize(bd.cond_cache_path(g, 0, base))
        removed = bd.gc_cond_cache(g, max_bytes=3 * _size - 1)
        check(f"cond GC 超限：只删最旧一枚（实删 {removed}）", removed == 1)
        check("最旧（c3）已删", not os.path.isfile(bd.cond_cache_path(g, 2, c3)))
        check("较新两枚 cond 仍在",
              all(os.path.isfile(bd.cond_cache_path(g, o, k)) for o, k in ((0, base), (1, c2))))

        # 反向隔离：frames GC 只动 frames（含其自身 .tmp），cond 与其他命名族绝不动
        removed = bd.gc_frame_cache(g, max_bytes=1)
        check(f"frames GC 清光 frames+其 .tmp 但不碰 cond（实删 {removed}=2帧+1tmp）",
              removed == 3 and os.path.isfile(bd.cond_cache_path(g, 0, base))
              and os.path.isfile(bd.cond_cache_path(g, 1, c2)))
        # 贴地上限清光 cond（mtime 旧→新：先 c2 后 base）
        removed = bd.gc_cond_cache(g, max_bytes=1)
        check(f"cond GC 贴地上限清光（实删 {removed}）", removed == 2)
        check("first/second/anchor/us 永不动",
              os.path.isfile(os.path.join(g, "seg002_x_first.safetensors"))
              and os.path.isfile(os.path.join(g, "seg002_x_second.safetensors"))
              and os.path.isfile(os.path.join(g, "seg003_anchor_film.safetensors"))
              and os.path.isfile(os.path.join(g, "seg004_us_abc.safetensors")))
        check("cond .tmp 已清且不再回归",
              not os.path.isfile(os.path.join(g, "seg003_cond_deadbeef0000.pt.tmp")))

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
