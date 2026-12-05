"""逐镜解码帧缓存：resume/抽卡轮未变镜跳过视频 VAE 解码（512s 级大头）。

钉死：① 键对各敏感分量（own/prev/next/HxW/head_trim/版本）全部变化即变键；
② save/load 往返逐位一致 + 已存在跳过 + 原子写不留 .tmp；③ 损坏自愈
（删除坏文件→本镜重解码可再写）；④ GC 容量上限 LRU（LK_FRAME_CACHE_GB，默认 32GB）：超限按 mtime
最旧先删；残存 .tmp 必清，绝不动 seg/anchor/us 等其他形状。

协议依据：tools/exp_slice_decode_equiv.py v4/v5（2026-11-27 实机认证）——
独立解码 cat(前镜尾10t, 本镜, 后镜头5t)→流式解码→裁头34帧/尾17帧 ≡ 整片
嵌入 uint8 逐位；首跨度整窗（head_trim 22 帧）与末跨度边缘协议已认证。
"""
import os, sys, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, _REPO)
sys.path.insert(0, COMFY)

import torch
from gh import bundle as bd

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


def fake_frames(n=6, h=8, w=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, h, w, 3), generator=g, dtype=torch.uint8)


# ── ① 键敏感性 ────────────────────────────────────────────────────
base = bd.frame_cache_key("own", "prev", "next", 80, 44, 0)
variants = {
    "own":   bd.frame_cache_key("own2", "prev", "next", 80, 44, 0),
    "prev":  bd.frame_cache_key("own", "prev2", "next", 80, 44, 0),
    "next":  bd.frame_cache_key("own", "prev", "next2", 80, 44, 0),
    "HxW":   bd.frame_cache_key("own", "prev", "next", 96, 44, 0),
    "ht":    bd.frame_cache_key("own", "prev", "next", 80, 44, 22),
}
for name, key in variants.items():
    check(f"键敏感：{name} 变化→变键", key != base)
check("键长度 12（与 segment/us 同口径 key12）", len(base) == 12)
check("边缘语义：无前镜(prev='')与有前镜不同键",
      bd.frame_cache_key("own", "", "next", 80, 44, 0) != base)

# ── ② 往返 / 跳过 / 原子性 ────────────────────────────────────────
with tempfile.TemporaryDirectory() as d:
    os.environ["LK_BUNDLE_ROOT"] = d
    frames = fake_frames()
    check("首次写入成功", bd.save_frame_cache(d, 9, base, frames))
    got = bd.load_frame_cache(d, 9, base)
    check("读回逐位一致", got is not None and bool(torch.equal(got, frames)))
    del got  # Windows：safetensors mmap 生命周期与张量绑定，必须先释放才能覆写文件
    import gc
    gc.collect()
    check("同键再写跳过（False）", bd.save_frame_cache(d, 9, base, frames) is False)
    check("无 .tmp 残留", not [f for f in os.listdir(d) if f.endswith(".tmp")])
    check("缺文件读 None", bd.load_frame_cache(d, 10, base) is None)

    # ── ③ 损坏自愈 ────────────────────────────────────────────────
    path = bd.frame_cache_path(d, 9, base)
    with open(path, "wb") as f:
        f.write(b"garbage-not-safetensors")
    check("损坏文件读 None（自愈）", bd.load_frame_cache(d, 9, base) is None)
    check("坏文件已删除", not os.path.isfile(path))
    check("删除后可重新写入", bd.save_frame_cache(d, 9, base, frames))
    check("重写后读回一致", bool(torch.equal(bd.load_frame_cache(d, 9, base), frames)))

    # ── ④ GC 容量上限 LRU（2026-12-04 深审改版，独立临时目录）────────
    # 造场景：4 枚 frames（mtime 手工钉出明确新旧序）；残存 frames .tmp；
    # 以及 second/first/us/anchor 各一枚（绝不能动）。
    with tempfile.TemporaryDirectory() as g:
        os.environ["LK_BUNDLE_ROOT"] = g
        k2 = bd.frame_cache_key("k2", "", "", 80, 44, 0)
        k3 = bd.frame_cache_key("k3", "", "", 80, 44, 0)
        k4 = bd.frame_cache_key("k4", "", "", 80, 44, 0)
        bd.save_frame_cache(g, 0, base, frames)   # newest
        bd.save_frame_cache(g, 1, k2, frames)
        bd.save_frame_cache(g, 2, k3, frames)     # oldest
        bd.save_frame_cache(g, 3, k4, frames)
        _now = 1700000000
        for order, key, off in ((0, base, 400), (1, k2, 300), (2, k3, 100), (3, k4, 200)):
            os.utime(bd.frame_cache_path(g, order, key), (_now + off, _now + off))
        open(os.path.join(g, "seg003_frames_deadbeef0000.safetensors.tmp"), "wb").close()
        for name in ("seg002_x_first.safetensors", "seg002_x_second.safetensors",
                     "seg003_anchor_film.safetensors", "seg004_us_abc.safetensors"):
            open(os.path.join(g, name), "wb").close()
        open(os.path.join(g, "weird_frames_file.bin"), "wb").close()  # 非缓存命名
        _size = os.path.getsize(bd.frame_cache_path(g, 0, base))

        # 预算解析：默认 32GB / 显式值 / 非法回落 / 0=不设上限
        _env = os.environ.get("LK_FRAME_CACHE_GB")
        try:
            os.environ.pop("LK_FRAME_CACHE_GB", None)
            check("预算：默认 32GB", bd.frame_cache_budget_bytes() == 32 * 10 ** 9)
            os.environ["LK_FRAME_CACHE_GB"] = "7"
            check("预算：显式 7GB", bd.frame_cache_budget_bytes() == 7 * 10 ** 9)
            os.environ["LK_FRAME_CACHE_GB"] = "abc"
            check("预算：非法回落 32GB", bd.frame_cache_budget_bytes() == 32 * 10 ** 9)
            os.environ["LK_FRAME_CACHE_GB"] = "0"
            check("预算：0=不设上限", bd.frame_cache_budget_bytes() == 0)
        finally:
            if _env is None:
                os.environ.pop("LK_FRAME_CACHE_GB", None)
            else:
                os.environ["LK_FRAME_CACHE_GB"] = _env

        # 上限 0（显式传参）→ 只清 .tmp，frames 全留
        removed = bd.gc_frame_cache(g, max_bytes=0)
        check(f"上限 0：只清 .tmp（实删 {removed}）", removed == 1)
        check("上限 0：4 枚 frames 全在",
              all(os.path.isfile(bd.frame_cache_path(g, o, k))
                  for o, k in ((0, base), (1, k2), (2, k3), (3, k4))))

        # 上限 = 总量-最小单文件 → 只删最旧一枚（k3, mtime 最早）
        removed = bd.gc_frame_cache(g, max_bytes=4 * _size - 1)
        check(f"超限：只删最旧一枚（实删 {removed}）", removed == 1)
        check("最旧（k3）已删", not os.path.isfile(bd.frame_cache_path(g, 2, k3)))
        check("较新三枚仍在",
              all(os.path.isfile(bd.frame_cache_path(g, o, k))
                  for o, k in ((0, base), (1, k2), (3, k4))))

        # 上限 1 字节 → 逐枚清光（按 mtime 旧→新：先 k4 后 k2 后 base）
        removed = bd.gc_frame_cache(g, max_bytes=1)
        check(f"贴地上限清光 frames（实删 {removed}）", removed == 3)
        # 非缓存命名与 .tmp 清理照旧工作
        open(os.path.join(g, "seg005_frames_aabbcc.safetensors.tmp"), "wb").close()
        removed = bd.gc_frame_cache(g, max_bytes=1)
        check("非缓存命名永不动（second/first/us/anchor/weird 全在）",
              removed == 1 and os.path.isfile(os.path.join(g, "seg003_anchor_film.safetensors"))
              and os.path.isfile(os.path.join(g, "seg004_us_abc.safetensors"))
              and os.path.isfile(os.path.join(g, "weird_frames_file.bin")))
        check("残存 frames .tmp 已清",
              not os.path.isfile(os.path.join(g, "seg005_frames_aabbcc.safetensors.tmp")))

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
