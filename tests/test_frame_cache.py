"""逐镜解码帧缓存：resume/抽卡轮未变镜跳过视频 VAE 解码（512s 级大头）。

钉死：① 键对各敏感分量（own/prev/next/HxW/head_trim/版本）全部变化即变键；
② save/load 往返逐位一致 + 已存在跳过 + 原子写不留 .tmp；③ 损坏自愈
（删除坏文件→本镜重解码可再写）；④ GC 只删当前链不引用的 frames 文件与
残存 .tmp，绝不动 seg/anchor/us 等其他形状。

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

    # ── ④ GC 保守性（独立临时目录，避免前面段落残留文件/句柄串扰）──────
    # 造场景：order0 保留 base；order1 只有旧键 stale；残存 frames .tmp；
    # 以及 second/first/us/anchor 各一枚（绝不能动）
    with tempfile.TemporaryDirectory() as g:
        bd.save_frame_cache(g, 0, base, frames)                      # order0 保留
        stale = bd.frame_cache_key("old", "", "", 80, 44, 0)
        bd.save_frame_cache(g, 0, stale, frames)                     # order0 旧键
        bd.save_frame_cache(g, 1, stale, frames)                     # order1 只有旧键
        open(os.path.join(g, "seg003_frames_deadbeef0000.safetensors.tmp"), "wb").close()
        for name in ("seg002_x_first.safetensors", "seg002_x_second.safetensors",
                     "seg003_anchor_film.safetensors", "seg004_us_abc.safetensors"):
            open(os.path.join(g, name), "wb").close()
        open(os.path.join(g, "weird_frames_file.bin"), "wb").close()  # 非缓存命名

        keep = {0: {base}}
        removed = bd.gc_frame_cache(g, keep)
        check(f"GC 删 3 个（旧键×2 + tmp，实删 {removed}）", removed == 3)
        check("保留键文件仍在", os.path.isfile(bd.frame_cache_path(g, 0, base)))
        check("旧键 order0 已删", not os.path.isfile(bd.frame_cache_path(g, 0, stale)))
        check("旧键 order1 已删（键同序不同也删）", not os.path.isfile(bd.frame_cache_path(g, 1, stale)))
        check("残存 frames .tmp 已清", not os.path.isfile(os.path.join(g, "seg003_frames_deadbeef0000.safetensors.tmp")))
        survivors = [f for f in os.listdir(g) if not f.endswith(".tmp")]
        check(f"second/first/us/anchor 全保留（{survivors}）",
              all(n in survivors for n in ("seg002_x_first.safetensors",
                                           "seg002_x_second.safetensors",
                                           "seg003_anchor_film.safetensors",
                                           "seg004_us_abc.safetensors",
                                           "weird_frames_file.bin")))

        # 空 keep（整链失效）→ frames 全清、其他形状不动
        removed2 = bd.gc_frame_cache(g, {})
        check(f"空 keep 清光 frames（{removed2}）", removed2 == 1 and not os.path.isfile(bd.frame_cache_path(g, 0, base)))
        check("其他形状仍不动", os.path.isfile(os.path.join(g, "seg003_anchor_film.safetensors")))

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
