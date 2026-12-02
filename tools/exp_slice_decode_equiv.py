# -*- coding: utf-8 -*-
"""基石实验 v5：边缘跨度协议——首跨度（无前镜）与末跨度（无后镜）。

v4 已认证中段跨度协议：cat(前镜尾10t, 本镜跨度, 后镜头5t) → 流式解码 →
裁头34帧/尾17帧 ≡ 整片嵌入（uint8 逐位）。

边缘机制推论：整片的首块本来就没有 incoming blend 伙伴、末块本来就被
tail pad 截断——所以边缘跨度「缺哪侧上下文就省哪侧」应逐位成立：
  P-first：cat(本镜跨度, 后镜头5t) → 取帧 [0 : frames(v0)]
  P-last ：cat(前镜尾10t, 本镜跨度) → 取帧 [34 : 34+frames(vN)]
基准 = 三跨度迷你整片（真实相邻跨度连拼，同真实位置几何）。

运行：f:/comfyui-aki-v3.2/python/python.exe -I tools/exp_slice_decode_equiv.py
退出码 0=全等（边缘协议成立），1=有差异。
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from safetensors.torch import load_file  # noqa: E402 — 无 comfy 依赖，顶层安全

ROOT = r"F:/ComfyUI-aki-v3.2/ComfyUI"
PKG = os.path.join(ROOT, "custom_nodes", "comfyui-minmaxh3-lk")
BUNDLE = os.path.join(ROOT, "output", "LK_H3_projects", "6e4fbdf9")
VAE_PATH = os.path.join(ROOT, "models", "vae", "minimax_h3_video_vae_fp16.safetensors")
HEAD_CTX, TAIL_CTX = 10, 5
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
N_SHOTS = 22


def frames_of(t: int) -> int:
    return sum(FRAME_PER_TOKEN[i % 5] for i in range(t))


def load_span(idx):
    manifest = json.load(open(os.path.join(BUNDLE, "manifest.json"), encoding="utf-8"))
    e = manifest["second"][str(idx)]
    path = os.path.join(BUNDLE, f"seg{idx + 1:03d}_{e['key'][:12]}_second.safetensors")
    return load_file(path, device="cpu")["video"]


def main():
    sys.path.insert(0, ROOT)
    sys.path.insert(0, PKG)
    import numpy as np
    import torch
    import comfy.utils
    import comfy.sd
    from gh.audio_ops import _decode_streaming

    assert frames_of(HEAD_CTX) == 34 and frames_of(TAIL_CTX) == 17

    # 全 22 跨度 token 数与相位盘点（断言多镜片全为裁剪跨度 ≡0）
    toks = []
    for idx in range(N_SHOTS):
        v = load_span(idx)
        toks.append(int(v.shape[2]))
    print(f"[data] 22 跨度 tokens={toks}")
    bad = [(i, t) for i, t in enumerate(toks) if t % 5 != 0]
    print(f"[data] 全部 ≡0 mod 5 ✓ 总 token={sum(toks)} → 整片 {frames_of(sum(toks))} 帧"
        if not bad else
        f"[data] 非零相位跨度：{bad}（≡2=带 carry 头整窗，head_trim 解码后裁 22 帧）"
        f"；总 token={sum(toks)}")
    # 本片几何：仅 idx0 允许 ≡2（首跨度整窗+head_trim），其余必须 ≡0
    for i, t in enumerate(toks):
        assert t % 5 == 0 or i == 0, f"镜{i+1} vt={t} 非法相位（既非 ≡0 也非首跨度整窗）"

    sd = comfy.utils.load_torch_file(VAE_PATH)
    video_vae = comfy.sd.VAE(sd=sd)

    def decode(name, video):
        parts = []

        def on_frames(frames_u8, start):
            parts.append((int(start), frames_u8))

        t0 = time.perf_counter()
        _total = _decode_streaming(video, video_vae, on_frames)
        dt = time.perf_counter() - t0
        parts.sort(key=lambda p: p[0])
        frames = torch.from_numpy(np.concatenate([p[1] for p in parts], axis=0).copy())
        print(f"[decode] {name}: {frames.shape[0]} 帧 {dt:.1f}s "
              f"({frames.shape[0]/dt:.1f} 帧/s)")
        return frames

    def cmp(name, got, ref_slice):
        a, b = int(ref_slice[0]), int(ref_slice[1])
        ref = base[a:b]
        assert got.shape == ref.shape, f"{name}: {list(got.shape)} vs {list(ref.shape)}"
        eq = bool(torch.equal(got, ref))
        if eq:
            print(f"[cmp] {name}: uint8逐位 EQUAL ({a}:{b})")
            return True
        d = (got.int() - ref.int()).abs()
        prof = d.amax(dim=tuple(range(1, d.ndim)))
        nz = (prof > 0).nonzero()
        print(f"[cmp] {name}: uint8逐位 DIFF max|Δ|={int(prof.max())} "
              f">0帧数={int(nz.numel())}/{prof.numel()} "
              f"最差5帧={[(int(i), int(prof[i])) for i in prof.topk(5).indices.tolist()]}")
        return False

    ok = True
    HEAD_TRIM_FRAMES = 22  # CARRY_FRAMES：首跨度整窗的续接头（head_trim 语义）

    # ── 首跨度侧：迷你整片 = 镜1+镜2+镜3（真实相邻连拼，起点=片头几何）──
    v0, v1, v2 = load_span(0), load_span(1), load_span(2)
    base = decode("基准 镜1-3连拼", torch.cat([v0, v1, v2], dim=2))
    f0 = frames_of(int(v0.shape[2]))
    assert int(base.shape[0]) == f0 + frames_of(int(v1.shape[2])) + frames_of(int(v2.shape[2]))
    proto_first = torch.cat([v0, v1[..., :TAIL_CTX, :, :]], dim=2)
    PF = decode("P-first 镜1(仅后5t)", proto_first)
    if int(v0.shape[2]) % 5 == 2:
        # 整窗跨度：缓存存裁头后的帧（相位 0 与整片同构，跳过 carry 头 22 帧）
        ok &= cmp("P-first 镜1[22:f0] vs 基准", PF[HEAD_TRIM_FRAMES:f0],
                  (HEAD_TRIM_FRAMES, f0))
    else:
        ok &= cmp("P-first 镜1[0:f0] vs 基准", PF[:f0], (0, f0))

    # ── 末跨度侧：迷你整片 = 镜20+镜21+镜22 ──────────────────────────
    v19, v20, v21 = load_span(19), load_span(20), load_span(21)
    base = decode("基准 镜20-22连拼", torch.cat([v19, v20, v21], dim=2))
    off21 = frames_of(int(v19.shape[2])) + frames_of(int(v20.shape[2]))
    f21 = frames_of(int(v21.shape[2]))
    proto_last = torch.cat([v20[..., -HEAD_CTX:, :, :], v21], dim=2)
    PL = decode("P-last 镜22(仅前10t)", proto_last)
    ok &= cmp("P-last 镜22[34:34+f21] vs 基准", PL[34:34 + f21], (off21, off21 + f21))

    print("=" * 60)
    if ok:
        print("判决：边缘协议全等——首末跨度「缺哪侧省哪侧」逐位成立，"
              "22 镜全部可走逐镜缓存协议")
    else:
        print("判决：边缘协议有差异——首末块另有特例机制，边缘镜暂不进缓存"
              "（回退整片解码或只缓存中段）")
    print("=" * 60)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
