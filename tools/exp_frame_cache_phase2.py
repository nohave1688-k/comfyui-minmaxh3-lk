# -*- coding: utf-8 -*-
"""基石实验 v6：全局相位 2（真实成片形态）的逐镜协议认证。

背景：v4/v5 认证语料的跨度起点全局相位恒 0（迷你连拼片网格从 0 重启）；
真实成片首镜 ≡2（carry 头整窗）→ 全部内点镜 vo%5=2——切片起点落在解码
块网格相位 2 上，协议未经认证（2026-11-28 R1-A P1 止血门由此拒真成片）。

v6 补相协议（内点镜 vo≡p，p∈{0,2}）：prev_t = 10+p 把切片起点拉回全局 ≡0
（块网格与整片同相）；next_t=5 不变；head_cut=frames(prev_t) 自动吸收相位
（p=2 → frames(12)=39=34+5，恰跳过前置上下文帧+前镜尾 5 帧）；
切片长 ≡2 mod 5 → 尾无 pad、末窗恰好整窗。

判决点（基准=真实前缀连拼迷你片，相位与整片严格同构）：
  A1 相位2内点镜（prev=≡2 首跨，next 在）：切片[vo-12 : vo+vt+5] → [39:+F]
  A2 相位2末跨（无 next）：切片[vo-12 : vo+vt] → [39:+F]
  B  相位2内点镜（prev=内点 ≡0 跨）：同 A1 形态
  C  相位0回归（v4 原样）：全 ≡0 迷你片，prev_t=10 → [34:+F]
运行：f:/comfyui-aki-v3.2/python/python.exe -I tools/exp_frame_cache_phase2.py
退出码 0=全等（dv2 协议成立），1=有差异。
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

    assert frames_of(10) == 34 and frames_of(12) == 39 and frames_of(5) == 17

    toks = [int(load_span(i).shape[2]) for i in range(N_SHOTS)]
    print(f"[data] 22 跨度 tokens={toks}")
    assert toks[0] % 5 == 2 and all(t % 5 == 0 for t in toks[1:]), \
        f"片形不符（首跨须 ≡2、其余 ≡0）：phases={[t % 5 for t in toks]}"
    vo = [0]
    for t in toks[:-1]:
        vo.append(vo[-1] + t)
    assert all(v % 5 == 2 for v in vo[1:]), f"内点起点相位非 ≡2：{[v % 5 for v in vo]}"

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
        print(f"[decode] {name}: {int(video.shape[2])}t → {frames.shape[0]} 帧 "
              f"(应 {frames_of(int(video.shape[2]))}) {dt:.1f}s")
        assert frames.shape[0] == frames_of(int(video.shape[2])), \
            f"{name}: 帧数 {frames.shape[0]} ≠ frames_of({int(video.shape[2])})"
        return frames

    def cmp(name, got, base, a, b):
        ref = base[a:b]
        assert got.shape == ref.shape, f"{name}: {list(got.shape)} vs {list(ref.shape)}"
        if bool(torch.equal(got, ref)):
            print(f"[cmp] {name}: uint8逐位 EQUAL（基准[{a}:{b}]）")
            return True
        d = (got.int() - ref.int()).abs()
        prof = d.amax(dim=tuple(range(1, d.ndim)))
        nz = (prof > 0).nonzero()
        print(f"[cmp] {name}: uint8逐位 DIFF max|Δ|={int(prof.max())} "
              f">0帧数={int(nz.numel())}/{prof.numel()} "
              f"最差5帧={[(int(i), int(prof[i])) for i in prof.topk(5).indices.tolist()]}")
        return False

    PREV2 = 12  # 相位 2 的前置上下文（10+2，切片起点拉回全局 ≡0）
    HEAD_CUT2 = frames_of(PREV2)  # 39
    TAIL_CTX = 5
    ok = True

    def proto_slice(spans, i0, prev_t, next_t):
        """spans 连拼后按跨 i0 取 [vo-prev_t : vo+vt+next_t]。"""
        cat = torch.cat(spans, dim=2)
        off = sum(int(s.shape[2]) for s in spans[:i0])
        vt = int(spans[i0].shape[2])
        return cat[..., off - prev_t: off + vt + next_t, :, :]

    # ── A：真实前缀 [镜1,镜2,镜3]（相位 0,2,2——与整片同构）──────────
    s1, s2, s3, s4 = load_span(0), load_span(1), load_span(2), load_span(3)
    baseA = decode("基准A 镜1-3连拼", torch.cat([s1, s2, s3], dim=2))
    vo2 = int(s1.shape[2])            # 47（≡2）
    vo3 = vo2 + int(s2.shape[2])      # 77（≡2）
    f2, f3 = frames_of(int(s2.shape[2])), frames_of(int(s3.shape[2]))

    got = decode("A1 镜2协议切片", proto_slice([s1, s2, s3], 1, PREV2, TAIL_CTX))
    ok &= cmp("A1 相位2内点镜（prev=首跨）镜2", got[HEAD_CUT2:HEAD_CUT2 + f2],
              baseA, frames_of(vo2), frames_of(vo2) + f2)

    got = decode("A2 镜3协议切片(末跨)", proto_slice([s1, s2, s3], 2, PREV2, 0))
    ok &= cmp("A2 相位2末跨 镜3", got[HEAD_CUT2:HEAD_CUT2 + f3],
              baseA, frames_of(vo3), frames_of(vo3) + f3)

    # ── B：真实前缀 [镜1..镜4]——镜3 内点（prev=内点跨, next=镜4）────
    baseB = decode("基准B 镜1-4连拼", torch.cat([s1, s2, s3, s4], dim=2))
    got = decode("B 镜3协议切片", proto_slice([s1, s2, s3, s4], 2, PREV2, TAIL_CTX))
    ok &= cmp("B 相位2内点镜（prev=内点跨）镜3", got[HEAD_CUT2:HEAD_CUT2 + f3],
              baseB, frames_of(vo3), frames_of(vo3) + f3)

    # ── C：相位0回归（全 ≡0 迷你片 [镜2,镜3,镜4]，v4 原样 prev_t=10）──
    baseC = decode("基准C 镜2-4连拼", torch.cat([s2, s3, s4], dim=2))
    got = decode("C 镜3协议切片", proto_slice([s2, s3, s4], 1, 10, TAIL_CTX))
    off3C = frames_of(int(s2.shape[2]))
    ok &= cmp("C 相位0回归 镜3", got[34:34 + f3],
              baseC, off3C, off3C + f3)

    print("=" * 60)
    if ok:
        print("判决：dv2 补相协议全等——相位 2 内点/末跨逐位成立，真实成片"
              "（首跨 ≡2 → 内点 vo≡2）可全量走逐镜帧缓存")
    else:
        print("判决：补相协议有差异——维持 11-28 止血门（整片回退），协议另议")
    print("=" * 60)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
