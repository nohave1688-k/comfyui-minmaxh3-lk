"""写入替身（_decode_streaming + _DecodeSink）vs 官方 wrapper 整片解码：帧级逐位等价。

用户 A/B 判决（2026-11-18）：整片官方调用不闪、WIP 逐 chunk 流式闪——因此超长
视频的实现必须保持【整片单次 decode_temporal 调用环境】不变。本测试在 GPU fp16
（生产精度）下钉死：替身路径的输出与 wrapper 官方路径逐位一致。

7-token 已知答案门：GPU 独立脚本先验证帧数 = decode_output_shape 公式值，通过
才采信后续数字（lkh3-decode-chunk-protocol 的教训）。
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_COMFY = os.path.abspath(os.path.join(_REPO, "..", ".."))
for path in (_COMFY, _REPO):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch
from safetensors.torch import load_file
import comfy.utils, comfy.sd
from gh import audio_ops

vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(
    os.path.join(_COMFY, "models", "vae", "minimax_h3_video_vae_fp16.safetensors")))
m = vae.first_stage_model
print(f"vae_dtype={vae.vae_dtype} device={vae.device}", flush=True)
if vae.device.type != "cuda" or vae.vae_dtype is not torch.float16:
    print("ABORT: 本测试声称生产精度（GPU fp16）；当前环境不满足，数字无效")
    sys.exit(2)

NTOK = 12  # 81 帧：多 chunk（3 个 join）又不至于太慢
LAT = os.path.abspath(os.path.join(os.path.dirname(_COMFY), "..", "show_01",
                                   "seg002_45f9f350a5df_first.safetensors"))
if os.path.isfile(LAT):
    video = load_file(LAT)["video"][:, :, :NTOK].float()
    print("latent:", tuple(video.shape), "(生产 latent)", flush=True)
else:
    torch.manual_seed(0)
    video = torch.randn(1, 24, NTOK, 46, 26) * 0.3
    print("latent:", tuple(video.shape), "(随机 fallback)", flush=True)

# ---- 7-token 已知答案门 -------------------------------------------------
probe = video[:, :, :7]
expect = int(m.decode_output_shape((1, probe.shape[1], 7, probe.shape[3], probe.shape[4]))[2])
with torch.inference_mode():
    out7 = vae.decode(probe.clone())
n7 = out7.shape[1] if (out7.ndim == 5 and out7.shape[-1] == 3) else out7.shape[2]
print(f"GATE 7-token: got {n7}, expect {expect} -> {'OK' if n7 == expect else 'MISMATCH'}", flush=True)
if n7 != expect:
    print("ABORT: GPU 独立脚本不可信，本测试结果作废")
    sys.exit(2)
del out7

def to_fHWC(x):
    x = x.detach().float().cpu()
    x = x[0] if (x.ndim == 5 and x.shape[-1] == 3) else x[0].permute(1, 2, 3, 0)
    return x.numpy()

# ---- A: wrapper 官方整片解码（用户实测不闪的路径）-----------------------
with torch.inference_mode():
    A = to_fHWC(vae.decode(video.clone()))
print(f"A wrapper: frames={len(A)}", flush=True)

# ---- B: 写入替身路径（整片单次 model.decode + sink）---------------------
parts = []
def consumer(frames_u8, start):
    parts.append((start, frames_u8.copy()))

total = audio_ops._decode_streaming(video, vae, consumer)
B = np.concatenate([p[1] for p in parts], axis=0) if parts else None
starts = [p[0] for p in parts]
print(f"B sink: frames={0 if B is None else len(B)} total_plan={total} blocks={len(parts)}", flush=True)

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

check("帧数 = decode_output_shape 计划值", B is not None and len(B) == total)
check("A 与 B 帧数一致", A.shape[0] == B.shape[0])
n = min(len(A), len(B))
if n:
    # 单位统一（教训④）：A 是 [0,1] 浮点，B 是 uint8 字节——先归一到字节域
    A_bytes = np.clip(A[:n] * 255.0, 0, 255).round()
    d = np.abs(A_bytes - B[:n].astype(np.float32))
    check(f"帧级 |A-B| max == 0（逐位全等，实际 {d.max():.4f}）", d.max() == 0.0)
check("写块起点从 0 开始且有序", starts == sorted(starts) and (not starts or starts[0] == 0))
# 覆盖完整：起点+块长拼出 0..total 无缝
cover = sorted((s, s + p[1].shape[0]) for s, p in zip(starts, parts))
seamless = bool(cover) and cover[0][0] == 0 and \
    all(cover[i][1] == cover[i + 1][0] for i in range(len(cover) - 1)) and cover[-1][1] == total
check("写块无缝覆盖整个时间线", seamless)

# ---- 出帧/落盘策略（纯函数，无解码）--------------------------------------
GiB = 1 << 30
check("auto：小缓冲 → tensor", audio_ops._choose_decode_mode("auto（默认：小片出帧，超长片自动落盘）", 1 * GiB) == "tensor")
check("auto：大缓冲 → file", audio_ops._choose_decode_mode("auto（默认：小片出帧，超长片自动落盘）", 3 * GiB) == "file")
check("强制张量不受缓冲影响", audio_ops._choose_decode_mode("张量（强制出帧）", 99 * GiB) == "tensor")
check("强制落盘不受缓冲影响", audio_ops._choose_decode_mode("落盘（强制 mp4 流式）", 0) == "file")
# 2026-12-04 combo 值英文化：新英文值与旧中文画布值双兼容
check("英文新值 auto：小缓冲 → tensor", audio_ops._choose_decode_mode("Auto (short → frames, long → stream to mp4)", 1 * GiB) == "tensor")
check("英文新值 强制张量", audio_ops._choose_decode_mode("Tensor (force frames)", 99 * GiB) == "tensor")
check("英文新值 强制落盘", audio_ops._choose_decode_mode("Disk (force mp4 streaming)", 0) == "file")
check("旧画布残值（数字串）防御 → auto", audio_ops._choose_decode_mode("0.6", 1 * GiB) == "tensor")
check("十分钟 352x608 缓冲估算 → file（~34.4GiB 超限）",
      audio_ops._choose_decode_mode("auto", 14400 * 608 * 352 * 3 * 4) == "file")
check("默认 2GiB 上限下 ~500 帧短片 → tensor（600 帧同分辨率超限，边界 ~584 帧）",
      audio_ops._choose_decode_mode("auto", 500 * 736 * 416 * 3 * 4) == "tensor")

# env 脏值防御（R1-E 发现3：int('8G') 曾直接炸队列）
import os as _os
for dirty in ("abc", "8G", "", "1e9"):
    _os.environ["LKH3_AV_TENSOR_LIMIT"] = dirty
    check(f"env LKH3_AV_TENSOR_LIMIT={dirty!r} → 回退默认不炸",
          audio_ops._choose_decode_mode("auto", 3 * (1 << 30)) == "file")
_os.environ["LKH3_AV_TENSOR_LIMIT"] = "0"
check("env=0 → 不设上限（恒落盘）", audio_ops._choose_decode_mode("auto", 1) == "file")
_os.environ.pop("LKH3_AV_TENSOR_LIMIT", None)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
