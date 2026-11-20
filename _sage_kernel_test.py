"""Sage 内核安全性实测（独立进程版）：每进程测一个内核，互不污染。
用法: python _sage_kernel_test.py <fp8|fp16>
"""
import os, sys
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch

sys.path.insert(0, r"F:/ComfyUI-aki-v3.2/ComfyUI")
import sageattention.core as core

KERNEL = sys.argv[1] if len(sys.argv) > 1 else "fp8"
SEQ = 148000
HEADS, DIM = 8, 64

q = torch.randn(1, HEADS, SEQ, DIM, dtype=torch.float16, device="cuda")
k = torch.randn(1, HEADS, SEQ, DIM, dtype=torch.float16, device="cuda")
v = torch.randn(1, HEADS, SEQ, DIM, dtype=torch.float16, device="cuda")

try:
    if KERNEL == "fp8":
        out = core.sageattn_qk_int8_pv_fp8_cuda(
            q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=DIM ** -0.5)
    else:
        out = core.sageattn_qk_int8_pv_fp16_cuda(
            q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=DIM ** -0.5)
    torch.cuda.synchronize()
    print(f"RESULT {KERNEL}: OK finite={torch.isfinite(out.float()).all().item()}")
except Exception as e:
    torch.cuda.synchronize()
    print(f"RESULT {KERNEL}: CRASH {type(e).__name__}: {str(e)[:150]}")
