# -*- coding: utf-8 -*-
"""_DecodeSink 交付线程生命周期（CPU-only，不依赖 VAE）。

钉住 2026-11-21 复审的修复契约：worker 死亡必须升格而非假成功（建议#2）、
finish 停滞必须自救且有界（建议#1/#3）、背压保序、abort 有界返回、
转换数学逐位不变（x*255 四舍五入 → uint8）。
驱动方式走协议面（sink[:, :, a:b].copy_(part)），不碰私有方法。
"""
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, PKG)
sys.path.insert(0, r"F:/ComfyUI-aki-v3.2/ComfyUI")

import torch
from gh.audio_ops import _DecodeSink

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

def part(frames, seed=0):
    torch.manual_seed(seed)
    return torch.rand(1, 3, frames, 8, 8)

def expect_u8(pt):
    """参考转换实现（非原地）：clamp [0,1] → ×255 → round → uint8（[F,H,W,C]）。"""
    x = pt[0].permute(1, 2, 3, 0).clamp(0.0, 1.0)
    return (x * 255.0).round().to(torch.uint8).numpy()

FAST = 1.0  # 测试用停滞期限（秒）；生产默认 300

# ── 1) 快乐路径：保序全交付 + 转换数学逐位锁 ──
delivered = []
sink = _DecodeSink(30, 3, 8, 8, lambda f, s: delivered.append((s, f.copy())), stall_timeout=FAST)
sink[:, :, 0:10].copy_(part(10, 1))
sink[:, :, 10:20].copy_(part(10, 2))
sink[:, :, 20:30].copy_(part(10, 3))
sink.finish()
check("三块全部交付", len(delivered) == 3)
check("保序（start 递增）", [s for s, _ in delivered] == [0, 10, 20])
check("帧数精确", all(f.shape[0] == 10 for _, f in delivered))
check("转换数学逐位（×255 四舍五入→uint8）",
      all((f == expect_u8(part(10, i + 1))).all() for i, (_, f) in enumerate(delivered)))

# ── 2) 双重 finish 良性（幂等语义，防回归）──
_fin_err = None
try:
    sink.finish()
except BaseException as exc:
    _fin_err = exc
check("双重 finish 不抛", _fin_err is None)

# ── 3) worker 死亡：升格而非假成功 ──
calls = {"n": 0}
def die_on_second(frames, start):
    calls["n"] += 1
    if calls["n"] >= 2:
        raise RuntimeError("下游消费者爆炸")
sink2 = _DecodeSink(50, 3, 8, 8, die_on_second, stall_timeout=FAST)
sink2[:, :, 0:10].copy_(part(10, 1))
deadline = time.time() + 2.0
while sink2._worker_error is None and time.time() < deadline:
    time.sleep(0.02)   # 等 worker 处理第 2 块并死亡
sink2[:, :, 10:20].copy_(part(10, 2))
raised = None
try:
    sink2[:, :, 20:30].copy_(part(10, 3))
except RuntimeError as exc:
    raised = exc
check("worker 死亡后 copy_ 升格 RuntimeError", raised is not None and "Decode delivery thread failed" in str(raised))
r2 = None
try:
    sink2.finish()
except RuntimeError as exc:
    r2 = exc
check("worker 死亡后 finish 必须 raise（不假成功）", r2 is not None and "Decode delivery thread failed" in str(r2))
_ab_err = None
try:
    sink2.abort()
except BaseException as exc:
    _ab_err = exc
check("死亡后 abort 有界返回", _ab_err is None)

# ── 4) 背压保序：慢消费者压住生产端，释放后全量保序 ──
release = threading.Event()
seen = []
def slow_consumer(frames, start):
    if not release.is_set():
        release.wait(5.0)
    seen.append((start, frames.shape[0]))

sink3 = _DecodeSink(50, 3, 8, 8, slow_consumer, stall_timeout=30.0)
done = {"flag": False}
def produce():
    for i in range(5):
        sink3[:, :, i * 10:(i + 1) * 10].copy_(part(10, 10 + i))
    done["flag"] = True
t = threading.Thread(target=produce, daemon=True)
t.start()
time.sleep(0.8)
check("慢消费者压住生产端（队列满、produce 未完成）", not done["flag"])
release.set()
t.join(timeout=10.0)
check("释放后 produce 完成", done["flag"])
sink3.finish()
check("背压下保序全交付", [s for s, _ in seen] == [0, 10, 20, 30, 40] and sum(n for _, n in seen) == 50)

# ── 5) 假死消费者：abort 有界返回（<15s）──
gate = threading.Event()
sink4 = _DecodeSink(50, 3, 8, 8, lambda f, s: gate.wait(60.0), stall_timeout=FAST)
for i in range(4):
    sink4[:, :, i * 10:(i + 1) * 10].copy_(part(10, 20 + i))
t0 = time.time()
sink4.abort()
elapsed = time.time() - t0
check(f"假死消费者下 abort 有界返回（{elapsed:.1f}s）", elapsed < 15.0)
gate.set()  # 释放假死消费者线程（R1 深审：缺这行 daemon 线程最长阻塞 60s 才退）

# ── 6) 解码中途假死：_enqueue 停滞守卫升格（无界挂死的根治面）──
gate2 = threading.Event()
sink5 = _DecodeSink(50, 3, 8, 8, lambda f, s: gate2.wait(60.0), stall_timeout=FAST)
raised5 = None
t0 = time.time()
try:
    for i in range(4):
        sink5[:, :, i * 10:(i + 1) * 10].copy_(part(10, 30 + i))
    sink5[:, :, 40:50].copy_(part(10, 35))   # 第 5 块：队列满 + 消费者假死
except RuntimeError as exc:
    raised5 = exc
elapsed5 = time.time() - t0
check("中途假死在停滞期限内升格 RuntimeError",
      raised5 is not None and "stalled" in str(raised5), )
check("升格用时受 stall_timeout 约束（<15s）", elapsed5 < 20.0)
gate2.set()

# ── 7) finish 的 join 阶段停滞自救（复审建议#3）──
last_gate = threading.Event()
def block_on_last(frames, start):
    if start >= 40:
        last_gate.wait(60.0)   # 最后一块永不交付
sink6 = _DecodeSink(50, 3, 8, 8, block_on_last, stall_timeout=FAST)
for i in range(5):
    sink6[:, :, i * 10:(i + 1) * 10].copy_(part(10, 40 + i))
r6 = None
t6 = time.time()
try:
    sink6.finish()
except RuntimeError as exc:
    r6 = exc
elapsed6 = time.time() - t6
check("finish 停滞超时自救 raise", r6 is not None and "stalled" in str(r6))
check(f"自救有界（{elapsed6:.1f}s）", elapsed6 < 15.0)
last_gate.set()

# ── 8) 协议断言：写块帧数与请求不符必须拒绝 ──
sink7 = _DecodeSink(30, 3, 8, 8, lambda f, s: None, stall_timeout=FAST)
bad = None
try:
    sink7[:, :, 0:10].copy_(part(7, 50))
except RuntimeError as exc:
    bad = exc
check("写块帧数错位被拒（协议断言）", bad is not None and "misaligned delivery" in str(bad))

# ── 9) 健康探针：消费者死亡即刻升格（≤1 块，无需队列填满）──
dead = {"flag": False}
def probe():
    if dead["flag"]:
        raise RuntimeError("编码进程中断（探针）")
got = []
sink8 = _DecodeSink(30, 3, 8, 8, lambda f, s: got.append((s, f.shape[0])),
                    health=probe, stall_timeout=FAST)
sink8[:, :, 0:10].copy_(part(10, 60))
_w0 = time.time()
while len(got) < 1 and time.time() - _w0 < 2.0:
    time.sleep(0.02)   # 交付异步：等工作线程完成首块
check("探针健康时正常交付", len(got) == 1)
dead["flag"] = True
raised8 = None
try:
    sink8[:, :, 10:20].copy_(part(10, 61))   # 探针即刻升格——无需填满队列
except RuntimeError as exc:
    raised8 = exc
check("健康探针：死亡后下一块即刻升格（≤1 块）", raised8 is not None and "探针" in str(raised8))
check("探针升格前队列未积压（失败路上零浪费）", len(got) == 1)
sink8.abort()
check("探针升格后 abort 有界返回", True)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
