"""出口锚点库：最新写入获胜（2026-11-22 语义变更，原写一次即不可变）——
每次采样覆写本镜最新尾窗，下游镜 ledger 规则自然失配 → 链式重采承接
新上文（剪辑点自愈）。carry 哈希跨轮稳定仅在「无任何重采」时成立。"""
import os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)
import torch
from gh import bundle as bundle_mod

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

with tempfile.TemporaryDirectory() as d:
    os.environ["LK_BUNDLE_ROOT"] = d
    v1 = torch.randn(1, 24, 7, 46, 26)
    a1 = torch.randn(1, 32, 2, 36)
    v2 = torch.randn(1, 24, 7, 46, 26)
    a2 = torch.randn(1, 32, 2, 36)

    check("首次写入成功", bundle_mod.save_anchor_tail(d, 0, v1, a1) is True)
    tail = bundle_mod.load_anchor_tail(d, 0)
    check("读取返回张量对", tail is not None and tail[0].shape == v1.shape)
    check("内容 = 首采内容（逐位）", bool(torch.equal(tail[0], v1) and torch.equal(tail[1], a1)))

    # 编辑重采：同位置再次写入 = 最新写入获胜（2026-11-22 语义变更）
    check("二次写入成功（最新写入获胜）", bundle_mod.save_anchor_tail(d, 0, v2, a2) is True)
    t1b = bundle_mod.load_anchor_tail(d, 0)
    check("二次写入后内容=新尾窗", bool(torch.equal(t1b[0], v2) and torch.equal(t1b[1], a2)))
    tail = bundle_mod.load_anchor_tail(d, 0)
    check("内容 = 最新写入内容（逐位）", bool(torch.equal(tail[0], v2)))

    # carry 哈希跨「无重采的轮次」稳定：锚点内容不变 → 下一镜缓存键的 carry
    # 分量不变（最新写入获胜下，只有本镜重采才会推进锚点世代）
    h1 = bundle_mod.pair_hash(tail[0], tail[1])
    tail = bundle_mod.load_anchor_tail(d, 0)
    h2 = bundle_mod.pair_hash(tail[0], tail[1])
    check("carry 哈希跨重跑稳定", h1 == h2)

    # 各位置独立：写位置 1 不影响位置 0
    bundle_mod.save_anchor_tail(d, 1, v2, a2)
    tail0 = bundle_mod.load_anchor_tail(d, 0)
    check("位置独立（写镜 N 不改写锚点 N-1 的世代）", bool(torch.equal(tail0[0], v2)))

    # 缺失位置返回 None（首采前的合法状态 → 退回 chained 同一内容）
    check("缺失位置返回 None", bundle_mod.load_anchor_tail(d, 5) is None)

    # 清理语义：删除锚点文件后可重写（重建锚点的用户路径）
    os.remove(bundle_mod.anchor_path(d, 0))
    check("删除后可重建", bundle_mod.save_anchor_tail(d, 0, v2, a2) is True)

    # 损坏自愈（R1-B 发现1）：截断模拟写盘中断 → 载入 None 且坏文件被删 →
    # 再次保存成功（旧实现会被 isfile 幂等门永久锁死）
    good = bundle_mod.load_anchor_tail(d, 0)
    path = bundle_mod.anchor_path(d, 0)
    # 模拟写盘中断的损坏：以垃圾字节覆盖（Windows 对刚 replace 的文件 r+b
    # 截断偶发锁拒绝，garbage-write 语义等价——load_file 必抛）
    os.remove(path)
    with open(path, "wb") as fh:
        fh.write(b"corrupted-not-a-safetensors-file" * 4)
    check("损坏后载入返回 None", bundle_mod.load_anchor_tail(d, 0) is None)
    check("坏文件已自愈删除", not os.path.exists(path))
    check("自愈后可重建", bundle_mod.save_anchor_tail(d, 0, v1, a1) is True)

    # 覆写幂等（最新写入获胜；force 死参数已随语义变更删除——R1 深审）
    v6 = torch.randn(1, 24, 7, 46, 26)
    a6 = torch.randn(1, 32, 2, 36)
    check("位置 6 初版落盘", bundle_mod.save_anchor_tail(d, 6, v6, a6) is True)
    lv2 = torch.randn(1, 24, 7, 46, 26)
    la2 = torch.randn(1, 32, 2, 36)
    check("不带 force 的覆写成功（最新写入获胜）", bundle_mod.save_anchor_tail(d, 6, lv2, la2) is True)
    check("再次覆写成功（幂等）", bundle_mod.save_anchor_tail(d, 6, lv2, la2) is True)
    t6 = bundle_mod.load_anchor_tail(d, 6)
    check("覆写后内容=最新尾窗", bool(torch.equal(t6[0], lv2) and torch.equal(t6[1], la2)))

    # film_key 身份隔离（R1-B 发现2）：同目录两部片的锚点互不可见
    check("带 film_key 写入", bundle_mod.save_anchor_tail(d, 0, v2, a2, film_key="filmB") is True)
    tail_b = bundle_mod.load_anchor_tail(d, 0, film_key="filmB")
    check("filmB 读到 filmB 的锚点", bool(torch.equal(tail_b[0], v2)))
    check("filmA 读不到 filmB 的锚点", bundle_mod.load_anchor_tail(d, 0, film_key="filmA") is None)

# ── carry_tail 口径统一（2026-11-21 整窗/尾窗双口径死锁根治）──────────────
# 旧实现：锚点落盘把 [..., -7:] 切在宽度维（视频 latent 时间维是 dim2），存出
# (T_整镜, H, 7) 窄条；缓存键却按整窗哈希 → 锚点哈希永远对不上台账 carry →
# 锚点分支死锁。根治 = 锚点落盘与键哈希共用 carry_tail 唯一定义。
v_full = torch.randn(1, 24, 57, 66, 38)   # (B, C, T, H, W)：57 token / 66 行 / 38 列
a_full = torch.randn(1, 32, 2, 320)       # (B, C, 2, T)：320 音频步
tv, ta = bundle_mod.carry_tail(v_full, a_full)
check("carry_tail 视频切时间维（非宽度维）", tuple(tv.shape) == (1, 24, 7, 66, 38))
check("carry_tail 音频切末步", tuple(ta.shape) == (1, 32, 2, 36))
check("carry_tail 内容=末窗（逐位）",
      bool(torch.equal(tv, v_full[:, :, -7:, :, :]) and torch.equal(ta, a_full[..., -36:])))
tv2, ta2 = bundle_mod.carry_tail(tv, ta)
check("carry_tail 幂等（锚定路径 carry=锚点自身，键不变）",
      bool(torch.equal(tv2, tv) and torch.equal(ta2, ta)))
v_short = torch.randn(1, 24, 5, 66, 38)
a_short = torch.randn(1, 32, 2, 10)
tv3, ta3 = bundle_mod.carry_tail(v_short, a_short)
check("carry_tail 短输入取整窗", tuple(tv3.shape) == (1, 24, 5, 66, 38) and tuple(ta3.shape) == (1, 32, 2, 10))

# 统一不变量：锚定命中与链式续接产出同一个键——
#   链式路径: carry = 上一镜整窗输出 → pair_hash(*carry_tail(整窗))
#   锚定路径: carry = 锚点（= carry_tail(整窗) 落盘） → pair_hash(锚点)
h_chain = bundle_mod.pair_hash(*bundle_mod.carry_tail(v_full, a_full))
with tempfile.TemporaryDirectory() as d2:
    os.environ["LK_BUNDLE_ROOT"] = d2
    check("锚点落盘（尾窗）成功", bundle_mod.save_anchor_tail(d2, 9, tv, ta) is True)
    loaded = bundle_mod.load_anchor_tail(d2, 9)
    check("锚点落盘形状=尾窗", loaded is not None and tuple(loaded[0].shape) == (1, 24, 7, 66, 38))
    h_anchor = bundle_mod.pair_hash(*loaded)
    check("键哈希统一：链式(整窗→尾窗) == 锚定(锚点)", h_chain == h_anchor)
# 旧口径反例存证：整窗哈希 ≠ 尾窗哈希（这正是死锁的数学根源）
check("整窗哈希 ≠ 尾窗哈希（死锁根源存证）", bundle_mod.pair_hash(v_full, a_full) != h_chain)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
