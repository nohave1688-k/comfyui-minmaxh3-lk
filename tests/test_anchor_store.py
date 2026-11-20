"""出口锚点库：写一次即不可变 + carry 哈希跨编辑稳定（编辑任意分镜不影响其他分镜的根基）。"""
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
    v1 = torch.randn(1, 24, 7, 46, 26)
    a1 = torch.randn(1, 32, 2, 36)
    v2 = torch.randn(1, 24, 7, 46, 26)
    a2 = torch.randn(1, 32, 2, 36)

    check("首次写入成功", bundle_mod.save_anchor_tail(d, 0, v1, a1) is True)
    tail = bundle_mod.load_anchor_tail(d, 0)
    check("读取返回张量对", tail is not None and tail[0].shape == v1.shape)
    check("内容 = 首采内容（逐位）", bool(torch.equal(tail[0], v1) and torch.equal(tail[1], a1)))

    # 编辑重采：同位置再次写入必须被拒绝（不可变）
    check("二次写入被拒绝（不可变）", bundle_mod.save_anchor_tail(d, 0, v2, a2) is False)
    tail = bundle_mod.load_anchor_tail(d, 0)
    check("内容仍为首采内容", bool(torch.equal(tail[0], v1)))

    # carry 哈希跨「编辑」稳定：锚点内容不变 → 下一镜缓存键的 carry 分量不变
    h1 = bundle_mod.pair_hash(tail[0], tail[1])
    tail = bundle_mod.load_anchor_tail(d, 0)
    h2 = bundle_mod.pair_hash(tail[0], tail[1])
    check("carry 哈希跨重跑稳定", h1 == h2)

    # 各位置独立：写位置 1 不影响位置 0
    bundle_mod.save_anchor_tail(d, 1, v2, a2)
    tail0 = bundle_mod.load_anchor_tail(d, 0)
    check("位置独立（编辑镜 N 不改写锚点 N-1）", bool(torch.equal(tail0[0], v1)))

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

    # film_key 身份隔离（R1-B 发现2）：同目录两部片的锚点互不可见
    check("带 film_key 写入", bundle_mod.save_anchor_tail(d, 0, v2, a2, film_key="filmB") is True)
    tail_b = bundle_mod.load_anchor_tail(d, 0, film_key="filmB")
    check("filmB 读到 filmB 的锚点", bool(torch.equal(tail_b[0], v2)))
    check("filmA 读不到 filmB 的锚点", bundle_mod.load_anchor_tail(d, 0, film_key="filmA") is None)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
