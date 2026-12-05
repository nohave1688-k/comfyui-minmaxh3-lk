"""迁移脚本 round-trip：合成旧口径束 → dry-run 零写入 → apply 落盘 → 幂等 → 新旧并存去重。

锁住 2026-11-21 迁移的运维契约（对抗性复审 F2：有状态多中断路径的运维工具
必须有行为测试——本测试以子进程实跑 tools/migrate_carry_tail_hash.py）。
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
TOOL = os.path.join(PKG, "tools", "migrate_carry_tail_hash.py")
sys.path.insert(0, PKG)
sys.path.insert(0, r"F:/ComfyUI-aki-v3.2/ComfyUI")

import torch
from safetensors.torch import save_file
from gh import bundle as bundle_mod

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

def run_tool(bundle_dir, *flags):
    # 子进程 -I（隔离）会忽略 PYTHONUTF8/PYTHONIOENCODING——GBK 控制台上
    # 中文报告按 cp936 落管、父进程按 UTF-8 解码即炸（0xd2 UnicodeDecodeError
    # → stdout=None）。-X utf8 是命令行旗标不受 -I 忽略：显式钉死两端编码。
    return subprocess.run(
        [sys.executable, "-I", "-X", "utf8", TOOL, bundle_dir, *flags],
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )

def sha16(t):
    d = t.detach().to("cpu").contiguous().numpy()
    return hashlib.sha256(memoryview(d).cast("B")).hexdigest()[:16]

def make_bundle(d):
    """三镜旧口径束：台账 carry=整窗哈希、文件按旧键名、锚点全是宽度维窄条废件。"""
    os.makedirs(d, exist_ok=True)
    man = {"version": 1, "film_key": "testfilm01",
           "identity": {"width": 608, "height": 1056, "segment_count": 3},
           "first": {}, "second": {}}
    contents = []
    for n in range(3):
        torch.manual_seed(1000 + n)
        v = torch.randn(1, 24, 37 + n, 66, 38)   # T 随镜不同
        a = torch.randn(1, 32, 2, 180)
        contents.append((v, a))
        full_carry = "none" if n == 0 else f"{sha16(contents[n-1][0])}:{sha16(contents[n-1][1])}"
        spec = hashlib.sha256(f"spec{n}".encode()).hexdigest()
        key = bundle_mod.key_of(spec, full_carry)
        man["first"][str(n)] = {"key": key, "spec_hash": spec, "carry_hash": full_carry,
                                "seed": 1, "audio_mode": "reference_only",
                                "updated": "2026-11-20T00:00:00"}
        save_file({"video": v, "audio": a},
                  os.path.join(d, f"seg{n + 1:03d}_{key[:12]}_first.safetensors"))
        # 旧 bug 时代的窄条废锚点
        save_file({"video": torch.randn(1, 24, 37 + n, 66, 7), "audio": torch.randn(1, 32, 2, 36)},
                  os.path.join(d, f"seg{n + 1:03d}_anchor_testfilm01.safetensors"))
    bundle_mod.save_manifest(d, man)
    return man, contents

with tempfile.TemporaryDirectory() as d:
    os.environ["LK_BUNDLE_ROOT"] = d
    man, contents = make_bundle(d)
    old_keys = [man["first"][str(n)]["key"] for n in range(3)]
    old_files = [os.path.join(d, f"seg{n + 1:03d}_{old_keys[n][:12]}_first.safetensors") for n in range(3)]
    snap = {p: bundle_mod.sha256_file(p) for p in old_files if os.path.isfile(p)}

    # 1) dry-run：零写入
    r = run_tool(d)
    check("dry-run 退出码 0", r.returncode == 0)
    check("dry-run 零写入（文件快照不变）",
          all(os.path.isfile(p) and bundle_mod.sha256_file(p) == h for p, h in snap.items()))
    check("dry-run 报告 2 条待迁移", "2 条键/carry 更新" in r.stdout)

    # 2) apply：改名 + 锚点重建 + 验证
    r = run_tool(d, "--apply")
    check("apply 退出码 0", r.returncode == 0)
    check("apply 验证通过", "验证通过" in r.stdout)
    man2 = bundle_mod.load_manifest(d)
    first = man2["first"]
    tail_ok = True
    for n in range(3):
        e = first[str(n)]
        tail_ok = tail_ok and e["key"] == bundle_mod.key_of(e["spec_hash"], e["carry_hash"])
        expect_carry = "none" if n == 0 else bundle_mod.pair_hash(
            *bundle_mod.carry_tail(*contents[n - 1]))
        tail_ok = tail_ok and e["carry_hash"] == expect_carry
        tail_ok = tail_ok and os.path.isfile(
            os.path.join(d, f"seg{n + 1:03d}_{e['key'][:12]}_first.safetensors"))
    check("台账键=尾窗口径 + carry=上游尾窗 + 文件按新键在位", tail_ok)
    # 旧键文件已不在（被改名，不是复制）——镜1 carry=none 键不变，文件本就保留
    check("旧键文件已消失（改键条目）",
          not any(os.path.isfile(p) for n, p in enumerate(old_files) if n >= 1))
    # 锚点：尾窗形状 + 画布 38x66 + 哈希=下游 carry
    anchor_ok = True
    for n in range(3):
        at = bundle_mod.load_anchor_tail(d, n, film_key="testfilm01")
        anchor_ok = anchor_ok and at is not None and tuple(at[0].shape) == (1, 24, 7, 66, 38)
        if n < 2:
            anchor_ok = anchor_ok and bundle_mod.pair_hash(*at) == first[str(n + 1)]["carry_hash"]
    check("锚点=尾窗窄废件已重建且哈希对齐下游 carry", anchor_ok)

    # 3) 幂等：重复 apply 直接退出
    r = run_tool(d, "--apply")
    check("重复 apply 幂等退出", r.returncode == 0 and "无需迁移" in r.stdout)

    # 4) 新旧并存去重（旧代码队列按旧键名重建过同一内容的盘面）：
    #    恢复旧台账 + 复制一份旧键名文件（内容一致）→ apply 应删旧留新并收敛
    man3 = bundle_mod.load_manifest(d)
    for n in range(1, 3):
        e = man3["first"][str(n)]
        new_p = os.path.join(d, f"seg{n + 1:03d}_{e['key'][:12]}_first.safetensors")
        old_key = old_keys[n]
        shutil.copyfile(new_p, os.path.join(d, f"seg{n + 1:03d}_{old_key[:12]}_first.safetensors"))
        e["key"] = old_key
        e["carry_hash"] = bundle_mod.pair_hash(*contents[n - 1])  # 回填整窗 carry（旧口径）
    bundle_mod.save_manifest(d, man3)
    r = run_tool(d, "--apply")
    check("并存盘面 apply 退出码 0", r.returncode == 0)
    check("并存去重生效（删旧留新）", "删旧留新" in r.stdout)
    man4 = bundle_mod.load_manifest(d)
    converge = all(
        man4["first"][str(n)]["carry_hash"] == (
            "none" if n == 0 else bundle_mod.pair_hash(*bundle_mod.carry_tail(*contents[n - 1])))
        for n in range(3))
    check("并存盘面收敛到尾窗口径", converge and "验证通过" in r.stdout)
    check("旧键名副本已清除（改键条目）", not any(
        os.path.isfile(os.path.join(d, f"seg{n + 1:03d}_{old_keys[n][:12]}_first.safetensors"))
        for n in range(1, 3)))

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
