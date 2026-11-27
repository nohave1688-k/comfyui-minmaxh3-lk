# -*- coding: utf-8 -*-
"""aimdo malloc graph 降级标记的跨重启语义（CPU-only）。

钉住 2026-11-21 根治#1：降级持久化（写跨重启标记）+ 版本感知失效
（aimdo/ComfyUI 任一升级自动重新尝试编译=上游修复后自愈）+ 损坏容忍。
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

import comfy.cli_args
from gh import long_video as lv

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

orig_flag = lv._AIMDO_DEGRADED
orig_compiler = comfy.cli_args.args.disable_comfy_compiler
try:
    with tempfile.TemporaryDirectory() as d:
        os.environ.pop("LK_KEEP_COMPILER", None)  # 隔离宿主环境（R3 P3：环境变量会让 restore 走逃生舱分支）
        mp = os.path.join(d, "marker.json")
        lv._aimdo_degrade_marker_path = lambda: mp
        lv._AIMDO_DEGRADED = False
        comfy.cli_args.args.disable_comfy_compiler = False

        # 1) 降级：进程级置位 + 标记落盘（带双版本）
        lv._degrade_aimdo_malloc_graph()
        check("降级置位 disable_comfy_compiler", comfy.cli_args.args.disable_comfy_compiler is True)
        check("进程级幂等标记置位", lv._AIMDO_DEGRADED is True)
        check("标记文件已写", os.path.isfile(mp))
        data = json.load(open(mp, encoding="utf-8"))
        check("标记带 aimdo/ComfyUI 双版本", bool(data.get("aimdo_version")) and bool(data.get("comfyui_version")))

        # 2) 新会话 restore：同版本 → 沿用降级（零失败起步）
        lv._AIMDO_DEGRADED = False
        comfy.cli_args.args.disable_comfy_compiler = False
        lv._restore_aimdo_degradation()
        check("同版本 restore 沿用降级", comfy.cli_args.args.disable_comfy_compiler is True and lv._AIMDO_DEGRADED)
        check("同版本 restore 保留标记", os.path.isfile(mp))

        # 2.5) LK_KEEP_COMPILER=1 逃生舱：同版本标记在场，本会话跳过压制
        os.environ["LK_KEEP_COMPILER"] = "1"
        lv._AIMDO_DEGRADED = False
        comfy.cli_args.args.disable_comfy_compiler = False
        lv._restore_aimdo_degradation()
        check("LK_KEEP_COMPILER=1 → 跳过压制（编译重试开启）",
              comfy.cli_args.args.disable_comfy_compiler is False and lv._AIMDO_DEGRADED is False)
        check("LK_KEEP_COMPILER=1 → 标记保留（下轮不带该变量即恢复压制）", os.path.isfile(mp))
        os.environ.pop("LK_KEEP_COMPILER", None)

        # 3) 版本变化 → 标记失效删除、重新尝试编译
        data["aimdo_version"] = data["aimdo_version"] + ".new"
        json.dump(data, open(mp, "w", encoding="utf-8"))
        lv._AIMDO_DEGRADED = False
        comfy.cli_args.args.disable_comfy_compiler = False
        lv._restore_aimdo_degradation()
        check("版本变化 → 重新尝试编译（不再降级）",
              comfy.cli_args.args.disable_comfy_compiler is False and lv._AIMDO_DEGRADED is False)
        check("版本变化 → 旧标记已删除", not os.path.isfile(mp))

        # 4) 损坏标记 → 容忍删除、不崩溃
        with open(mp, "w", encoding="utf-8") as fh:
            fh.write("corrupted-not-json{{{" * 3)
        lv._AIMDO_DEGRADED = False
        comfy.cli_args.args.disable_comfy_compiler = False
        lv._restore_aimdo_degradation()
        check("损坏标记被容忍删除", comfy.cli_args.args.disable_comfy_compiler is False and not os.path.isfile(mp))

        # 5) 无标记 restore 是干净 no-op
        lv._AIMDO_DEGRADED = False
        lv._restore_aimdo_degradation()
        check("无标记 restore no-op", lv._AIMDO_DEGRADED is False)
finally:
    lv._AIMDO_DEGRADED = orig_flag
    comfy.cli_args.args.disable_comfy_compiler = orig_compiler
    # 还原被 monkeypatch 的路径函数（del 恢复模块原定义）
    if "aimdo_degrade_marker_path" in vars(lv) and getattr(lv._aimdo_degrade_marker_path, "__module__", None) == __name__:
        del lv._aimdo_degrade_marker_path

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
