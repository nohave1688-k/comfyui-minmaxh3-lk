"""端口命名一致性守卫（2026-11-26 用户定案：同名功能全包统一名）。

同一段计划 socket（LKH3_H3_SEGMENTS，v3.0.0 前旧名 LANXI_H3_SEGMENTS）曾有
四种展示名（分段计划/分镜序列/segments/分镜计划）——节点各自为政的漂移。
本测试遍历全包节点 schema，按 socket 类型钉死唯一正名；新节点端口命名漂移
会在测试期当场被抓（2026-12-04 i18n 抓到 Segment Plan/Segment plan 两态=守卫
价值复演）。
正名表（2026-12-04 英文基线）：Segment Plan（LKH3_H3_SEGMENTS）/
Shot Sequence（LK_H3_SHOT_GROUP，镜头链）/ Decode Settings（LK_H3_RUNTIME）。
旧中文名曾是正名（分段计划/分镜序列/解码设置）——socket 键名未动，仅显示层。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

CANONICAL = {
    "LKH3_H3_SEGMENTS": "Segment Plan",
    "LK_H3_SHOT_GROUP": "Shot Sequence",
    "LK_H3_RUNTIME": "Decode Settings",
}

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


from gh import audio_ops, learned_upscale, long_video, nodes  # noqa: E402

classes = []
for mod in (nodes, audio_ops, learned_upscale, long_video):
    for name in dir(mod):
        obj = getattr(mod, name)
        if (isinstance(obj, type) and obj.__module__ == mod.__name__
                and callable(getattr(obj, "define_schema", None))):
            classes.append(obj)
check(f"遍历到 {len(classes)} 个节点类（>10）", len(classes) > 10)

seg_ports = []
chain_ports = []
runtime_ports = []
schema_failures = []
for cls in classes:
    try:
        schema = cls.define_schema()
    except Exception as exc:
        schema_failures.append(f"{cls.__name__}: {exc}")
        continue
    for direction, ports in (("in", schema.inputs or []), ("out", schema.outputs or [])):
        for port in ports:
            io_type = getattr(port, "io_type", None)
            display = getattr(port, "display_name", None)
            if io_type in CANONICAL:
                rec = (cls.__name__, direction, io_type, display)
                seg_ports.append(rec) if io_type == "LKH3_H3_SEGMENTS" else (
                    chain_ports.append(rec) if io_type == "LK_H3_SHOT_GROUP"
                    else runtime_ports.append(rec))
check("全部 schema 可构建（无异常）", not schema_failures)

seg_bad = [r for r in seg_ports if r[3] != CANONICAL["LKH3_H3_SEGMENTS"]]
chain_bad = [r for r in chain_ports if r[3] != CANONICAL["LK_H3_SHOT_GROUP"]]
rt_bad = [r for r in runtime_ports if r[3] != CANONICAL["LK_H3_RUNTIME"]]
check(f"分段计划端口（{len(seg_ports)} 个）全部正名 Segment Plan",
      len(seg_ports) > 0 and not seg_bad)
check(f"分镜序列端口（{len(chain_ports)} 个）全部正名 Shot Sequence",
      len(chain_ports) > 0 and not chain_bad)
check(f"解码设置端口（{len(runtime_ports)} 个）全部正名 Decode Settings",
      len(runtime_ports) > 0 and not rt_bad)
for r in seg_bad:
    print(f"  -> 漂移: {r[0]}.{r[1]} {r[2]} display={r[3]!r}")
for r in chain_bad:
    print(f"  -> 漂移: {r[0]}.{r[1]} {r[2]} display={r[3]!r}")

# 直通口存在性（2026-11-26 用户定案）：一跑接力 / 学习型放大 必须有分段计划输出
by_cls = {}
for cls in classes:
    by_cls[cls.__name__] = cls
for node_cls, label in (("LKH3LoadFirstPassGH", "一跑接力"),
                        ("MiniMaxH3AVLearnedUpscaleGH", "学习型放大")):
    cls = by_cls.get(node_cls)
    outs = [getattr(p, "display_name", None) for p in (cls.define_schema().outputs or [])] if cls else []
    check(f"{label} 有「Segment Plan」直通输出口", "Segment Plan" in outs)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
