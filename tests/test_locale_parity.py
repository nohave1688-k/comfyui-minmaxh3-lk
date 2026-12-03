"""zh 语言包结构守卫（2026-12-04 深审修复钉守）。

前端（comfyui_frontend 1.59.x resolveNodeDefSlotText）对 outputs 段按
【槽位下标】构造查询路径（outputs.<i>）——按输出【名字】键控的译文是永远
查不到的死键（662c453 迁移事故：全部输出译文失聪、zh 界面输出槽回退英文）。
本守卫钉死三条：
① outputs 键必须是 schema 输出下标内的整数串（键位机制永久有效）；
② outputs 全覆盖（每个 schema 输出槽都有 zh 条目——本包口径：输出名是
  用户接线时的高频阅读面，不允许回退英文）;
③ zh inputs 键 ⊆ schema 输入 id（schema 改名/删控件后留下的孤儿键当场抓）。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

from gh import audio_ops, learned_upscale, long_video, nodes  # noqa: E402

zh = json.load(open(os.path.join(PKG, "locales", "zh", "nodeDefs.json"),
                    encoding="utf-8"))

schemas = {}
for mod in (nodes, audio_ops, learned_upscale, long_video):
    for name in dir(mod):
        obj = getattr(mod, name)
        if not (isinstance(obj, type) and obj.__module__ == mod.__name__):
            continue
        if not hasattr(obj, "define_schema"):
            continue
        try:
            s = obj.define_schema()
        except Exception:
            continue
        nid = getattr(s, "node_id", None)
        if nid and nid.startswith("LKH3"):
            schemas[nid] = s

check("zh 包节点覆盖 = schema 节点覆盖", set(zh.keys()) == set(schemas.keys()))

bad_keys, missing_out, orphan_in = [], [], []
for nid, s in schemas.items():
    outs = list(s.outputs or [])
    zh_outs = zh[nid].get("outputs", {})
    for k in zh_outs:
        if not (k.isdigit() and int(k) < len(outs)):
            bad_keys.append(f"{nid}.outputs.{k}")
    for i in range(len(outs)):
        if str(i) not in zh_outs:
            missing_out.append(f"{nid}.outputs[{i}]")
    ins = list(s.inputs or [])
    zh_ins = zh[nid].get("inputs", {})
    ids = {i.id for i in ins}
    for k in zh_ins:
        if k not in ids:
            orphan_in.append(f"{nid}.inputs.{k}")

check(f"outputs 键全为下标内整数串（坏键 {bad_keys}）", not bad_keys)
check(f"outputs 全覆盖（缺口 {missing_out}）", not missing_out)
check(f"inputs 零孤儿键（孤儿 {orphan_in}）", not orphan_in)

# 名称抽样钉守：前端 label 优先级 label > localized_name > 译名 > 名字——
# 抽三处曾出事故的译名钉住（outputs 索引化回归 / DocImport slot0 / Composer 组合）。
check("DocImport slot0 zh 名 = 全片提示词",
      zh["LKH3DocImport"]["outputs"]["0"]["name"] == "全片提示词")
check("Composer segments 输出有 zh 名（曾整体失聪）",
      zh["LKH3Composer"]["outputs"]["0"]["name"] == "分段计划")
check("Composer 恢复被误删的 8 输入中文名",
      zh["LKH3Composer"]["inputs"]["clip_name"].get("name") == "CLIP模型"
      and zh["LKH3Composer"]["inputs"]["aspect"].get("name") == "宽高比例"
      and zh["LKH3Composer"]["inputs"]["audio_mode"].get("name") == "音频参考模式"
      and zh["LKH3Composer"]["inputs"]["latent_continue"].get("name") == "潜空间续接")

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
