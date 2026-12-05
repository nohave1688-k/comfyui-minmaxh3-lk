"""精修调度精简源码钉（2026-12-04）：重绘幅度唯一口径 = 步数+粗采步数。

用户蒸馏模型实测：absolute_linear 线性爬坡离蒸馏 LoRA 训练网格 → 画质劣化
→ refine_schedule / refine_entry_sigma 两控件删除，native_tail 网格截尾成为
唯一内部构造。行为无法离线全链验证（需模型），按仓库源码钉手法钉死：
①py 侧引号字面量 "absolute_linear" 全文零命中（分支/schema/tooltip 全清）；
②payload 两字段冻结规范常量（默认 0.30 画布键零失效）；③schema 无两 Input；
④JS onConfigure 迁移在场（旧 13 值画布 index10 的 σ 会静默落进 carry_blend
——唯一有害错位，迁移是安全底线）。
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

LV = os.path.join(_REPO, "gh", "long_video.py")
JS = os.path.join(_REPO, "web", "js", "minimax_h3_unified_v3.js")
ZH = os.path.join(_REPO, "locales", "zh", "nodeDefs.json")
src = open(LV, encoding="utf-8").read()
jsrc = open(JS, encoding="utf-8").read()
zsrc = open(ZH, encoding="utf-8").read()

# ── ① py 侧清场 ──────────────────────────────────────────────
check("引号字面量 \"absolute_linear\" 全文零命中（分支/schema/tooltip 全清）",
      '"absolute_linear"' not in src)
check("线性爬坡分支已删（elif entry < 0.999 零命中）", "elif entry < 0.999" not in src)
check("线性 linspace 构造已删", "linspace(entry" not in src)
check("full-regen 截断分支已删", "pre-T8 9/4 behavior" not in src)
check("签名已无 refine_entry_sigma 参数",
      "refine_entry_sigma=0.30" not in src.split("def run_refine_segments")[1].split(")")[0])
check("execute 已无 refine_schedule 传参",
      "refine_schedule=refine_schedule" not in src)
check("identity 恒等捷径块已删（second-identity 零命中）",
      '"second-identity"' not in src)
check("schema 无 refine_schedule Combo 输入",
      '"refine_schedule", options=' not in src)
check("schema 无 refine_entry_sigma Float 输入",
      '"refine_entry_sigma", default=' not in src)

# ── ② payload 冻结（键口径）──────────────────────────────────
check("payload 冻结 refine_entry_sigma=0.30（默认画布键零失效）",
      '"refine_entry_sigma": 0.30,' in src)
check("payload 冻结 refine_schedule=native_tail",
      '"refine_schedule": "native_tail",' in src)
check("冻结理由注释在场（升级一次性重采的告知随代码）",
      "同输出语义同键" in src)

# ── ③ native_tail 唯一构造 ───────────────────────────────────
check("native_tail 网格截尾构造在场", "full_grid[split:]" in src)
check("重绘唯一口径注释在场", "重绘幅度" in src and "唯一由" in src)

# ── ④ JS onConfigure 迁移 ────────────────────────────────────
check("迁移扩展名在场", "longvideo.minimax_h3_refine_schedule_migrate" in jsrc)
check("节点名判据 LKH3RefineSegments", '"LKH3RefineSegments"' in jsrc)
check("13 值判据在场", "wv.length === 13" in jsrc)
check("摘槽 splice(10, 1) 在场", "wv.splice(10, 1)" in jsrc)
check("调度字符串特征判据在场",
      '"native_tail" || wv[12] === "absolute_linear"' in jsrc)
check("有害错位告警注释在场（carry_blend 静默错位）",
      "carry_blend" in jsrc and "静默" in jsrc)

# ── ⑤ locales 孤儿键清场 ─────────────────────────────────────
check("zh locale 无 refine_entry_sigma 条目", '"refine_entry_sigma"' not in zsrc)
check("zh locale 无 refine_schedule 条目", '"refine_schedule"' not in zsrc)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
