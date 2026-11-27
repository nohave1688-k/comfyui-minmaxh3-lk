# -*- coding: utf-8 -*-
"""前端扩展加载门（面板全空 P0 的复发守卫）。

node --check 只验语法，验不了「语法合法但模块加载时顶层执行炸」：
11-19 事故 = 相邻字符串漏逗号（语法错）→ 全包扩展零注册；
11-23 事故 = 文件拼接漏换行把函数头粘进注释行 → 函数体变顶层语句
（语法合法！）→ 模块加载即 ReferenceError → 全部扩展零注册 → 面板全空。
本测试用 stub 环境对整个扩展模块做真实求值：模块必须无异常加载，且
全部面板/徽标入口扩展必须到场。node 缺席时跳过并提示。
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
JS = os.path.join(PKG, "web", "js", "minimax_h3_unified_v3.js")

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

node = shutil.which("node")
if node is None:
    print("  SKIP node 不在 PATH——前端加载门无法执行（强烈建议安装 node）")
    sys.exit(0)

REQUIRED_EXTS = [
    # 分镜/组/矩阵/文档导入面板接线全在 integration 扩展里——它缺席 = 四面板全空
    "longvideo.minimax_h3_integration",
    "longvideo.titles",
    "longvideo.minimax_h3_bundle_manager",
    "longvideo.minimax_h3_rehash_badge",
]

HARNESS = r'''
const fs = require("fs");
let src = fs.readFileSync(process.env.JS_PATH, "utf8");
const registered = [];
src = src.replace('import { app } from "/scripts/app.js";',
                  'const app = { registerExtension: (o) => registered.push(o.name), graph: null };');
src = src.replace('import { api } from "/scripts/api.js";',
                  'const api = { addEventListener(){}, removeEventListener(){}, fetchApi: async () => ({ json: async () => ({}) }) };');
// 语义探针：文档导入账本基线的归一尺（lkdocNormRow = buildLedger.baseline_rows
// 的逐行口径）与透明行判定——「账本基线=文档行集」防线的 JS 侧执行级验证。
src += ";globalThis.__lkProbe = { normRow: (typeof lkdocNormRow === 'function' ? lkdocNormRow : null), hasContent: (typeof lkdocHasContent === 'function' ? lkdocHasContent : null) };"
const stubDoc = {
    createElement: () => ({ style: {}, appendChild(){} }),
    head: { appendChild(){} },
    addEventListener(){}, removeEventListener(){},
};
try {
    new Function("document", "window", "registered", src)(stubDoc, {}, registered);
    const probe = globalThis.__lkProbe || {};
    const normRow = probe.normRow;
    const hc = probe.hasContent;
    const vec = [
        [{ prompt: "甲", duration: 20 }, { prompt: "甲", duration: 15 }],
        [{ prompt: "乙", duration: "" }, { prompt: "乙", duration: 5 }],
        [{ prompt: "丙", duration: null }, { prompt: "丙", duration: 5 }],
        [{ prompt: "丁", duration: -3 }, { prompt: "丁", duration: 1 }],
        [{ prompt: "戊", duration: "7" }, { prompt: "戊", duration: 7 }],
    ];
    const normOK = !!normRow && vec.every(([inp, want]) => {
        const g = normRow(inp);
        return g && g.prompt === want.prompt && g.duration === want.duration;
    });
    const hasOK = !!hc && hc({ prompt: "  " }) === false
        && hc({ images: ["x"] }) === true && hc({}) === false;
    console.log(JSON.stringify({ ok: true, extensions: registered, normOK, hasOK }));
} catch (e) {
    console.log(JSON.stringify({ ok: false, error: e.constructor.name + ": " + e.message }));
}
'''

# 1) 语法门
r = subprocess.run([node, "--check", JS], capture_output=True, text=True)
check("node --check 语法门", r.returncode == 0)
if r.returncode != 0:
    print((r.stderr or r.stdout)[:600])

# 2) 加载门：stub 求值整个模块（node --check 的盲区就在这）
if r.returncode == 0:
    env = dict(os.environ, JS_PATH=JS)
    r2 = subprocess.run([node, "-e", HARNESS], capture_output=True, text=True, env=env)
    try:
        data = json.loads(r2.stdout.strip().splitlines()[-1])
    except Exception:
        data = {"ok": False, "error": (r2.stderr or r2.stdout)[:400]}
    check("模块加载门（stub 求值零异常）", data.get("ok") is True)
    check("语义探针：lkdocNormRow 归一尺（账本基线口径）",
          data.get("ok") is True and data.get("normOK") is True)
    check("语义探针：lkdocHasContent 透明行判定",
          data.get("ok") is True and data.get("hasOK") is True)
    if not data.get("ok"):
        print("   " + str(data.get("error"))[:400])
    else:
        exts = data.get("extensions") or []
        for name in REQUIRED_EXTS:
            check("扩展注册：" + name, name in exts)
        check("扩展总数 ≥ 6（无静默丢失）", len(exts) >= 6)

print("\n" + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
