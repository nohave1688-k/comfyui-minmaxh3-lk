"""台本范本守卫（round-trip）：examples/script_template.md 必须永远能被真
解析器零 error 解析——解析器演进导致范本过期的瞬间，本测试先红。

覆盖：
1.  范本解析：3 块零 error、warning 恰为 {no_table}（最小规范不含总表是
    2026-12-02 定案：总表/绝对区间是输入侧自检网，管线只消费 prompt/时长/
    外壳，无意深度利用开发）；
2.  结构：标题 / 简介≤20 字 / 外壳七键齐全 / 块时长序列 / 块号连续 /
    [Shot N] 连续 / 双镜切点整秒——范本必须示范全部教学点；
3.  说明节隔离：删掉「范本说明」节后 canonical 逐字等价（说明节是教学死
    重，解析器必须完全忽略；节名撞 _find 子串键会在此暴露）；
4.  下载路由：GET 返回范本原文 + 附件头（TestClient 直连 handler，与
    ComfyUI 注册同实现），文件缺失 → 404。
"""
import asyncio
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import doc_import as di

TPL = os.path.abspath(os.path.join(PKG, "examples", "script_template.md"))
TPL_BYTES = io.open(TPL, "rb").read()

ok = True


def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


# ── 1) 范本解析 ──────────────────────────────────────────────────────────────
text = di.extract_to_text("script_template.md", TPL_BYTES)
c = di.parse_script_doc(text)

err_diags = [d for d in c["diagnostics"] if d["severity"] == "error"]
warn_codes = [d["code"] for d in c["diagnostics"] if d["severity"] == "warning"]
check("范本: 零 error", not c["has_errors"] and not err_diags)
check("范本: warning 恰为一条 no_table",
      len(warn_codes) == 1 and warn_codes[0] == "no_table")

# ── 2) 结构（教学点必须全部在范本里示范到位）─────────────────────────────────
check("范本: 3 块 · 时长 5/6/5", [s["duration"] for s in c["shots"]] == [5, 6, 5])
check("范本: 块号连续 1/2/3", [s["index"] for s in c["shots"]] == [1, 2, 3])
check("范本: 标题非空", bool(c["title"]))
check("范本: 简介 ≤20 字", 0 < len(c["intro"]) <= 20)
check("范本: 外壳七键齐全非空",
      all(str(c["shell"].get(k) or "").strip() for k in di.SHELL_KEYS))
check("范本: 外壳原文非空", bool(c["shell_text"]))
check("范本: 每块以 [Shot 1] 起步",
      all(s["prompt"].lstrip().startswith("[Shot 1]") for s in c["shots"]))
check("范本: 块2示范双镜+整秒切点",
      "[Shot 2]" in c["shots"][1]["prompt"] and "At 00:03.000" in c["shots"][1]["prompt"])

# ── 3) 说明节隔离（删除后逐字等价）───────────────────────────────────────────
lines = text.split("\n")
start = next(i for i, l in enumerate(lines) if l.startswith("## 范本说明"))
end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
c2 = di.parse_script_doc("\n".join(lines[:start] + lines[end:]))
for key in ("title", "intro", "shell", "shell_text", "shots", "table", "diagnostics"):
    check(f"说明节隔离: {key} 等价", c[key] == c2[key])

# ── 4) 下载路由 ──────────────────────────────────────────────────────────────
from aiohttp.test_utils import TestClient, TestServer
from aiohttp import web


async def _route_smoke():
    app = web.Application()
    app.router.add_get("/template", di.doc_template_handler)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        resp = await client.get("/template")
        body = await resp.read()
        check("路由: 200 + 范本原文逐字", resp.status == 200 and body == TPL_BYTES)
        disp = resp.headers.get("Content-Disposition", "")
        check("路由: 附件头 + filename*", "attachment" in disp and "filename*" in disp)
        from urllib.parse import quote as _q
        check("路由: filename* 精确值（RFC 5987，safe='' 禁路径字符）",
              disp == "attachment; filename=\"script_template.md\"; filename*=UTF-8''"
              + _q(di.TEMPLATE_DOWNLOAD_NAME, safe=""))
        check("路由: Content-Type markdown+utf8",
              resp.headers.get("Content-Type", "").replace(" ", "").startswith("text/markdown"))
        old = di.TEMPLATE_REL_PATH
        di.TEMPLATE_REL_PATH = os.path.join("..", "examples", "__missing__.md")
        try:
            resp2 = await client.get("/template")
            check("路由: 文件缺失 → 404", resp2.status == 404)
        finally:
            di.TEMPLATE_REL_PATH = old
    finally:
        await client.close()


asyncio.run(_route_smoke())

print("\n" + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
