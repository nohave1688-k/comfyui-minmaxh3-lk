"""台本 skill 包守卫（二期）：examples/doc_skill/ 是「同一文档规范」给第三方
AI 助手（豆包/千问等 skill 平台）的分发渠道，本测试锁三件事：

1.  零漂移：包内 范本.md 必须与 examples/script_template.md **逐字节相等**
    （skill 的示例=范本，两份手维护必漂移——改范本后重拷贝，测试红即提醒）；
2.  内容不缺项：SKILL.md frontmatter 合规（平台 caps）、外壳七键逐字在文、
    硬规则/自检/报错回修闭环/「不要总表」负向指令/版本戳逐点在场；
3.  下载路由：GET /lk/minimax_h3/doc_import/skill 内存现建 zip（恒与源同步，
    TestClient 直连 handler 与 ComfyUI 注册同实现）：成员齐全、包内范本=源、
    附件头、源缺失 → 404。

分发物 zip 文件不进测试——构建唯一实现 = build_skill_zip_bytes（路由每请求
现建；tools/build_doc_skill_zip.py 只是把它写成文件的手工薄壳），源目录才是
事实源。
"""
import io
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import doc_import as di

SKILL = os.path.join(PKG, "examples", "doc_skill", "SKILL.md")
FANBEN = os.path.join(PKG, "examples", "doc_skill", "template.md")
TEMPLATE = os.path.join(PKG, "examples", "script_template.md")

ok = True


def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


skill_text = io.open(SKILL, "rb").read().decode("utf-8")
# autocrlf 工作区归一（blob 是 LF；断言按行结构，与 EOL 无关）
skill_text = skill_text.replace("\r\n", "\n")
fanben_bytes = io.open(FANBEN, "rb").read()
template_bytes = io.open(TEMPLATE, "rb").read()

# ── 1) 零漂移：包内范本 = 随包范本（逐字节）──────────────────────────────────
check("template.md 与 script_template.md 逐字节相等", fanben_bytes == template_bytes)

# ── 2) frontmatter 合规 ─────────────────────────────────────────────────────
check("frontmatter: --- 开头", skill_text.startswith("---\n"))
m = re.search(r"^---\n(.*?)\n---\n", skill_text, re.DOTALL)
check("frontmatter: 块存在", bool(m))
fm = m.group(1) if m else ""
check("frontmatter: name 正确且与目录同名", "name: lk3-script-doc" in fm)
desc_m = re.search(r"^description: (.+)$", fm, re.MULTILINE)
check("frontmatter: description 在场", bool(desc_m))
check("frontmatter: description ≤1024（平台上限）",
      bool(desc_m) and len(desc_m.group(1)) <= 1024)
check("frontmatter: description 带触发词（台本/导入）",
      bool(desc_m) and "台本" in desc_m.group(1) and "导入" in desc_m.group(1))

# ── 3) 内容不缺项 ───────────────────────────────────────────────────────────
check("外壳七键逐字在场",
      all(k in skill_text for k in di.SHELL_KEYS))
for token, why in [
    ("整数秒", "时长硬规则"),
    ("1–15", "时长范围"),
    ("[Shot 1]", "镜头行规则"),
    ("At 00:03.000", "切点格式示例"),
    ("分镜块 1 · 5 s", "块标题示例"),
    ("<d>[Chinese]", "对白约定"),
    ("不要写「切块总表」", "负向指令：总表"),
    ("绝对区间", "负向指令：区间"),
    ("template.md", "示例文件引用"),
    ("完整全文", "输出方式：整文交付"),
    ("唯一权威", "诊断权威条款"),
    ("诊断原文", "报错回修闭环"),
    ("规范版本：", "版本戳"),
]:
    check(f"内容: {why}", token in skill_text)
check("内容: 版本戳带日期", re.search(r"规范版本：\d{4}-\d{2}-\d{2}", skill_text) is not None)

# ── 4) 下载路由（内存现建，恒与源同步）───────────────────────────────────────
import asyncio
from aiohttp.test_utils import TestClient, TestServer
from aiohttp import web


async def _route_smoke():
    app = web.Application()
    app.router.add_get("/skill", di.doc_skill_handler)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        resp = await client.get("/skill")
        body = await resp.read()
        check("路由: 200 + zip 可开", resp.status == 200
              and zipfile.ZipFile(io.BytesIO(body)).testzip() is None)
        zf = zipfile.ZipFile(io.BytesIO(body))
        check("路由: zip 成员齐全（顶层目录）",
              sorted(zf.namelist()) == sorted("lk3-script-doc/" + n for n in di.SKILL_FILES))
        check("路由: 包内范本=范本源（逐字节）",
              zf.read("lk3-script-doc/template.md") == template_bytes)
        check("路由: 中文条目名带 UTF-8 flag（Windows 解压兼容关键位）",
              all((zi.flag_bits & 0x800) or zi.filename.isascii() for zi in zf.infolist()))
        check("路由: 附件头", "attachment" in resp.headers.get("Content-Disposition", ""))
        old = di.SKILL_REL_PATH
        di.SKILL_REL_PATH = os.path.join("..", "examples", "__missing_dir__")
        try:
            resp2 = await client.get("/skill")
            check("路由: 源缺失 → 404", resp2.status == 404)
        finally:
            di.SKILL_REL_PATH = old
    finally:
        await client.close()


asyncio.run(_route_smoke())

print("\n" + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
