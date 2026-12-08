"""文档导入分镜（LKH3DocImport）后端测试：提取层 / 解析层 / 对账引擎。

金标准 = tests/fixtures/doc_import_standup.md（真实交付文档，25 块脱口秀）。
覆盖：
1.  golden 解析：25 块、时长序列与切块总表一致、外壳七段、逐字 prompt、零诊断；
2.  docx 提取：测试内手工构造最小 OOXML → 提取 → 与 md 解析逐字等价；
3.  txt/编码：txt 直读、utf-8 BOM、utf-16、gbk（en-dash→em-dash 可编码）；
4.  诊断：error（块号不符/时长非整秒/区间断开/shot 跳号/切点违规）与
    warning（超 8s/简介超 20 字/无总表）逐条触发；
5.  节点 execute：外壳快照透传 + 坏/旧账本容错 + import_policy 退役；
6.  路由层：parse 全场景（对账路由已随导入即结果定案退役——2026-11-23）。
"""
import base64
import io
import json
import os
import sys
import zipfile
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import doc_import as di
from gh import nodes as gh_nodes

FIXTURE = os.path.join(HERE, "fixtures", "doc_import_standup.md")
MD_BYTES = io.open(FIXTURE, "rb").read()
MD_TEXT = MD_BYTES.decode("utf-8").replace(chr(13)+chr(10), chr(10))  # 工作区 CRLF 免疫

ok = True


def _matrix_rows(canonical):
    # canonical → 矩阵行（R1 深审：doc_import.canonical_to_matrix_rows 生产
    # 代码零调用——JS 自行 parsed.shots.map 构行；该通道移入测试作 golden 对照）。
    return [{"prompt": str(s["prompt"]), "duration": int(s["duration"]),
             "inherit_refs": True}
            for s in canonical.get("shots") or []]


def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


# ── 1) golden 解析 ───────────────────────────────────────────────────────────
text = di.extract_to_text("show.md", MD_BYTES)
c = di.parse_script_doc(text)
check("golden: 25 块", len(c["shots"]) == 25)
check("golden: 零诊断（校验干净）", c["diagnostics"] == [] and not c["has_errors"])
check("golden: 标题", c["title"] == "废柴兄弟老关 · 单口脱口秀 H3 分镜块")
check("golden: 简介", c["intro"] == "废柴兄弟老关：不会成功，也不会不开心")
check("golden: 时长序列", [s["duration"] for s in c["shots"]]
      == [8, 7, 8, 8, 7, 6, 8, 6, 5, 6, 7, 5, 7, 5, 8, 5, 6, 7, 6, 8, 5, 7, 7, 5, 6])
check("golden: 总时长 163s", sum(s["duration"] for s in c["shots"]) == 163)
check("golden: 块号 1..25 连续", [s["index"] for s in c["shots"]] == list(range(1, 26)))
check("golden: 外壳七段", sorted(c["shell"].keys()) == sorted(di.SHELL_KEYS))
check("golden: 外壳文本含 subject_definitions", "subject_definitions:" in c["shell_text"])
check("golden: shell.summary 非空", len(c["shell"]["summary"]) > 100)
check("golden: 块1 prompt 逐字开头",
      c["shots"][0]["prompt"].startswith("[Shot 1] A front-on medium shot. <Subject 1> (S1) walks in"))
check("golden: 块1 含 <d> 台词", "<d>[Chinese] 各位朋友" in c["shots"][0]["prompt"])
check("golden: 块1 双 shot", c["shots"][0]["shot_count"] == 2
      and c["shots"][0]["start"] == 0.0 and c["shots"][0]["end"] == 8.0)
check("golden: 块25 含鞠躬收尾", "bows deeply" in c["shots"][-1]["prompt"])
check("golden: 切块总表 25 行", len(c["table"]) == 25)
check("golden: 矩阵行 25（文档字段组 + inherit_refs 对齐面板加镜）",
      _matrix_rows(c) == [{"prompt": s["prompt"], "duration": s["duration"],
                           "inherit_refs": True}
                          for s in c["shots"]])

# ── 2) docx 提取（测试内手工构造最小 OOXML）────────────────────────────────
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _docx_para(text_="", heading=None, bold=False):
    props = f'<w:pPr><w:pStyle w:val="Heading{heading}"/></w:pPr>' if heading else ""
    rpr = "<w:rPr><w:b/></w:rPr>" if bold else ""
    run = f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text_)}</w:t></w:r>' if text_ else ""
    return f"<w:p>{props}{run}</w:p>"


def _docx_table(lines):
    trs = []
    for line in lines:
        cells = line.strip().strip("|").split("|")
        tcs = "".join(
            f'<w:tc><w:p><w:r><w:t xml:space="preserve">{escape(cl.strip())}</w:t></w:r></w:p></w:tc>'
            for cl in cells)
        trs.append(f"<w:tr>{tcs}</w:tr>")
    return f"<w:tbl>{''.join(trs)}</w:tbl>"


def md_to_docx_bytes(md_text):
    body, table_buf = [], []
    for line in md_text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            continue  # docx 无围栏
        if stripped.startswith("|"):
            table_buf.append(line)
            continue
        if table_buf:
            body.append(_docx_table(table_buf))
            table_buf = []
        if stripped.startswith("## "):
            body.append(_docx_para(stripped[3:], heading=2))
        elif stripped.startswith("# "):
            body.append(_docx_para(stripped[2:], heading=1))
        elif stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4:
            body.append(_docx_para(stripped[2:-2], bold=True))
        else:
            body.append(_docx_para(line))
    if table_buf:
        body.append(_docx_table(table_buf))
    xml = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           f'<w:document xmlns:w="{_W}"><w:body>{"".join(body)}</w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


docx_bytes = md_to_docx_bytes(MD_TEXT)
c_docx = di.parse_script_doc(di.extract_to_text("show.docx", docx_bytes))
check("docx: 25 块", len(c_docx["shots"]) == 25)
check("docx: prompt 与 md 逐字等价（25/25）",
      [s["prompt"] for s in c_docx["shots"]] == [s["prompt"] for s in c["shots"]])
check("docx: 时长与 md 等价", [s["duration"] for s in c_docx["shots"]]
      == [s["duration"] for s in c["shots"]])
check("docx: 外壳七段等价", sorted(c_docx["shell"].keys()) == sorted(di.SHELL_KEYS)
      and c_docx["shell"]["summary"] == c["shell"]["summary"])
check("docx: 零诊断", c_docx["diagnostics"] == [])
check("docx: 表格行 25", len(c_docx["table"]) == 25)

# ── 3) txt / 编码回落 ────────────────────────────────────────────────────────
check("txt: 与 md 解析等价",
      di.parse_script_doc(di.extract_to_text("show.txt", MD_BYTES))["shots"] == c["shots"])
check("编码: utf-8 BOM",
      di.parse_script_doc(di.extract_to_text("show.md", b"\xef\xbb\xbf" + MD_BYTES))["shots"] == c["shots"])
check("编码: utf-16",
      di.parse_script_doc(di.extract_to_text("show.md", MD_TEXT.encode("utf-16")))["shots"] == c["shots"])
gbk_bytes = MD_TEXT.replace("–", "—").encode("gbk")  # GBK 无 en-dash，em-dash 可编码
c_gbk = di.parse_script_doc(di.extract_to_text("show.txt", gbk_bytes))
check("编码: gbk（em-dash 区间）25 块零错误",
      len(c_gbk["shots"]) == 25 and not c_gbk["has_errors"])
try:
    di.extract_to_text("show.pdf", MD_BYTES)
    check("格式: 不支持扩展名报错", False)
except ValueError:
    check("格式: 不支持扩展名报错", True)
try:
    di.extract_to_text("a.docx", b"not a zip")
    check("格式: 坏 docx 报错", False)
except ValueError:
    check("格式: 坏 docx 报错", True)

# ── 4) 诊断触发 ──────────────────────────────────────────────────────────────


def parse_mutated(**replacements):
    text_m = MD_TEXT
    for old, new in replacements.items():
        assert old in text_m, f"mutation anchor missing: {old!r}"
        text_m = text_m.replace(old, new)
    return di.parse_script_doc(text_m)


def codes(c_m):
    return [d["code"] for d in c_m["diagnostics"]]


c_m = parse_mutated(**{"分镜块 13 · 7 s": "分镜块 99 · 7 s"})
check("诊断: 块号不符 → count_mismatch error", "count_mismatch" in codes(c_m)
      and any(d["severity"] == "error" and d["code"] == "count_mismatch" for d in c_m["diagnostics"]))
check("诊断: 块号跳变 → block_numbering error", "block_numbering" in codes(c_m))

c_m = parse_mutated(**{"分镜块 2 · 7 s": "分镜块 2 · 7.5 s"})
check("诊断: 时长非整数秒", "duration_non_integer" in codes(c_m))
check("诊断: 时长与总表不符", "duration_table_mismatch" in codes(c_m))

c_m = parse_mutated(**{"**分镜块 5 · 7 s · 绝对 00:31.000–00:38.000**": "**分镜块 5 · 7 s · 绝对 00:32.000–00:38.000**"})
check("诊断: 区间断开", "range_gap" in codes(c_m))

c_m = parse_mutated(**{"[Shot 1] A front-on medium shot. <Subject 1> (S1) walks in from stage left": "[Shot 9] A front-on medium shot. <Subject 1> (S1) walks in from stage left"})
check("诊断: shot 编号不连续", "shot_numbering" in codes(c_m))

c_m = parse_mutated(**{"At 00:05.000, the shot cuts to a three-quarter medium close-up. He lifts his free hand palm-out":
                       "At 00:05.500, the shot cuts to a three-quarter medium close-up. He lifts his free hand palm-out"})
check("诊断: 切点非整秒", "cut_non_integer" in codes(c_m))

c_m = parse_mutated(**{"[Shot 2] At 00:05.000, the shot cuts to a three-quarter medium close-up. He lifts his free hand palm-out":
                       "[Shot 2] At 00:08.000, the shot cuts to a three-quarter medium close-up. He lifts his free hand palm-out"})
check("诊断: 切点不在块内", "cut_out_of_block" in codes(c_m))

c_m = parse_mutated(**{"分镜块 25 · 6 s · 绝对 02:37.000–02:43.000": "分镜块 25 · 9 s · 绝对 02:37.000–02:46.000",
                       "| 25 | 6 s | 02:37.000–02:43.000 |": "| 25 | 9 s | 02:37.000–02:46.000 |"})
check("诊断: 超 8s 是 warning 不是 error（末块不引发连锁 gap）",
      "duration_over_soft_max" in codes(c_m) and not c_m["has_errors"])

c_m = parse_mutated(**{"废柴兄弟老关：不会成功，也不会不开心": "废柴兄弟老关：不会成功，也不会不开心，而且永远不难过呀"})
check("诊断: 简介超 20 字 warning", "intro_length" in codes(c_m) and not c_m["has_errors"])

c_m = di.parse_script_doc(MD_TEXT.split("## 切块总表")[0] + "## 分镜块\n" + MD_TEXT.split("## 分镜块")[1])
check("诊断: 无总表 → warning 且不误报数量错", "no_table" in codes(c_m)
      and "count_mismatch" not in codes(c_m) and not c_m["has_errors"])

# ── 6) 节点 execute（队列纯 passthrough）────────────────────────────────────
ledger = json.dumps({"version": 1, "source": {"name": "a.md", "sha": "x"},
                     "target": {"matrix_id": 1, "composer_id": 2},
                     "row_count": 1, "baseline_shell": "外壳快照ABC",
                     "imported_at": "2026-11-21T00:00:00"})
out = gh_nodes.MiniMaxH3DocImportGH.execute(import_state=ledger)
check("execute: 外壳快照透传", out.args[0] == "外壳快照ABC")
check("execute: 绑定目标 id 透传", out.args[1] == "1")
out = gh_nodes.MiniMaxH3DocImportGH.execute(import_state="{bad json")
check("execute: 坏账本容错空串", out.args[0] == "" and out.args[1] == "")
out = gh_nodes.MiniMaxH3DocImportGH.execute(import_state="")
check("execute: 未导入空串", out.args[0] == "" and out.args[1] == "")
# 旧格式账本（主权时代遗留 baseline_rows/policy 字段）照常透传——字段宽容读取。
old_ledger = json.dumps({"version": 1, "source": {"name": "a.md", "sha": "x"},
                         "target": {"matrix_id": 9, "composer_id": None},
                         "baseline_rows": [{"prompt": "甲镜。", "duration": 5}],
                         "baseline_shell": "旧外壳", "policy": "user_first",
                         "imported_at": "2026-11-21T00:00:00"})
out = gh_nodes.MiniMaxH3DocImportGH.execute(import_state=old_ledger)
check("execute: 旧格式账本外壳/目标透传", out.args[0] == "旧外壳" and out.args[1] == "9")
# schema：import_policy 控件已退役（导入即结果，2026-11-23 用户定案）
_ins = {i.id for i in gh_nodes.MiniMaxH3DocImportGH.define_schema().inputs}
check("schema: import_policy 已退役、clear_refs 在位（默认清空）",
      "import_policy" not in _ins and "import_state" in _ins and "clear_refs" in _ins)
out = gh_nodes.MiniMaxH3DocImportGH.execute(import_state=ledger, clear_refs=False)
check("execute: clear_refs 参数透传不炸", out.args[0] == "外壳快照ABC")

# 绑定线 schema：DocImport 第二输出与 ShotMatrix 的 doc_bind 输入同型（可接线）。
_doc_outs = list(gh_nodes.MiniMaxH3DocImportGH.define_schema().outputs)
check("schema: DocImport 双输出、slot0 未动、slot1 绑定型",
      len(_doc_outs) == 2
      and _doc_outs[0].get_io_type() == "STRING" and _doc_outs[0].display_name == "Whole-film prompt"
      and _doc_outs[1].id == "doc_bind" and _doc_outs[1].get_io_type() == "LK_H3_DOC_BIND")
_mtx_ins = {i.id: i for i in gh_nodes.MiniMaxH3ShotMatrixGH.define_schema().inputs}
check("schema: ShotMatrix doc_bind 输入同型可选（跨节点可接线）",
      "doc_bind" in _mtx_ins
      and _mtx_ins["doc_bind"].get_io_type() == _doc_outs[1].get_io_type()
      and _mtx_ins["doc_bind"].optional is True)

# ── 7) 路由层（aiohttp TestClient 直连 handler，与 ComfyUI 注册同实现）───────
import asyncio
from aiohttp.test_utils import TestClient, TestServer
from aiohttp import web


async def _route_smoke():
    app = web.Application()
    app.router.add_post("/parse", di.doc_parse_handler)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        b64 = base64.b64encode(MD_BYTES).decode()
        resp = await client.post("/parse", json={"name": "show.md", "b64": b64})
        data = await resp.json()
        check("路由: parse md 25 块零诊断", data.get("ok") is True
              and len(data["canonical"]["shots"]) == 25
              and data["canonical"]["diagnostics"] == [])
        resp = await client.post("/parse", json={"name": "show.docx",
                                                 "b64": base64.b64encode(docx_bytes).decode()})
        data = await resp.json()
        check("路由: parse docx 等价", data.get("ok") is True
              and len(data["canonical"]["shots"]) == 25)
        resp = await client.post("/parse", json={"name": "show.pdf", "b64": b64})
        data = await resp.json()
        check("路由: 不支持格式 → ok:false + 文案", data.get("ok") is False
              and "Unsupported" in str(data.get("error")))
        resp = await client.post("/parse", json={"name": "a.md", "b64": "!!坏b64!!"})
        data = await resp.json()
        check("路由: 坏 base64 → ok:false", data.get("ok") is False)
        resp = await client.post("/parse", json={"name": "a.md", "b64": base64.b64encode(b"").decode()})
        data = await resp.json()
        check("路由: 空文件 → ok:false", data.get("ok") is False)
        resp = await client.post("/parse", data="not json")
        data = await resp.json()
        check("路由: 非 JSON 请求体 → ok:false", data.get("ok") is False)
    finally:
        await client.close()


asyncio.run(_route_smoke())

print("\n" + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
