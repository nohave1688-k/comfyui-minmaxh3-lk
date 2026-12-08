"""文档导入分镜（LKH3DocImport）后端：提取层 / 解析层 + 一条纯路由。

管线两层：

1. 提取层  格式 → 规范 MD 文本。md/txt 直读（BOM 嗅探(utf-16) → utf-8-sig →
   gbk → latin-1 逐级回落，与 _decode_bytes 实现同序）；docx 走 stdlib
   zipfile+ElementTree（零新增依赖），标题样式→``#``、整段加粗→``**..**``、
   表格→md 管道表。
2. 解析层  规范文本 → canonical JSON（纯函数）。锚点 = 粗体「分镜块 N」标题
   区间，不依赖 ``` 围栏（docx 没有围栏）；外壳取 `## 外壳` 七段缩进块。
   validate.py 的硬指标内置为解析期诊断：error 挡导入（烂文档绝不碰台面）、
   warning 放行高亮。严格 + 报告，不做猜测式修复。

导入语义（2026-11-23 用户定案：**导入即结果**）——文档为唯一权威：行数 =
文档块数，prompt/时长/外壳一律以文档为准；台面现有内容（含参考媒体/LoRA/
静音旗）随导入清除，安全装置 = 前端一句人话确认（行数变化/删除范围/资产
清除/换束提示）。原三态对账引擎（user_first/doc_first/add_only 主权判定）
按用户裁决整体退役——学习成本高于收益，节点未发布、无兼容包袱。

路由：POST /lk/minimax_h3/doc_import/parse（bytes→canonical，文件不落盘、
无路径注入面）+ GET /lk/minimax_h3/doc_import/template（台本范本下载，每
请求现读 examples/script_template.md）+ GET /lk/minimax_h3/doc_import/
skill（台本技能包 zip，每请求内存现建 examples/doc_skill/）。批量导入
设置（后续深度开发）= 换提取器 + 扩文档字段组。
"""
from __future__ import annotations

import base64
import io as _io
import json
import logging
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from urllib.parse import quote as _urlquote

# 单一事实源：全局时长界在 long_video（1..15，2026-11-22 收紧），本模块只
# 引用不定义——面板/后端/对账三方同尺。
from .long_video import DEFAULT_DURATION, MAX_DURATION, MIN_DURATION

# ── 常量 ─────────────────────────────────────────────────────────────────────

SHELL_KEYS = ("subject_definitions", "scene_and_lighting", "summary",
              "retention_analysis", "overall_soundscape", "non_diegetic_music",
              "image_quality")

#: 解析层时长诊断口径，单一事实源 = long_video 全局时长界（矩阵面板/后端
#: 执行/前端归一全部同源，2026-11-22 R1 深审修正：勿在此处重新定义数值）。
DUR_MIN, DUR_MAX, DUR_DEFAULT = MIN_DURATION, MAX_DURATION, DEFAULT_DURATION
#: 单块时长上限（格式性文档规范 = ≤8 s；超出是 warning 不是 error）。
BLOCK_DURATION_SOFT_MAX = 8

SUPPORTED_EXTS = (".md", ".markdown", ".txt", ".docx")

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
#: docx 主文档解压后上限（R1 深审：zip bomb 防护；合法文档 XML 远小于此）。
DOCX_XML_MAX_BYTES = 256 * 1024 * 1024
#: 路由请求体传输上限（base64 膨胀 ×4/3 后仍充裕；aiohttp 默认 100MB 的
#: client_max_size 之前先拦，避免 100MB 窗口内的单次内存/CPU 峰值）。
ROUTE_BODY_LIMIT = MAX_UPLOAD_BYTES * 2

# ── 提取层 ───────────────────────────────────────────────────────────────────


def _decode_bytes(data: bytes) -> str:
    """BOM 嗅探 → utf-8-sig → gbk → latin-1 逐级回落（latin-1 恒成功兜底）。

    utf-16 只认 BOM（R1 深审修复）：无 BOM 的盲解码对任意偶长字节流几乎
    恒「成功」，gbk 文档会静默变乱码而不是报错。
    """
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16")
    else:
        for enc in ("utf-8-sig", "gbk"):
            try:
                text = data.decode(enc)
                break
            except (UnicodeDecodeError, UnicodeError):
                continue
        else:
            text = data.decode("latin-1", errors="replace")
    # 行尾归一（CRLF/CR → LF）：Windows 记事本系文档的 \r 残留会破行级
    # 解析（秒表 ``$`` 锚、切点正则等按行匹配）——在解码边界一次清干净。
    return text.replace("\r\n", "\n").replace("\r", "\n")


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_para_text(p) -> str:
    return "".join(t.text or "" for t in p.iter(f"{_W}t"))


def _docx_para_is_bold(p) -> bool:
    """整段加粗判定：每个有文字的 run 都带 w:b（val 非 false）。"""
    saw_text = False
    for r in p.iter(f"{_W}r"):
        text = "".join(t.text or "" for t in r.iter(f"{_W}t"))
        if not text.strip():
            continue
        saw_text = True
        b = r.find(f"{_W}rPr/{_W}b")
        if b is None:
            return False
        val = b.get(f"{_W}val")
        if val is not None and str(val).strip().lower() in ("0", "false", "off"):
            return False
    return saw_text


def _docx_heading_level(p) -> int:
    """pStyle Heading1/heading 2 → 级别；非标题样式 → 0。"""
    ppr = p.find(f"{_W}pPr")
    if ppr is None:
        return 0
    style = ppr.find(f"{_W}pStyle")
    if style is None:
        return 0
    val = (style.get(f"{_W}val") or "").strip().lower()
    m = re.match(r"heading(\d+)", val) or re.match(r"(\d+)$", val)
    if not m:
        return 0
    try:
        level = int(m.group(1))
    except ValueError:
        return 0
    return level if 1 <= level <= 6 else 0


def _docx_table_lines(tbl) -> list[str]:
    rows = []
    for tr in tbl.findall(f"{_W}tr"):
        cells = []
        for tc in tr.findall(f"{_W}tc"):
            text = "".join(t.text or "" for t in tc.iter(f"{_W}t")).strip()
            cells.append(text.replace("|", "\\|"))
        rows.append("| " + " | ".join(cells) + " |")
        if len(rows) == 1:
            rows.append("|" + "---|" * len(cells))
    return rows


def _docx_to_text(data: bytes) -> str:
    """docx → 规范 MD 文本：段落保序，标题→#、整段加粗→**..**、表格→管道表。

    代码围栏在 docx 里不存在——解析层锚点本就不依赖围栏，粗体「分镜块 N」
    标题即锚。
    """
    try:
        with zipfile.ZipFile(_io.BytesIO(data)) as zf:
            # zip bomb 防护（R1 深审）：先查解压后尺寸再读入——8MB 压缩包
            # 解压出 GB 级 XML 的恶意构造在此拒收，不进内存。
            info = zf.getinfo("word/document.xml")
            if info.file_size > DOCX_XML_MAX_BYTES:
                raise ValueError(
                    f"The docx main document decompresses to {info.file_size // 1024 // 1024}MB, "
                    f"over the {DOCX_XML_MAX_BYTES // 1024 // 1024}MB limit — suspected zip bomb; rejected")
            xml_bytes = zf.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError(f"Not a valid .docx file ({exc}); make sure it was saved as docx from Word") from exc
    # 实体展开防护（billion laughs）：stdlib ET 不禁 DTD——含自定义实体的
    # docx 不是 Word 正常产物，直接拒收（合法文档零误伤）。
    if b"<!ENTITY" in xml_bytes:
        raise ValueError("The docx contains custom entity declarations (not a normal Word artifact) — rejected")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"docx document structure corrupted ({exc})") from exc
    body = root.find(f"{_W}body")
    if body is None:
        raise ValueError("docx is missing the document body (word/document.xml has no body)")
    out: list[str] = []
    for child in body:
        if child.tag == f"{_W}p":
            text = _docx_para_text(child)
            level = _docx_heading_level(child)
            if level:
                out.append("#" * level + " " + text)
            elif text.strip() and _docx_para_is_bold(child):
                out.append("**" + text.strip() + "**")
            else:
                # 空段落=源文档一个空行：原样追加一次即可（曾对空段落双追
                # 加 ""——docx 提取文本每个空行变两个，破 docx≡md 逐字合同，
                # tests/test_doc_import.py 的等价检查抓获）。
                out.append(text)
        elif child.tag == f"{_W}tbl":
            out.extend(_docx_table_lines(child))
            out.append("")
    return "\n".join(out)


def extract_to_text(filename: str, data: bytes) -> str:
    """提取层入口：文件名分派 → 规范 MD 文本。不支持格式显式报错（不猜）。"""
    name = str(filename or "").lower()
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    if f".{ext}" not in SUPPORTED_EXTS:
        raise ValueError(
            "Unsupported document format ." + (ext or "(no extension)")
            + "; v1 supports " + ", ".join(SUPPORTED_EXTS))
    if ext == "docx":
        return _docx_to_text(data)
    return _decode_bytes(data)


# ── 解析层 ───────────────────────────────────────────────────────────────────

_BLOCK_HEAD_RE = re.compile(
    r"^\s*\*{0,2}\s*分镜块\s*(\d+)\s*[·•・]\s*([0-9]+(?:\.[0-9]+)?)\s*s\s*"
    r"(?:[·•・]\s*绝对\s*([0-9][0-9:.]*)\s*[–—~-]\s*([0-9][0-9:.]*)\s*)?\*{0,2}\s*$",
    re.IGNORECASE)
_TS_RE = re.compile(r"^(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?$")
_SHOT_LINE_RE = re.compile(r"^\s*\[Shot\s*(\d+)\]", re.IGNORECASE)
_CUT_RE = re.compile(r"\bAt\s+(\d{1,2}):(\d{2})\.(\d+)")
_FENCE_RE = re.compile(r"^\s*```")
_SHELL_KEY_RE = re.compile(
    r"^(" + "|".join(SHELL_KEYS) + r")\s*:\s*(.*)$", re.IGNORECASE)


def _parse_ts(text: str):
    """MM:SS.mmm → 秒（float）；解析失败 → None。"""
    m = _TS_RE.match(str(text).strip())
    if not m:
        return None
    seconds = int(m.group(1)) * 60 + int(m.group(2))
    if m.group(3):
        seconds += int(m.group(3).ljust(3, "0")) / 1000.0
    return seconds


def _strip_fences(lines) -> list[str]:
    return [line for line in lines if not _FENCE_RE.match(line)]


def _split_range(text: str):
    """绝对区间 cell「00:00.000–00:08.000」→ (start, end)；失败 → (None, None)。"""
    parts = re.split(r"\s*[–—~-]\s*", str(text).strip())
    if len(parts) != 2:
        return None, None
    return _parse_ts(parts[0]), _parse_ts(parts[1])


def _diagnose(diagnostics, severity, code, message, block=None):
    diagnostics.append({"severity": severity, "code": code,
                        "message": message, "block": block})


def _parse_table(lines):
    """切块总表 → [{block, duration, start, end, shot_count, cuts}]（容错）。

    只收块号可解析的行（表行无法定位块号时跳过——交叉校验以可定位为准）。
    """
    cell_rows = []
    for line in _strip_fences(lines):
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", s.strip("|"))]
        if cells and all(re.fullmatch(r":?-{2,}:?", c or "---") for c in cells):
            continue  # 分隔行
        cell_rows.append(cells)
    if len(cell_rows) < 2:
        return []
    header = [h.lower() for h in cell_rows[0]]

    def _col(*keys):
        for i, h in enumerate(header):
            if any(h.startswith(k) for k in keys):
                return i
        return None

    c_block, c_dur = _col("块"), _col("时长")
    c_range, c_shot, c_cuts = _col("绝对区间", "区间"), _col("shot", "镜数"), _col("内容切点", "切点")
    entries = []
    for cells in cell_rows[1:]:
        if not any(cells):
            continue
        entry = {"block": None, "duration": None, "start": None, "end": None,
                 "shot_count": None, "cuts": ""}
        try:
            if c_block is not None and c_block < len(cells):
                m = re.search(r"\d+", cells[c_block])
                if m:
                    entry["block"] = int(m.group(0))
            if c_dur is not None and c_dur < len(cells):
                m = re.search(r"[\d.]+", cells[c_dur])
                if m:
                    entry["duration"] = float(m.group(0))
            if c_range is not None and c_range < len(cells):
                entry["start"], entry["end"] = _split_range(cells[c_range])
            if c_shot is not None and c_shot < len(cells):
                m = re.search(r"\d+", cells[c_shot])
                if m:
                    entry["shot_count"] = int(m.group(0))
            if c_cuts is not None and c_cuts < len(cells):
                entry["cuts"] = cells[c_cuts]
        except (ValueError, IndexError):
            pass
        if entry["block"] is not None:
            entries.append(entry)
    return entries


def parse_script_doc(text: str) -> dict:
    """解析层入口：规范 MD 文本 → canonical JSON（含诊断）。纯函数。"""
    diagnostics: list[dict] = []
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    lines = text.split("\n")

    title = next((line[2:].strip() for line in lines if line.startswith("# ")), "")

    # ## 切节（首个 ## 之前的内容不进节——外壳/表/块的锚都在 ## 之下）
    sections: dict[str, list[str]] = {}
    order: list[str] = []
    current = None
    for line in lines:
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            current = m.group(1).strip()
            sections.setdefault(current, [])
            order.append(current)
            continue
        if current is not None:
            sections[current].append(line)

    def _find(*keys):
        for name in order:
            if any(key in name for key in keys):
                return sections[name]
        return None

    # 节目简介
    intro_lines = _find("节目简介") or []
    intro = next((l.strip() for l in intro_lines if l.strip()), "")
    if intro and len(intro) > 20:
        _diagnose(diagnostics, "warning", "intro_length",
                  f"Film intro is {len(intro)} chars (spec: <=20)")

    # 外壳 → 七段 + shell_text（围栏剥掉、内容逐字——film_prompt 原文）
    shell_lines = _find("外壳")
    shell_body = _strip_fences(shell_lines) if shell_lines is not None else []
    shell_text = "\n".join(shell_body).strip()
    shell: dict[str, str] = {}
    cur_key = None
    for line in shell_body:
        m = _SHELL_KEY_RE.match(line)
        if m:
            cur_key = m.group(1).lower()
            shell[cur_key] = [m.group(2)] if m.group(2).strip() else []
            continue
        if cur_key:
            shell[cur_key].append(line)
    shell = {k: "\n".join(v).strip() for k, v in shell.items()}
    if shell_lines is None:
        _diagnose(diagnostics, "warning", "shell_missing", "Shell section '## 外壳' not found")
    else:
        missing = [k for k in SHELL_KEYS if k.lower() not in {x.lower() for x in shell}]
        if missing:
            _diagnose(diagnostics, "warning", "shell_missing_keys",
                      "Shell missing fields: " + ", ".join(missing))
    if not shell_text:
        _diagnose(diagnostics, "warning", "shell_empty", "Shell is empty (film_prompt will stay empty)")

    # 切块总表
    table = _parse_table(_find("切块总表", "总表") or [])
    table_by_block = {t["block"]: t for t in table if t.get("block") is not None}

    # 分镜块：粗体「分镜块 N」标题即锚，标题后到下一标题为 prompt 原文
    block_lines = _find("分镜块")
    if block_lines is None:
        _diagnose(diagnostics, "error", "no_blocks", "Shot-block section '## 分镜块' not found")
        block_lines = []
    shots: list[dict] = []
    cur = None
    for line in block_lines:
        m = _BLOCK_HEAD_RE.match(line)
        if m:
            if cur is not None:
                shots.append(cur)
            start = _parse_ts(m.group(3)) if m.group(3) else None
            end = _parse_ts(m.group(4)) if m.group(4) else None
            cur = {"index": int(m.group(1)), "duration": float(m.group(2)),
                   "start": start, "end": end, "shot_count": None,
                   "prompt_lines": []}
            continue
        if cur is not None:
            cur["prompt_lines"].append(line)
    if cur is not None:
        shots.append(cur)

    canonical_shots: list[dict] = []
    for shot in shots:
        index = shot["index"]
        prompt = "\n".join(_strip_fences(shot["prompt_lines"])).strip()
        duration = shot["duration"]
        trow = table_by_block.get(index)
        if not prompt:
            _diagnose(diagnostics, "error", "empty_prompt", f"Shot block {index} is empty", index)
            continue
        if abs(duration - round(duration)) > 1e-9:
            _diagnose(diagnostics, "error", "duration_non_integer",
                      f"Shot block {index} duration {duration:g}s is not whole seconds", index)
        dur_i = int(round(duration))
        if dur_i > DUR_MAX:
            _diagnose(diagnostics, "error", "duration_out_of_range",
                      f"Shot block {index} duration {dur_i}s exceeds the representable cap {DUR_MAX}s "
                      f"(the matrix panel cannot express it — error-level import block; use <= {DUR_MAX}s)", index)
        elif dur_i < DUR_MIN:
            _diagnose(diagnostics, "error", "duration_out_of_range",
                      f"Shot block {index} duration {dur_i}s is below the floor {DUR_MIN}s "
                      f"(error-level import block; use >= {DUR_MIN}s)", index)
        elif dur_i > BLOCK_DURATION_SOFT_MAX:
            _diagnose(diagnostics, "warning", "duration_over_soft_max",
                      f"Shot block {index} duration {dur_i}s exceeds the spec cap {BLOCK_DURATION_SOFT_MAX}s (import proceeds; the duration applies as-is)", index)
        if trow is not None:
            if trow.get("duration") is not None and abs(trow["duration"] - duration) > 1e-9:
                _diagnose(diagnostics, "error", "duration_table_mismatch",
                          f"Shot block {index} duration differs from the table ({duration:g}s vs {trow['duration']:g}s)", index)
            if shot["start"] is None and trow.get("start") is not None:
                shot["start"], shot["end"] = trow["start"], trow["end"]
            elif shot["start"] is not None and trow.get("start") is not None \
                    and (abs(shot["start"] - trow["start"]) > 1e-6
                         or abs((shot["end"] or 0) - (trow["end"] or 0)) > 1e-6):
                _diagnose(diagnostics, "error", "range_table_mismatch",
                          f"Shot block {index} absolute range differs from the table", index)
        # [Shot N] 结构校验
        shot_numbers = [int(m.group(1)) for line2 in prompt.split("\n")
                        if (m := _SHOT_LINE_RE.match(line2))]
        if not shot_numbers:
            _diagnose(diagnostics, "error", "no_shot_marker",
                      f"Shot block {index} has no [Shot N] lines", index)
        elif shot_numbers != list(range(1, len(shot_numbers) + 1)):
            _diagnose(diagnostics, "error", "shot_numbering",
                      f"Shot block {index} shot numbering is not contiguous: {shot_numbers}", index)
        if len(shot_numbers) > 2:
            _diagnose(diagnostics, "warning", "shot_count_over",
                      f"Shot block {index} has {len(shot_numbers)} shots (spec: 1-2)", index)
        if trow is not None and trow.get("shot_count") is not None \
                and shot_numbers and trow["shot_count"] != len(shot_numbers):
            _diagnose(diagnostics, "error", "shot_count_table_mismatch",
                      f"Shot block {index} shot count differs from the table "
                      f"({len(shot_numbers)} vs {trow['shot_count']})", index)
        for m in _CUT_RE.finditer(prompt):
            seconds = int(m.group(1)) * 60 + int(m.group(2))
            ms = int(m.group(3).ljust(3, "0"))
            if ms != 0:
                _diagnose(diagnostics, "error", "cut_non_integer",
                          f"Shot block {index} cut {m.group(0)} is not whole seconds", index)
            elif seconds >= dur_i:
                _diagnose(diagnostics, "error", "cut_out_of_block",
                          f"Shot block {index} cut {m.group(0)} is outside the block (duration {dur_i}s)", index)
        canonical_shots.append({
            "index": index, "duration": dur_i,
            "start": shot["start"], "end": shot["end"],
            "shot_count": len(shot_numbers) or None,
            "prompt": prompt,
        })

    # 表 ↔ 块 数量交叉校验 + 绝对区间连续性
    if table:
        tblocks = {t["block"] for t in table if t.get("block") is not None}
        bblocks = {s["index"] for s in canonical_shots}
        if tblocks != bblocks:
            _diagnose(diagnostics, "error", "count_mismatch",
                      f"Table has {len(tblocks)} blocks vs {len(bblocks)} shot blocks "
                      f"(table-only: {sorted(tblocks - bblocks)}; blocks-only: {sorted(bblocks - tblocks)})")
    else:
        _diagnose(diagnostics, "warning", "no_table", "Table section '## 切块总表' not found (cross-checks skipped)")
    ranges = [(s["index"], s["start"], s["end"]) for s in canonical_shots]
    if any(start is not None for _, start, _ in ranges):
        prev_end = None
        for index, start, end in ranges:
            if start is None:
                continue
            if prev_end is not None and abs(start - prev_end) > 1e-3:
                _diagnose(diagnostics, "error", "range_gap",
                          f"Shot block {index} range gap (previous block ends at {_fmt_ts(prev_end)}, "
                          f"this one starts at {_fmt_ts(start)})", index)
            prev_end = end if end is not None else prev_end
        first = next(((s, e) for _, s, e in ranges if s is not None), None)
        if first and abs(first[0]) > 1e-6:
            _diagnose(diagnostics, "warning", "range_not_from_zero",
                      f"First block starts at {_fmt_ts(first[0])}, not zero")
        total = sum(s["duration"] for s in canonical_shots)
        last_end = next((e for _, _, e in reversed(ranges) if e is not None), None)
        if last_end is not None and abs(last_end - total) > 1e-3:
            _diagnose(diagnostics, "error", "range_total_mismatch",
                      f"Last block ends at {_fmt_ts(last_end)}, which does not match the total duration {total:g}s")

    shots_sorted = sorted(canonical_shots, key=lambda s: s["index"])
    if not shots_sorted:
        _diagnose(diagnostics, "error", "no_blocks_parsed", "No shot blocks parsed")
    else:
        # 块号连续性（validate.py 硬指标：编号从 1 起、连续）
        indices = sorted(s["index"] for s in canonical_shots)
        if indices != list(range(1, len(indices) + 1)):
            _diagnose(diagnostics, "error", "block_numbering",
                      f"Shot block numbering is not contiguous: {indices[:10]}{'…' if len(indices) > 10 else ''}")
    if not title:
        _diagnose(diagnostics, "warning", "no_title", "No level-1 heading found")

    return {
        "title": title,
        "intro": intro,
        "shell": shell,
        "shell_text": shell_text,
        "shots": shots_sorted,
        "table": [t for t in table if isinstance(t, dict)],
        "diagnostics": diagnostics,
        "has_errors": any(d["severity"] == "error" for d in diagnostics),
    }


def _fmt_ts(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    return f"{total_ms // 60000:02d}:{(total_ms // 1000) % 60:02d}.{total_ms % 1000:03d}"


# ── 路由 ─────────────────────────────────────────────────────────────────────
# handler 提为模块级：ComfyUI 注册与 aiohttp TestClient（测试）共用同一实现。


async def doc_parse_handler(request):
    """POST /lk/minimax_h3/doc_import/parse — {name, b64} → canonical。

    恒 200，成败看 ok 字段（面板同款约定）。文件不落盘、无路径注入面。
    """
    from aiohttp import web
    # 传输上限先拦（R1 深审：8MB 业务检查在 base64 解码之后=检查时机偏晚，
    # aiohttp 默认 100MB 的 client_max_size 窗口内可先吃 100MB）。
    _cl = request.content_length
    if _cl is not None and _cl > ROUTE_BODY_LIMIT:
        return web.json_response({"ok": False, "error": "Request body exceeds the transfer limit"}, status=200)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Request body is not JSON"}, status=200)
    name = str((body or {}).get("name") or "")
    b64 = str((body or {}).get("b64") or "")
    try:
        data = base64.b64decode(b64, validate=True)
    except Exception:
        return web.json_response({"ok": False, "error": "base64 decode failed"}, status=200)
    if len(data) > MAX_UPLOAD_BYTES:
        return web.json_response(
            {"ok": False, "error": f"Document exceeds the {MAX_UPLOAD_BYTES // 1024 // 1024}MB limit"}, status=200)
    if not data:
        return web.json_response({"ok": False, "error": "Empty file"}, status=200)
    try:
        text = extract_to_text(name, data)
        canonical = parse_script_doc(text)
    except ValueError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=200)
    except Exception as exc:  # 解析层永不炸面板：全异常转诊断文案
        logging.warning("[LKH3] doc import: parse error %r", exc)
        return web.json_response({"ok": False, "error": f"Parse failed: {exc}"}, status=200)
    logging.info("[LKH3] doc import: parsed %s (%d blocks, %d diagnostics)",
                 name, len(canonical.get("shots") or []), len(canonical["diagnostics"]))
    return web.json_response({"ok": True, "canonical": canonical})


# ── 台本范本（2026-12-02 定案：最小规范，不含总表/绝对区间——二者是输入
# 侧自检网，管线只消费 prompt/时长/外壳）────────────────────────────────────
#: 范本文件相对本模块的位置（包根 examples/ 下）。本身就是一份零 error 可
#: 直接导入的文档：「范本说明」节被解析器静默忽略（_find 只按节名取节），
#: round-trip 守卫 = tests/test_doc_template.py。
TEMPLATE_REL_PATH = os.path.join("..", "examples", "script_template.md")
#: 浏览器另存名（ASCII 基线；filename* RFC 5987 兜底非 ASCII 安全）。
TEMPLATE_DOWNLOAD_NAME = "LK3_script_template.md"


def _template_path() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), TEMPLATE_REL_PATH))


async def doc_template_handler(request):
    """GET /lk/minimax_h3/doc_import/template — 范本原文（附件下载）。

    每请求现读：改范本文件不需重启。文件缺失 → 404 文案（不猜不生成）。
    """
    from aiohttp import web
    path = _template_path()
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        # 直接 open 吃 OSError（isfile+open 两步间被删的 TOCTOU 窗口也归 404，
        # 不落 aiohttp 500）。
        return web.json_response(
            {"ok": False, "error": "Template file missing (" + TEMPLATE_DOWNLOAD_NAME + ")"}, status=404)
    return web.Response(
        body=data,
        content_type="text/markdown",
        charset="utf-8",
        headers={"Content-Disposition":
                 "attachment; filename=\"script_template.md\"; filename*=UTF-8''"
                 + _urlquote(TEMPLATE_DOWNLOAD_NAME, safe="")},
    )


# ── 台本 skill 包（2026-12-02 二期：examples/doc_skill/ → 面板「技能包」下载）─
#: skill 源目录相对本模块位置。SKILL.md 是包体指令，范本.md 必须与
#: script_template.md 逐字节同步（tests/test_doc_skill.py 守卫）。
SKILL_REL_PATH = os.path.join("..", "examples", "doc_skill")
SKILL_FILES = ("SKILL.md", "template.md")
#: zip 内顶层目录（skill 平台导入按目录识别）。
SKILL_TOP_DIR = "lk3-script-doc"
SKILL_DOWNLOAD_NAME = "lk3-script-doc.zip"


def _skill_dir() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), SKILL_REL_PATH))


def build_skill_zip_bytes() -> bytes:
    """doc_skill 源目录 → zip 字节。**内存现建**——下载路由与手工打包共用
    这一实现，产物恒与源同步（不存在陈旧 zip 产物）。缺源抛 OSError。"""
    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in SKILL_FILES:
            zf.write(os.path.join(_skill_dir(), name), SKILL_TOP_DIR + "/" + name)
    return buf.getvalue()


async def doc_skill_handler(request):
    """GET /lk/minimax_h3/doc_import/skill — skill 包 zip（附件下载）。

    每请求现建（见 build_skill_zip_bytes）；源缺失 → 404 文案。
    """
    from aiohttp import web
    try:
        data = build_skill_zip_bytes()
    except OSError as exc:
        return web.json_response(
            {"ok": False, "error": "Skill package build failed (source missing?): " + str(exc)}, status=404)
    return web.Response(
        body=data,
        content_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=\"" + SKILL_DOWNLOAD_NAME + "\""},
    )


def register_doc_import_routes() -> None:
    """向 ComfyUI 注册解析/范本/skill 路由。失败静默——面板会拿到 404 并提示。"""
    try:
        from server import PromptServer

        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return
        routes = instance.routes
        routes.post("/lk/minimax_h3/doc_import/parse")(doc_parse_handler)
        routes.get("/lk/minimax_h3/doc_import/template")(doc_template_handler)
        routes.get("/lk/minimax_h3/doc_import/skill")(doc_skill_handler)
    except Exception:
        # API-only / CLI contexts：面板会拿到 404 并提示。
        pass
