"""Render one saved research snapshot without network or filesystem lookups."""

import csv
import html
import re
from io import BytesIO, StringIO
from urllib.parse import urlsplit

from .documents import PDF_LOCK

FACETS = {"method": "方法", "dataset": "数据集", "result": "结果", "limitation": "局限", "conclusion": "结论"}
ACCESS = {"abstract": "仅摘要", "metadata": "仅元数据", "fulltext": "全文"}
STATUS = {"supported": "原文支持", "insufficient": "证据不足", "conflict": "潜在冲突", "unchecked": "未核验"}
SOURCES = {"doi.org", "arxiv.org", "aclanthology.org", "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov"}


def clean(value):
    return re.sub(r"[\x00-\x08\x0b-\x1f\ud800-\udfff\ufffe\uffff]", "", str(value))


def source_url(paper):
    value = paper.get("url") or ""
    try:
        parsed = urlsplit(value)
        if parsed.scheme == "https" and parsed.netloc in SOURCES and not re.search(r"[\s\\<>]", value):
            return value
    except ValueError:
        pass
    return ""


def identity(row):
    return f"{row['id']}  v{row.get('version', 1)}"


def refs(point):
    return point.get("evidence_ids") or ([point["evidence_id"]] if point.get("evidence_id") else [])


def location(e):
    return f"第 {e['page']} 页" if e.get("page") else "摘要"


def blocks(project):
    papers = {p["id"]: p for p in project.get("papers", [])}
    claims = {c["id"]: c for c in project.get("claims", [])}
    evidence = {e["id"]: e for e in project.get("evidence", [])}
    names = {key: f"P{i}" for i, key in enumerate(papers, 1)}
    labels = {}

    def cite(eid):
        if not eid:
            return "—"
        if eid not in evidence:
            return "引用缺失 " + eid
        return labels.setdefault(eid, f"E{len(labels) + 1}")

    yield "h1", project.get("title") or project["topic"]
    if project.get("title") and project["title"] != project["topic"]:
        yield "p", project["topic"]
    version = project.get("settings", {}).get("composer") or ("2.6" if project.get("accuracy26") else "2.5")
    yield "note", f"PaperLens Agent {version}   项目 {project.get('id', '')}   运行 {project.get('run_id', '')}"
    enhanced = project.get("strong", {}).get("status") == "ready"
    if enhanced:
        yield "note", project["strong"]["model"] + " · " + project["strong"]["info"]
    if project.get("synthesis") and not enhanced:
        yield "p", project["synthesis"]
    if project.get("insights"):
        yield "h2", "跨文献综合与核验"
        if any(item["origin"] == "model" for item in project["insights"]):
            yield "note", "自动核验可能漏掉归因和条件错误。请逐篇核对研究对象、实验条件和结论。"
        matrix = project.get("matrix", {})
        first = [] if enhanced else matrix.get("leads", [])
        headings = {d["id"]: d["label"] for d in matrix.get("dimensions", [])}
        if first:
            yield "h3", "直接对照 · " + headings[matrix["lead_dimension"]]
        for index, item in enumerate(sorted(project["insights"], key=lambda i: i["id"] not in first)):
            if first and index == len(first):
                yield "h3", "补充依据与未解决的问题"
            labels_for_item = [cite(eid) for eid in refs(item)]
            label = {
                "model": "模型归纳",
                "calculation": "表格复算",
                "extract": "原文摘录",
                "gap": "补证请求",
            }[item["origin"]]
            if item.get("edited"):
                label = "人工修订"
            elif item.get("kind") == "measurement":
                label = "原表数值"
            verdict = STATUS[item["status"]]
            if item.get("verification_status") == "PARTIALLY_SUPPORTED":
                verdict = "部分有据，未纳入结论"
            if item["status"] == "supported":
                verdict = {
                    "extract": "引文已核对",
                    "model": "自动核验通过",
                    "calculation": "原表复算通过",
                }.get(item["origin"], verdict)
            yield "h3", item["title"] + " · " + label + " · " + verdict
            yield "p", item["text"] + " " + " ".join(f"[{eid}]" for eid in labels_for_item)
            if item["origin"] == "model" and re.search(r"\bPaper [A-Z]\b", item["text"]):
                ordered = dict.fromkeys(evidence.get(eid, {}).get("paper_id") for eid in refs(item))
                yield (
                    "note",
                    " · ".join(
                        f"Paper {chr(65 + i)} → {names.get(pid, '未知来源')} {papers.get(pid, {}).get('title', '')}"
                        for i, pid in enumerate(ordered)
                    ),
                )
            yield "note", item["reason"] + " · " + item["scope"] + " · " + identity(item)
    if matrix := project.get("matrix"):
        yield "h2", "证据矩阵 · " + identity(matrix)
        dims = {d["id"]: d["label"] for d in matrix["dimensions"]}
        for cell in matrix["cells"]:
            where = names.get(cell["paper_id"], "来源已变更")
            state = {"extract": "原句定位", **STATUS}.get(cell["status"], "待核验")
            links = " ".join(f"[{cite(v)}]" for v in cell["evidence_ids"])
            yield "p", f"{where} · {dims[cell['dimension']]} · {state} {links}"
    if project.get("warnings"):
        yield "h2", "检索与核验限制"
        for warning in dict.fromkeys(project["warnings"]):
            yield "p", warning

    for section in project.get("sections", []):
        yield "h2", section["title"]
        yield "note", "章节 " + identity(section)
        for cid in section["claim_ids"]:
            if cid not in claims:
                yield "p", f"缺少结论 {cid}"
                continue
            row = claims[cid]
            cited = [cite(i) for i in refs(row)]
            status = STATUS.get(row.get("status"), "未核验")
            if not cited or any(i not in evidence for i in refs(row)):
                status = "证据不足"
            label = f"{row['facet']}，{status}" if row.get("facet") else status
            yield "p", f"【{label}】{row['text']}  " + " ".join(f"[{ref}]" for ref in cited)
            yield "note", f"{row.get('reason', '')}  结论 {identity(row)}"

    if project.get("comparison"):
        yield "h2", "各研究的对照证据"
        yield "p", "表中编号指向下方的原文证据。空缺表示当前检索结果没有对应引文。"
        table = [["文献", *FACETS.values()]]
        for item in project["comparison"]:
            table.append([names.get(item["paper_id"], "缺失"), *(cite(item.get(k)) for k in FACETS)])
        yield "table", table

    for chart in project.get("charts", []):
        yield "h2", chart["title"]
        rows = [["项目", f"数值（{chart['unit']}）", "证据"]]
        for point in chart["values"]:
            ids = refs(point)
            valid = ids and all(i in evidence for i in ids)
            rows.append(
                [point["label"], str(point["value"]) if valid else "缺少出处", " ".join(cite(i) for i in ids)]
            )
        yield "table", rows
        yield "note", "图表数据 " + identity(chart)

    if papers:
        yield "h2", "文献与访问范围"
        for pid, p in papers.items():
            access = ACCESS.get(p.get("access"), "范围未知")
            yield "p", f"{names[pid]}   {p['title']}  {p.get('year', '')}"
            if p.get("authors"):
                yield "note", ", ".join(p["authors"])
            yield "note", f"{p.get('source', '')}  {access}  {identity(p)}  {p.get('license', '')}"
            if url := source_url(p):
                yield "link", url

    if labels:
        yield "h2", "引用原文与定位"
        for eid, label in labels.items():
            e = evidence[eid]
            source = names.get(e["paper_id"], "文献缺失")
            yield "h3", f"{label}   {source}  {location(e)}"
            yield "quote", e["text"]
            box = " ".join(f"{float(x):.4f}" for x in e.get("bbox", []))
            yield "note", "证据 " + identity(e) + ("   归一化坐标 " + box if box else "")


def markdown(project):
    # Escape input punctuation before surrounding it with our own formatting.
    def esc(value):
        text = html.escape(" ".join(clean(value).split()), quote=False)
        return re.sub(r"([\\\x60*_\[\]{}()#+!|~$])", r"\\\1", text)

    out = []
    for kind, value in blocks(project):
        if kind == "table":
            lines = ["| " + " | ".join(esc(s) for s in row) + " |" for row in value]
            lines.insert(1, "|" + "---|" * len(value[0]))
            out.append("\n".join(lines))
        elif kind == "link":
            out.append(f"<{value}>")
        else:
            prefix = {"h1": "# ", "h2": "## ", "h3": "### ", "quote": "> "}.get(kind, "")
            out.append(prefix + esc(value))
    return ("\n\n".join(out) + "\n").encode()


def csv_bytes(project):
    # Long-form rows keep section, citation and chart joins lossless.
    stream = StringIO(newline="")
    fields = [
        "project_id",
        "run_id",
        "type",
        "origin",
        "edited",
        "nli",
        "locator",
        "scope",
        "id",
        "version",
        "paper_id",
        "text",
        "status",
        "reason",
        "claim_ids",
        "evidence_ids",
        "facet",
        "kind",
        "page",
        "bbox",
        "score",
        "source",
        "year",
        "url",
        "access",
        *FACETS,
        "label",
        "unit",
        "value",
    ]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()

    def safe(v):
        if isinstance(v, (float, int)):
            return v
        text = clean(v)
        if re.match(r"^[\s\ufeff]*[=+\-@＝＋－＠]", text) or text.startswith(("\t", "\n")):
            return "'" + text
        return text

    def add(kind, row, **more):
        base = {"project_id": project.get("id", ""), "run_id": project.get("run_id", ""), "type": kind}
        values = {k: v for k, v in row.items() if k in fields and k not in base}
        writer.writerow({k: safe(v) for k, v in (base | values | more).items()})

    add("topic", {}, text=project["topic"])
    add("synthesis", {}, text=project.get("synthesis", ""))
    for row in project.get("warnings", []):
        add("warning", {}, text=row)
    for row in project.get("papers", []):
        add("paper", row, text=row["title"], url=source_url(row))
    for row in project.get("sections", []):
        add("section", row, text=row["title"], claim_ids=" ".join(row["claim_ids"]))
    for row in project.get("insights", []):
        add("insight", row, evidence_ids=" ".join(refs(row)), facet=row["title"])
    if matrix := project.get("matrix"):
        labels = {d["id"]: d["label"] for d in matrix["dimensions"]}
        add(
            "matrix",
            matrix,
            text=matrix["assessment"],
            facet=matrix["lead_dimension"],
            claim_ids=" ".join(matrix["leads"]),
        )
        for cell in matrix["cells"]:
            add(
                "cell",
                cell,
                facet=cell["dimension"],
                label=labels[cell["dimension"]],
                claim_ids=" ".join(cell["claim_ids"]),
                evidence_ids=" ".join(cell["evidence_ids"]),
            )
    for row in project.get("claims", []):
        add("claim", row, evidence_ids=" ".join(refs(row)))
    for row in project.get("evidence", []):
        add("evidence", row)
    for row in project.get("comparison", []):
        add("comparison", row)
    for chart in project.get("charts", []):
        for point in chart["values"]:
            add(
                "chart",
                chart,
                text=chart["title"],
                label=point["label"],
                value=point["value"],
                evidence_ids=" ".join(refs(point)),
            )
    return stream.getvalue().encode("utf-8-sig")


def word(project):
    from docx import Document
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Inches(1)
    footer = section.footer.paragraphs[0]
    footer.alignment = 1
    page_no = OxmlElement("w:fldSimple")
    page_no.set(qn("w:instr"), "PAGE")
    footer._p.append(page_no)
    styles = {"h1": "Title", "h2": "Heading 1", "h3": "Heading 2", "note": "Caption"}
    for name, size in [("Normal", 12), ("Title", 18), ("Heading 1", 15), ("Heading 2", 13), ("Caption", 10)]:
        style = doc.styles[name]
        style.font.name, style.font.size = "Times New Roman", Pt(size)
        style.font.color.rgb = RGBColor.from_string("415471" if name == "Caption" else "161E2C")
        style.font.italic = False
        fonts = style.element.rPr.rFonts
        for attr in list(fonts.attrib):
            if "theme" in attr.lower():
                del fonts.attrib[attr]
        fonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.1
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    for kind, data in blocks(project):
        if kind == "table":
            table = doc.add_table(rows=0, cols=len(data[0]))
            table.style = "Light Shading Accent 1"
            if len(data[0]) == 3:
                table.autofit = False
                for col, width in zip(table.columns, [3.65, 1.15, 1.7]):
                    col.width = Inches(width)
            for i, values in enumerate(data):
                row = table.add_row()
                if not i:
                    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                for cell, value in zip(row.cells, values):
                    par = cell.paragraphs[0]
                    par.paragraph_format.keep_with_next = not i
                    par.add_run(clean(value)).font.size = Pt(10)
                    par.paragraph_format.space_before = par.paragraph_format.space_after = Pt(3)
        elif kind == "link":
            par = doc.add_paragraph()
            link = OxmlElement("w:hyperlink")
            link.set(qn("r:id"), par.part.relate_to(data, RT.HYPERLINK, is_external=True))
            run = par.add_run(data)
            run.font.size, run.font.underline = Pt(10), True
            link.append(run._r)
            par._p.append(link)
        else:
            par = doc.add_paragraph(clean(data), style=styles.get(kind, "Normal"))
            if kind == "quote":
                par.paragraph_format.left_indent = Inches(0.15)
    stream = BytesIO()
    doc.save(stream)
    return stream.getvalue()


CSS = """
body { font-family:sans-serif; font-size:10.5pt; line-height:1.42; color:#24334a; margin:0 }
h1 { font-size:19pt; color:#142f54; margin:0 0 10pt }
h2 { font-size:14pt; color:#1c3967; margin:15pt 0 6pt }
h3 { font-size:11pt; color:#27436e; margin:10pt 0 4pt }
p { margin:3pt 0 7pt }
.note { color:#536982; font-size:8.8pt }
code { font-family:monospace }
.quote { margin-left:10pt; font-size:10pt }
a { color:#24589a; font-size:9pt }
table { width:100%; border-collapse:collapse; font-size:9pt }
td, th { border:0.5pt solid #c7d0dd; padding:4pt }
th { text-align:left; color:#1c3967 }
"""


def _pdf_document(project):
    """Keep every table fragment on one page and flow prose independently.

    MuPDF 1.26 can skip the block following a table if it runs out of space
    after the header. Probe a bounded row group before committing it. Recreate
    smaller groups with their own header instead of resuming a partial table.
    """
    import pymupdf as fitz

    def esc(text, width=48):
        value = html.escape(re.sub(rf"([!-~]{{{width}}})(?=[!-~])", "\\1\u200b", clean(text)))
        # In proportional fonts an "ff" in an ID can be copied as U+FB00.
        return re.sub(r"\b[0-9a-f]{16,40}\b", r"<code>\g<0></code>", value)

    stream = BytesIO()
    writer = fitz.DocumentWriter(stream)
    positions = []
    page_number = 0
    device = None
    top, bottom = 54, 784
    y = top

    def new_page():
        nonlocal page_number, device, y
        if page_number >= 300:
            raise ValueError("PDF 超过 300 页，请缩小研究范围")
        if device is not None:
            writer.end_page()
        device = writer.begin_page(fitz.Rect(0, 0, 595, 842))
        page_number += 1
        y = top

    def record(position):
        if position.href:
            position.page_num = page_number
            positions.append(position)

    def draw(markup, *, indivisible=False):
        nonlocal y
        story = fitz.Story(markup, user_css=CSS)
        while True:
            if device is None or y + 32 > bottom:
                new_page()
            more, filled = story.place(fitz.Rect(52, y, 543, bottom))
            if indivisible and (more or filled[3] > bottom):
                return False
            story.element_positions(record)
            story.draw(device)
            y = filled[3] + 4
            if not more:
                return True
            new_page()

    def table(rows, caption):
        def row(values, tag):
            width = 12 if len(values) > 3 else 20
            return "<tr>" + "".join(f"<{tag}>{esc(s, width)}</{tag}>" for s in values) + "</tr>"

        header = row(rows[0], "th")
        start = 1
        if len(rows) == 1:
            draw(caption + "<table>" + header + "</table>")
        while start < len(rows):
            count = min(len(rows) - start, 24)
            while count:
                body = "".join(row(r, "td") for r in rows[start : start + count])
                if draw(caption + "<table>" + header + body + "</table>", indivisible=True):
                    start += count
                    caption = ""
                    break
                count //= 2
            else:
                if y > top:
                    new_page()
                    continue
                # A single oversized row cannot be paginated as a table by
                # Story. Keep its labelled values, including all references.
                draw(
                    caption
                    + "".join(f"<p><b>{esc(k)}</b> {esc(v)}</p>" for k, v in zip(rows[0], rows[start]))
                )
                caption = ""
                start += 1

    parts = []
    try:
        for kind, data in blocks(project):
            if kind == "table":
                # blocks() emits the heading and, for the comparison, a short
                # explanation immediately before the first row.
                caption = ""
                for count in (1, 2):
                    if len(parts) >= count and parts[-count].startswith("<h2>"):
                        caption = "".join(parts[-count:])
                        del parts[-count:]
                        break
                if parts:
                    draw("".join(parts))
                    parts.clear()
                table(data, caption)
            elif kind == "link":
                parts.append(f'<p><a href="{html.escape(data)}">{esc(data)}</a></p>')
            elif kind in {"note", "quote"}:
                parts.append(f'<p class="{kind}">{esc(data)}</p>')
            else:
                parts.append(f"<{kind}>{esc(data)}</{kind}>")
        if parts:
            draw("".join(parts))
    finally:
        if device is not None:
            writer.end_page()
        writer.close()
    stream.seek(0)
    return fitz.Story.add_pdf_links(stream, positions)


def pdf(project):
    with PDF_LOCK, _pdf_document(project) as document:
        for page in document:
            page.insert_text(
                (52, 814),
                f"PaperLens Agent   /   {page.number + 1} of {len(document)}",
                fontsize=8,
                color=(0.31, 0.41, 0.55),
            )
        document.subset_fonts()
        return document.tobytes(garbage=4, deflate=True)


def render(project: dict, fmt: str) -> bytes:
    exporters = {"md": markdown, "csv": csv_bytes, "pdf": pdf, "docx": word}
    if fmt not in exporters:
        raise ValueError("Unsupported report format")
    return exporters[fmt](project)
