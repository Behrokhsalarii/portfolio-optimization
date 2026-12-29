"""A deliberately small Markdown -> PDF renderer (reportlab).

The project's report is generated from the same CSVs the README quotes, so it must
be built programmatically rather than typed. This module supports exactly the subset
of Markdown the report uses: ATX headings, paragraphs with inline ``**bold**``,
``*italic*`` and ```code```, bullet and numbered lists, pipe tables, images with
captions, block quotes, horizontal rules and explicit page breaks.

Anything else is rendered as literal text - silent misinterpretation of a table would
be worse than an ugly line.
"""

from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ACCENT = colors.HexColor("#1b3b6f")
MUTED = colors.HexColor("#555555")
LIGHT = colors.HexColor("#eef2f7")

# The standard PDF fonts have no Greek or mathematical glyphs, so a report about
# mu and Sigma would render as a wall of boxes. DejaVu (shipped with matplotlib and
# most Linux distributions) covers Greek, sub/superscripts and operators. Each face is
# resolved independently because distro packages omit different members of the family
# (Debian's python3-matplotlib ttf directory is the only place that carries the oblique
# sans faces on a slim image). If a face is missing everywhere we fall back to the
# base-14 equivalent and the ASCII spellings used elsewhere in the prose.
_FONT_FACES = {
    "DejaVuSans": "DejaVuSans.ttf",
    "DejaVuSans-Bold": "DejaVuSans-Bold.ttf",
    "DejaVuSans-Oblique": "DejaVuSans-Oblique.ttf",
    "DejaVuSans-BoldOblique": "DejaVuSans-BoldOblique.ttf",
    "DejaVuSansMono": "DejaVuSansMono.ttf",
}
_FALLBACK_FACES = {
    "DejaVuSans": "Helvetica",
    "DejaVuSans-Bold": "Helvetica-Bold",
    "DejaVuSans-Oblique": "Helvetica-Oblique",
    "DejaVuSans-BoldOblique": "Helvetica-BoldOblique",
    "DejaVuSansMono": "Courier",
}


def _font_search_dirs() -> list[Path]:
    dirs = [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/dejavu"),
        Path("/usr/share/fonts/TTF"),
    ]
    try:  # matplotlib bundles the same family and is a hard dependency anyway
        import matplotlib

        dirs.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except Exception:  # pragma: no cover - matplotlib import cannot realistically fail
        pass
    return dirs


def _resolve_face(filename: str) -> Path | None:
    for directory in _font_search_dirs():
        candidate = directory / filename
        if candidate.exists():
            return candidate
    return None


_REGISTERED: dict[str, str] = {}
for _name, _filename in _FONT_FACES.items():
    _path = _resolve_face(_filename)
    if _path is not None:
        pdfmetrics.registerFont(TTFont(_name, str(_path)))
        _REGISTERED[_name] = _name
    else:
        _REGISTERED[_name] = _FALLBACK_FACES[_name]
_REGISTERED["Helvetica"] = "Helvetica"  # already available as a base-14 font
_REGISTERED["Courier"] = "Courier"

BODY_FONT = _REGISTERED["DejaVuSans"]
BODY_BOLD = _REGISTERED["DejaVuSans-Bold"]
BODY_ITALIC = _REGISTERED["DejaVuSans-Oblique"]
BODY_BOLD_ITALIC = _REGISTERED["DejaVuSans-BoldOblique"]
CODE_FONT = _REGISTERED["DejaVuSansMono"]


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("TitleX", parent=base["Title"], fontName=BODY_BOLD, fontSize=20, leading=24, textColor=ACCENT, spaceAfter=6),
        "subtitle": ParagraphStyle("Sub", parent=base["Normal"], fontName=BODY_FONT, fontSize=11.5, leading=15, textColor=MUTED, alignment=TA_LEFT, spaceAfter=14),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontName=BODY_BOLD, fontSize=15, leading=19, textColor=ACCENT, spaceBefore=14, spaceAfter=7),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontName=BODY_BOLD, fontSize=12, leading=15, textColor=colors.HexColor("#22303f"), spaceBefore=11, spaceAfter=5),
        "h3": ParagraphStyle("H3", parent=base["Heading3"], fontName=BODY_BOLD, fontSize=10.5, leading=13, textColor=colors.HexColor("#22303f"), spaceBefore=8, spaceAfter=3),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontName=BODY_FONT, fontSize=9.3, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5),
        "bullet": ParagraphStyle("Bullet", parent=base["BodyText"], fontName=BODY_FONT, fontSize=9.3, leading=13, leftIndent=12, bulletIndent=2, spaceAfter=2.5),
        "quote": ParagraphStyle("Quote", parent=base["BodyText"], fontName=BODY_ITALIC, fontSize=9.0, leading=12.5, leftIndent=10, textColor=MUTED, spaceAfter=6),
        "caption": ParagraphStyle("Caption", parent=base["Normal"], fontName=BODY_ITALIC, fontSize=8.0, leading=10.5, textColor=MUTED, alignment=TA_LEFT, spaceAfter=8),
        "code": ParagraphStyle("Code", parent=base["Code"], fontName=CODE_FONT, fontSize=7.6, leading=9.6, backColor=LIGHT, borderPadding=4, spaceBefore=3, spaceAfter=6),
        "table_cell": ParagraphStyle("Cell", parent=base["Normal"], fontName=BODY_FONT, fontSize=7.4, leading=9.0),
        "table_head": ParagraphStyle("CellHead", parent=base["Normal"], fontName=BODY_BOLD, fontSize=7.4, leading=9.0, textColor=colors.white),
    }


_ALLOWED_TAGS = ("b", "i", "sup", "sub", "br")
_INLINE = [
    (re.compile(r"\*\*(.+?)\*\*"), r"<b>\1</b>"),
    (re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)"), r"<i>\1</i>"),
    (re.compile(r"`(.+?)`"), '<font face="' + CODE_FONT + r'" size="7.8">\1</font>'),
    (re.compile(r"\[(.+?)\]\((.+?)\)"), r'<link href="\2" color="#1b3b6f"><u>\1</u></link>'),
]


def _inline(text: str) -> str:
    """Escape the text, then re-enable a small whitelist of inline HTML tags."""
    out = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for tag in _ALLOWED_TAGS:
        out = out.replace(f"&lt;{tag}&gt;", f"<{tag}>").replace(f"&lt;/{tag}&gt;", f"</{tag}>")
    for pattern, replacement in _INLINE:
        out = pattern.sub(replacement, out)
    return out


def _column_widths(rows: list[list[str]], available_width: float) -> list[float]:
    """Content-aware column widths, measured in points rather than guessed.

    Equal-width columns are the classic reason a generated table looks amateurish: a
    column holding "shipped (regularised max-Sharpe)" wraps onto four lines while a
    column holding "77%" wastes most of its space. Each column gets a floor wide enough
    for its longest single word (so no word breaks mid-syllable) and then a share of the
    leftover space proportional to how much text it actually carries. Inline code is
    measured in the monospaced face it will be rendered in, at its own size, because a
    file path set in monospace is wider than the same text in the body face.
    """
    body_size, code_size, padding = 7.4, 7.8, 8.0
    n_cols = max(len(row) for row in rows)
    floors: list[float] = []
    desired: list[float] = []
    for column in range(n_cols):
        widest_text = 0.0
        widest_token = 0.0
        for row_index, row in enumerate(rows):
            cell = row[column] if column < len(row) else ""
            has_code = "`" in cell
            face = CODE_FONT if has_code else (BODY_BOLD if row_index == 0 else BODY_FONT)
            size = code_size if has_code else body_size
            text = re.sub(r"<[^>]+>", "", cell.replace("`", "")).replace("**", "").replace("*", "").strip()
            if not text:
                continue
            widest_text = max(widest_text, pdfmetrics.stringWidth(text, face, size))
            for token in text.split():
                widest_token = max(widest_token, pdfmetrics.stringWidth(token, face, size))
        floors.append(widest_token + padding)
        desired.append(min(widest_text, 0.45 * available_width) + padding)

    if sum(floors) >= available_width:  # pathological table: shrink evenly, nothing else is possible
        scale = available_width / sum(floors)
        return [floor * scale for floor in floors]

    spare = available_width - sum(floors)
    wants = [max(d - f, 0.0) for d, f in zip(desired, floors, strict=True)]
    if sum(wants) == 0:
        return [floor + spare / n_cols for floor in floors]
    return [floor + spare * want / sum(wants) for floor, want in zip(floors, wants, strict=True)]


def _table(lines: list[str], styles: dict, available_width: float) -> Table:
    rows: list[list[str]] = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append(cells)
    header, body = rows[0], rows[2:] if len(rows) > 2 else []
    data = [[Paragraph(_inline(cell), styles["table_head"]) for cell in header]]
    for row in body:
        data.append([Paragraph(_inline(cell), styles["table_cell"]) for cell in row])
    n_cols = max(len(r) for r in data)
    for row in data:
        while len(row) < n_cols:
            row.append(Paragraph("", styles["table_cell"]))
    table = Table(data, colWidths=_column_widths(rows, available_width), repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c8d2dd")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    return table


def _measure(flowable, width: float, height: float) -> float | None:
    """Height of a flowable, tolerating the ones that cannot be wrapped outside a build.

    ``KeepTogether`` needs a live canvas, so it is measured by summing its content; a
    flowable that refuses to be measured returns ``None`` and is simply left to flow.
    """
    if isinstance(flowable, KeepTogether):
        parts = [_measure(part, width, height) for part in getattr(flowable, "_content", [])]
        if any(part is None for part in parts):
            return None
        return float(sum(parts))  # type: ignore[arg-type]
    try:
        return float(flowable.wrap(width, height)[1])
    except Exception:  # pragma: no cover - depends on reportlab internals
        return None


def _glue_headings(story: list, frame_width: float, frame_height: float) -> list:
    """Bind each heading to the block that follows it.

    A heading on its own at the bottom of a page is a formatting fault that readers
    notice immediately. Two mechanisms prevent it:

    * if the following block fits comfortably on a page, heading and block are wrapped in
      a ``KeepTogether`` so they travel together;
    Large blocks are left to flow, but the renderer only keeps a table whole when it
    occupies less than about two thirds of a page; beyond that a table splits at a row
    boundary with its header repeated, which is standard for data appendices and leaves
    no stranded headings or half-empty pages.
    """
    glued: list = []
    index = 0
    while index < len(story):
        item = story[index]
        is_heading = isinstance(item, Paragraph) and item.style.name in {"H1", "H2", "H3"}
        if is_heading:
            nxt = index + 1
            while nxt < len(story) and isinstance(story[nxt], Spacer):
                nxt += 1
            if nxt < len(story) and not isinstance(story[nxt], (CondPageBreak, PageBreak)):
                height = _measure(story[nxt], frame_width, frame_height)
                if height is not None and height <= 0.72 * frame_height:
                    block = [item, *story[index + 1 : nxt]]
                    # Flatten nested keep-together groups: reportlab's KeepTogether needs a
                    # live canvas for nested wrapping, and nesting it silently produces
                    # half-empty pages instead of an error.
                    block.extend(getattr(story[nxt], "_content", []) or [story[nxt]])
                    glued.append(KeepTogether(block))
                    index = nxt + 1
                    continue
        glued.append(item)
        index += 1
    return glued


def render_markdown(markdown_text: str, pdf_path: str | Path, base_dir: str | Path, metadata: dict | None = None) -> Path:
    """Convert the report Markdown to PDF, resolving image paths against ``base_dir``."""
    base = Path(base_dir)
    styles = _styles()
    page_width, page_height = A4
    margin = 18 * mm
    frame_width = page_width - 2 * margin

    doc = BaseDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=16 * mm,
        title=(metadata or {}).get("title", "Portfolio optimisation report"),
        author=(metadata or {}).get("author", ""),
        subject=(metadata or {}).get("subject", ""),
    )

    def _page(canvas, doc_template):
        canvas.saveState()
        canvas.setFont(BODY_FONT, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(margin, 10 * mm, (metadata or {}).get("footer_left", ""))
        canvas.drawRightString(page_width - margin, 10 * mm, f"page {doc_template.page}")
        canvas.setStrokeColor(colors.HexColor("#c8d2dd"))
        canvas.setLineWidth(0.4)
        canvas.line(margin, 13 * mm, page_width - margin, 13 * mm)
        canvas.restoreState()

    frame_height = page_height - margin - 16 * mm
    doc.addPageTemplates(
        [PageTemplate(id="main", frames=[Frame(margin, 16 * mm, frame_width, page_height - margin - 16 * mm, id="f")], onPage=_page)]
    )

    story: list = []
    lines = markdown_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue
        if stripped in {"<!-- pagebreak -->", "\\pagebreak"}:
            story.append(PageBreak())
            index += 1
            continue
        if stripped == "---":
            story.append(Spacer(1, 4))
            story.append(Table([[""]], colWidths=[frame_width], rowHeights=[0.6], style=TableStyle([("LINEABOVE", (0, 0), (-1, -1), 0.5, ACCENT)])))
            story.append(Spacer(1, 6))
            index += 1
            continue
        if stripped.startswith("|"):
            block = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                block.append(lines[index])
                index += 1
            story.append(Spacer(1, 3))
            table = _table(block, styles, frame_width)
            if table.wrap(frame_width, frame_height)[1] < 0.62 * frame_height:
                # A table that fits on one page should never be split: a lone final row
                # on the next page reads as a formatting fault, not as data.
                story.append(KeepTogether([table]))
            else:
                story.append(table)
            story.append(Spacer(1, 8))
            continue
        if stripped.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
            if match:
                caption, rel = match.groups()
                image_path = (base / rel).resolve()
                if image_path.exists():
                    from PIL import Image as PILImage

                    with PILImage.open(image_path) as probe:
                        width_px, height_px = probe.size
                    target_width = min(frame_width, 175 * mm)
                    target_height = target_width * height_px / width_px
                    max_height = 118 * mm
                    if target_height > max_height:
                        target_height = max_height
                        target_width = target_height * width_px / height_px
                    story.append(KeepTogether([Image(str(image_path), width=target_width, height=target_height), Paragraph(_inline(caption), styles["caption"])]))
                else:  # pragma: no cover - build-time guard
                    story.append(Paragraph(f"[missing figure: {rel}]", styles["caption"]))
                index += 1
                continue
        if stripped.startswith("```"):
            index += 1
            block = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index])
                index += 1
            index += 1
            code = "<br/>".join(line.replace(" ", "&nbsp;") for line in block)
            story.append(Paragraph(code, styles["code"]))
            continue
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            key = {1: "h1", 2: "h2", 3: "h3"}.get(level, "h3")
            # Never leave a heading alone at the foot of a page: break early if there is
            # not enough room for the heading plus a reasonable amount of what follows.
            story.append(CondPageBreak(48 * mm if level <= 2 else 40 * mm))
            story.append(Paragraph(_inline(text), styles[key]))
            index += 1
            continue
        if stripped.startswith("> "):
            story.append(Paragraph(_inline(stripped[2:]), styles["quote"]))
            index += 1
            continue
        if re.match(r"^[-*] ", stripped):
            story.append(Paragraph(_inline(stripped[2:]), styles["bullet"], bulletText="•"))
            index += 1
            continue
        if re.match(r"^\d+\. ", stripped):
            number, text = stripped.split(". ", 1)
            story.append(Paragraph(_inline(text), styles["bullet"], bulletText=f"{number}."))
            index += 1
            continue
        story.append(Paragraph(_inline(stripped), styles["body"]))
        index += 1

    doc.build(_glue_headings(story, frame_width, frame_height))
    return Path(pdf_path)


def render_title_page(title: str, subtitle: str, facts: list[tuple[str, str]], pdf_path: str | Path) -> Path:
    """A compact standalone title page (kept separate so the build script can reuse it)."""
    styles = _styles()
    page_width, page_height = A4
    margin = 20 * mm
    frame_width = page_width - 2 * margin
    frame_height = page_height - 45 * mm
    doc = BaseDocTemplate(str(pdf_path), pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=25 * mm, bottomMargin=margin)
    doc.addPageTemplates([PageTemplate(id="title", frames=[Frame(margin, margin, frame_width, frame_height, id="t")])])
    story: list = [Spacer(1, 40 * mm), Paragraph(_inline(title), styles["title"]), Paragraph(_inline(subtitle), styles["subtitle"])]
    table = Table([[Paragraph(f"<b>{key}</b>", styles["table_cell"]), Paragraph(_inline(value), styles["table_cell"])] for key, value in facts], colWidths=[45 * mm, 105 * mm])
    table.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#c8d2dd")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(table)
    doc.build(_glue_headings(story, frame_width, frame_height))
    return Path(pdf_path)
