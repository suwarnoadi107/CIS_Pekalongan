#!/usr/bin/env python3
"""
md_to_docx_engine.py
--------------------
Pure-Python (standard library only) publication-grade Markdown -> OOXML (.docx)
converter tailored for CIS_Pekalongan technical documentation.

Supports:
- Cover/Title header banner & callout/blockquote boxes
- Headings H1..H4 with Ocean Navy / Deep Aqua theme & bottom accent rules
- Multi-column tables with repeating headers, zebra striping, borders & auto-fit widths
- Bold, italic, inline code formatting inside paragraphs, list items, and table cells
- Bullet & numbered lists
- Fenced code blocks (monospace, soft gray background)
- Horizontal rules, page margins, running header & footer with page numbers
"""

import io
import re
import struct
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None


def _xml_escape(text: str) -> str:
    return escape(text, {'"': "&quot;", "'": "&apos;"})


def _parse_inline_runs(text: str, base_color: str = "1E293B", base_size_hp: int = 20, force_bold: bool = False) -> str:
    """Parse **bold**, *italic*, `code`, and plain text into OOXML <w:r> elements."""
    # Clean markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Tokenize **bold**, `code`, *italic*
    pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
    parts = pattern.split(text)
    runs = []
    for part in parts:
        if not part:
            continue
        is_bold = force_bold
        is_italic = False
        is_code = False
        content = part
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            is_bold = True
            content = part[2:-2]
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            is_code = True
            content = part[1:-1]
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            is_italic = True
            content = part[1:-1]

        rpr = []
        if is_code:
            rpr.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>')
            rpr.append('<w:color w:val="0F4C81"/>')
            rpr.append('<w:shd w:val="clear" w:color="auto" w:fill="F1F5F9"/>')
            rpr.append(f'<w:sz w:val="{max(base_size_hp - 2, 16)}"/>')
            rpr.append(f'<w:szCs w:val="{max(base_size_hp - 2, 16)}"/>')
        else:
            rpr.append('<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>')
            rpr.append(f'<w:color w:val="{base_color}"/>')
            rpr.append(f'<w:sz w:val="{base_size_hp}"/>')
            rpr.append(f'<w:szCs w:val="{base_size_hp}"/>')
        if is_bold:
            rpr.append("<w:b/><w:bCs/>")
        if is_italic:
            rpr.append("<w:i/><w:iCs/>")

        runs.append(
            f'<w:r><w:rPr>{"".join(rpr)}</w:rPr>'
            f'<w:t xml:space="preserve">{_xml_escape(content)}</w:t></w:r>'
        )
    return "".join(runs)


def _para(
    runs_xml: str,
    space_before: int = 60,
    space_after: int = 100,
    align: str = "left",
    shading_fill: str = "",
    left_border_color: str = "",
    bottom_border_color: str = "",
    left_indent: int = 0,
    hanging: int = 0,
    keep_next: bool = False,
    page_break_before: bool = False,
    line_spacing: int = 276,
) -> str:
    ppr = []
    if page_break_before:
        ppr.append("<w:pageBreakBefore/>")
    if keep_next:
        ppr.append("<w:keepNext/>")
    if align and align != "left":
        ppr.append(f'<w:jc w:val="{align}"/>')
    ppr.append(f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line_spacing}" w:lineRule="auto"/>')
    if left_indent or hanging:
        ind_attrs = f'w:left="{left_indent}"'
        if hanging:
            ind_attrs += f' w:hanging="{hanging}"'
        ppr.append(f"<w:ind {ind_attrs}/>")
    if shading_fill:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shading_fill}"/>')
    borders = []
    if left_border_color:
        borders.append(f'<w:left w:val="single" w:sz="24" w:space="8" w:color="{left_border_color}"/>')
    if bottom_border_color:
        borders.append(f'<w:bottom w:val="single" w:sz="12" w:space="4" w:color="{bottom_border_color}"/>')
    if borders:
        ppr.append(f'<w:pBdr>{"".join(borders)}</w:pBdr>')
    return f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{runs_xml}</w:p>'


def _build_table(headers: list, rows: list) -> str:
    n_cols = max(len(headers), max((len(r) for r in rows), default=1))
    # Total usable width on A4 portrait with 0.75" margins = 11906 - 2*1080 = 9746 dxa
    total_w = 9746
    # Estimate relative widths from average content length
    col_lens = [max(len(str(headers[c])) if c < len(headers) else 4, 4) for c in range(n_cols)]
    for r in rows[:40]:
        for c in range(min(len(r), n_cols)):
            col_lens[c] = max(col_lens[c], min(len(str(r[c])), 32))
    sum_l = sum(col_lens) or 1
    col_ws = [max(int(total_w * (cl / sum_l)), 650) for cl in col_lens]
    # Normalize to total_w
    scale = total_w / sum(col_ws)
    col_ws = [int(w * scale) for w in col_ws]
    col_ws[-1] += total_w - sum(col_ws)

    # Font size adapts to column count
    cell_hp = 16 if n_cols >= 8 else (17 if n_cols >= 6 else 18)

    grid_cols = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_ws)
    tbl_pr = (
        "<w:tblPr>"
        f'<w:tblW w:w="{total_w}" w:type="dxa"/>'
        '<w:tblLayout w:type="fixed"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="0F2C59"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="0F2C59"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
        '<w:tblCellMar>'
        '<w:top w:w="70" w:type="dxa"/><w:bottom w:w="70" w:type="dxa"/>'
        '<w:left w:w="90" w:type="dxa"/><w:right w:w="90" w:type="dxa"/>'
        "</w:tblCellMar>"
        "</w:tblPr>"
    )

    def _cell(txt: str, width: int, fill: str, color: str, bold: bool = False, align: str = "left") -> str:
        runs = _parse_inline_runs(str(txt).strip(), base_color=color, base_size_hp=cell_hp, force_bold=bold)
        p_xml = _para(runs, space_before=10, space_after=10, align=align, line_spacing=230)
        return (
            f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
            f'<w:vAlign w:val="center"/></w:tcPr>{p_xml}</w:tc>'
        )

    # Header row
    hdr_cells = []
    for c in range(n_cols):
        val = headers[c] if c < len(headers) else ""
        hdr_cells.append(_cell(val, col_ws[c], fill="0F2C59", color="FFFFFF", bold=True, align="left"))
    tr_hdr = f'<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{"".join(hdr_cells)}</w:tr>'

    # Data rows
    tr_rows = [tr_hdr]
    for idx, r in enumerate(rows):
        fill = "F8FAFC" if idx % 2 == 1 else "FFFFFF"
        cells = []
        for c in range(n_cols):
            val = r[c] if c < len(r) else ""
            # Right-align pure numeric / percentage values
            sval = str(val).strip().replace("**", "")
            is_num = bool(re.match(r"^[+-]?\d+([.,]\d+)?(%|/\d+)?$", sval))
            cells.append(_cell(val, col_ws[c], fill=fill, color="1E293B", bold=False, align="right" if is_num else "left"))
        tr_rows.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(cells)}</w:tr>')

    spacer = _para("", space_before=0, space_after=80)
    return f'<w:tbl>{tbl_pr}<w:tblGrid>{grid_cols}</w:tblGrid>{"".join(tr_rows)}</w:tbl>{spacer}'


def _load_png_bytes_and_dims(img_p: Path):
    """Load any PNG/JPEG image safely, returning normalized PNG bytes and (width, height)."""
    raw = img_p.read_bytes()
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", raw[16:24])
        return raw, w, h
    if PILImage is not None:
        with PILImage.open(img_p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue(), w, h
    return raw, 1200, 600


def _build_image_para(rid: str, doc_pr_id: int, img_name: str, cx_emu: int, cy_emu: int, caption: str = "") -> str:
    """Build a centered OOXML paragraph containing an inline PNG drawing + optional caption."""
    drawing = (
        '<w:r><w:drawing>'
        '<wp:inline distT="0" distB="0" distL="0" distR="0" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
        f'<wp:extent cx="{cx_emu}" cy="{cy_emu}"/>'
        '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{doc_pr_id}" name="{_xml_escape(img_name)}"/>'
        '<wp:cNvGraphicFramePr>'
        '<a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
        '</wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:nvPicPr>'
        f'<pic:cNvPr id="{doc_pr_id}" name="{_xml_escape(img_name)}"/>'
        '<pic:cNvPicPr/>'
        '</pic:nvPicPr>'
        '<pic:blipFill>'
        f'<a:blip r:embed="{rid}"/>'
        '<a:stretch><a:fillRect/></a:stretch>'
        '</pic:blipFill>'
        '<pic:spPr>'
        f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx_emu}" cy="{cy_emu}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        '</pic:spPr>'
        '</pic:pic>'
        '</a:graphicData>'
        '</a:graphic>'
        '</wp:inline>'
        '</w:drawing></w:r>'
    )
    img_p = _para(drawing, space_before=100, space_after=40, align="center", keep_next=bool(caption))
    if caption:
        cap_runs = _parse_inline_runs(f"*{caption}*", base_color="64748B", base_size_hp=17)
        cap_p = _para(cap_runs, space_before=20, space_after=120, align="center")
        return img_p + cap_p
    return img_p


def markdown_to_docx(md_text: str, output_docx: Path, doc_title: str = "CIS Pekalongan Technical Documentation", header_label: str = "CIS_Pekalongan — Dokumentasi Teknis & Evaluasi Model", image_base_dir: Path = None) -> None:
    """Convert Markdown text into a professionally styled OOXML .docx document (with optional PNG image embedding)."""
    lines = md_text.splitlines()
    body_parts = []
    embedded_images = []  # list of (rid, media_name, bytes)
    next_rid_num = 4  # rId1=header, rId2=footer, rId3=styles
    i = 0
    n = len(lines)
    first_h1_seen = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            i += 1
            continue

        # Explicit page break marker
        if stripped.lower() in ("<!-- pagebreak -->", "\\pagebreak"):
            body_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
            i += 1
            continue

        # Standalone Markdown image: ![Caption](path/to/image.png)
        m_img = re.match(r"^!\[([^\]]*)\]\((.+)\)$", stripped)
        if m_img:
            cap_txt = m_img.group(1).strip()
            raw_path = m_img.group(2).strip()
            img_p = Path(raw_path)
            if not img_p.is_absolute() and image_base_dir is not None:
                img_p = Path(image_base_dir) / img_p
            if img_p.exists() and img_p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                png_bytes, px_w, px_h = _load_png_bytes_and_dims(img_p)
                max_w_emu = int(6.5 * 914400)
                max_h_emu = int(5.2 * 914400)
                aspect = px_h / max(px_w, 1)
                cx = max_w_emu
                cy = int(cx * aspect)
                if cy > max_h_emu:
                    cy = max_h_emu
                    cx = int(cy / max(aspect, 1e-6))
                rid = f"rId{next_rid_num}"
                idx_img = len(embedded_images) + 1
                media_name = f"image{idx_img}.png"
                embedded_images.append((rid, media_name, png_bytes))
                next_rid_num += 1
                body_parts.append(_build_image_para(rid, idx_img, media_name, cx, cy, cap_txt))
            elif cap_txt:
                cap_runs = _parse_inline_runs(f"*{cap_txt}*", base_color="64748B", base_size_hp=17)
                body_parts.append(_para(cap_runs, space_before=40, space_after=80, align="center"))
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$", stripped) or re.match(r"^\*{3,}$", stripped):
            body_parts.append(_para("", space_before=40, space_after=80, bottom_border_color="CBD5E1"))
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing ```
            if lang:
                hdr_run = _parse_inline_runs(f"[{lang.upper()}]", base_color="475569", base_size_hp=16, force_bold=True)
                body_parts.append(_para(hdr_run, space_before=60, space_after=0, shading_fill="E2E8F0", left_border_color="0D6E8A", left_indent=140, keep_next=True, line_spacing=220))
            for idx_c, cl in enumerate(code_lines):
                r_xml = (
                    '<w:r><w:rPr>'
                    '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>'
                    '<w:color w:val="0F172A"/><w:sz w:val="16"/><w:szCs w:val="16"/>'
                    '</w:rPr>'
                    f'<w:t xml:space="preserve">{_xml_escape(cl if cl else " ")}</w:t></w:r>'
                )
                sa = 80 if idx_c == len(code_lines) - 1 else 0
                body_parts.append(_para(r_xml, space_before=0, space_after=sa, shading_fill="F1F5F9", left_border_color="94A3B8", left_indent=140, line_spacing=220))
            continue

        # Markdown Table
        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1].strip()):
            def _split_row(row_str: str) -> list:
                s = row_str.strip()
                if s.startswith("|"):
                    s = s[1:]
                if s.endswith("|"):
                    s = s[:-1]
                return [c.strip() for c in s.split("|")]

            headers = _split_row(stripped)
            i += 2  # skip header + separator
            t_rows = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                t_rows.append(_split_row(lines[i]))
                i += 1
            body_parts.append(_build_table(headers, t_rows))
            continue

        # Blockquote / Callout
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            for q_idx, ql in enumerate(q_lines):
                if not ql:
                    continue
                runs = _parse_inline_runs(ql, base_color="0F2C59", base_size_hp=19)
                sb = 80 if q_idx == 0 else 20
                sa = 100 if q_idx == len(q_lines) - 1 else 20
                body_parts.append(_para(runs, space_before=sb, space_after=sa, shading_fill="F2F6FA", left_border_color="1D6FA5", left_indent=180))
            continue

        # Headings
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            htxt = m_h.group(2).strip()
            if lvl == 1:
                if not first_h1_seen:
                    first_h1_seen = True
                    runs = _parse_inline_runs(htxt, base_color="FFFFFF", base_size_hp=32, force_bold=True)
                    body_parts.append(_para(runs, space_before=120, space_after=140, align="left", shading_fill="0F2C59", left_indent=120, keep_next=True))
                else:
                    runs = _parse_inline_runs(htxt, base_color="0F2C59", base_size_hp=28, force_bold=True)
                    body_parts.append(_para(runs, space_before=240, space_after=100, bottom_border_color="0F2C59", keep_next=True))
            elif lvl == 2:
                runs = _parse_inline_runs(htxt, base_color="0F2C59", base_size_hp=26, force_bold=True)
                body_parts.append(_para(runs, space_before=220, space_after=90, bottom_border_color="115E82", keep_next=True))
            elif lvl == 3:
                runs = _parse_inline_runs(htxt, base_color="115E82", base_size_hp=22, force_bold=True)
                body_parts.append(_para(runs, space_before=160, space_after=60, keep_next=True))
            else:
                runs = _parse_inline_runs(htxt, base_color="1D6FA5", base_size_hp=20, force_bold=True)
                body_parts.append(_para(runs, space_before=120, space_after=40, keep_next=True))
            i += 1
            continue

        # Bullet list
        m_b = re.match(r"^(\s*)[-*•]\s+(.*)$", line)
        if m_b:
            indent_lvl = len(m_b.group(1)) // 2
            btxt = m_b.group(2).strip()
            bullet_char = "▪ " if indent_lvl > 0 else "• "
            runs = _parse_inline_runs(bullet_char + btxt, base_color="1E293B", base_size_hp=20)
            body_parts.append(_para(runs, space_before=30, space_after=50, left_indent=360 + indent_lvl * 280, hanging=180))
            i += 1
            continue

        # Numbered list
        m_n = re.match(r"^(\s*)(\d+\.)\s+(.*)$", line)
        if m_n:
            indent_lvl = len(m_n.group(1)) // 2
            num_lbl = m_n.group(2)
            ntxt = m_n.group(3).strip()
            runs = _parse_inline_runs(f"**{num_lbl}** {ntxt}", base_color="1E293B", base_size_hp=20)
            body_parts.append(_para(runs, space_before=30, space_after=50, left_indent=380 + indent_lvl * 280, hanging=220))
            i += 1
            continue

        # Normal paragraph (join contiguous plain lines)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", ">", "```", "-", "*", "•", "!["))
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^-{3,}$", nxt)
                or ("|" in nxt and i + 1 < n and re.match(r"^\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1].strip()))
            ):
                break
            para_lines.append(nxt)
            i += 1
        joined = " ".join(para_lines)
        runs = _parse_inline_runs(joined, base_color="1C2530", base_size_hp=20)
        body_parts.append(_para(runs, space_before=40, space_after=100, align="both"))

    sect_pr = (
        '<w:sectPr>'
        '<w:headerReference w:type="default" r:id="rId1"/>'
        '<w:footerReference w:type="default" r:id="rId2"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="540" w:footer="540" w:gutter="0"/>'
        '</w:sectPr>'
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<w:body>{"".join(body_parts)}{sect_pr}</w:body>'
        '</w:document>'
    )

    header_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:p><w:pPr><w:jc w:val="right"/>'
        '<w:pBdr><w:bottom w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/></w:pBdr>'
        '</w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>'
        '<w:color w:val="64748B"/><w:sz w:val="16"/><w:i/></w:rPr>'
        f'<w:t>{_xml_escape(header_label)}</w:t></w:r></w:p></w:hdr>'
    )

    footer_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:p><w:pPr><w:jc w:val="center"/>'
        '<w:pBdr><w:top w:val="single" w:sz="4" w:space="4" w:color="CBD5E1"/></w:pBdr>'
        '</w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:color w:val="64748B"/><w:sz w:val="16"/></w:rPr>'
        '<w:t xml:space="preserve">Halaman </w:t></w:r>'
        '<w:fldSimple w:instr="PAGE"/>'
        '<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:color w:val="64748B"/><w:sz w:val="16"/></w:rPr>'
        '<w:t xml:space="preserve"> dari </w:t></w:r>'
        '<w:fldSimple w:instr="NUMPAGES"/>'
        '</w:p></w:ftr>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:docDefaults><w:rPrDefault><w:rPr>'
        '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/><w:color w:val="1E293B"/>'
        '</w:rPr></w:rPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        '</w:styles>'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
        '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        '</Types>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        '</Relationships>'
    )

    img_rels = "".join(
        f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{mname}"/>'
        for rid, mname, _ in embedded_images
    )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        f'{img_rels}'
        '</Relationships>'
    )

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f'<dc:title>{_xml_escape(doc_title)}</dc:title>'
        '<dc:creator>Tim Riset CIS Pekalongan (IPB University &amp; Prosper Global Indonesia)</dc:creator>'
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{now_iso}</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now_iso}</dcterms:modified>'
        '</cp:coreProperties>'
    )

    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        '<Application>CIS Pekalongan Documentation Engine</Application>'
        '</Properties>'
    )

    output_docx = Path(output_docx)
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("docProps/core.xml", core_xml)
        zf.writestr("docProps/app.xml", app_xml)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/header1.xml", header_xml)
        zf.writestr("word/footer1.xml", footer_xml)
        for _, mname, img_bytes in embedded_images:
            zf.writestr(f"word/media/{mname}", img_bytes)
