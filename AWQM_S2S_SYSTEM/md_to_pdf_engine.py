#!/usr/bin/env python3
"""
md_to_pdf_engine.py
-------------------
Publication-grade Markdown -> PDF 1.4 converter tailored for CIS_Pekalongan
and ANALYZE_CH_AWQ scientific & technical reports.

Features:
- A4 layout (595.28 x 841.89 pt) with clean academic margins, running header & "Halaman X dari Y" footer
- Native high-resolution lossless PNG/JPEG image embedding (/Subtype /Image XObject with FlateDecode RGB)
- Automatic figure-caption keep-together pagination & proportional scaling for multi-panel journal figures
- Academic booktabs-inspired multi-column tables with repeating headers, zebra striping, and text wrapping
- Callout boxes, monospace code blocks, horizontal rules, and clean WinAnsi scientific symbol mapping
"""

import io
import re
import zlib
from pathlib import Path
from typing import List, Optional, Tuple

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

# A4 dimensions in PDF points
PAGE_W = 595.28
PAGE_H = 841.89
MARGIN_L = 44.0
MARGIN_R = 44.0
MARGIN_T = 54.0
MARGIN_B = 48.0
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R

# Academic Color Palette (normalized RGB 0..1)
C_NAVY = (15 / 255, 44 / 255, 89 / 255)       # #0F2C59 Deep Academic Navy
C_AQUA = (17 / 255, 94 / 255, 130 / 255)      # #115E82 Steel Teal
C_SKY = (29 / 255, 111 / 255, 165 / 255)      # #1D6FA5 Muted Accent Blue
C_DARK = (28 / 255, 37 / 255, 48 / 255)       # #1C2530 Near-black Ink
C_MUTED = (90 / 255, 104 / 255, 120 / 255)    # #5A6878 Caption / Meta Slate
C_LIGHT_BLUE = (242 / 255, 246 / 255, 250 / 255)
C_CODE_BG = (244 / 255, 246 / 255, 248 / 255)
C_ZEBRA = (248 / 255, 250 / 255, 252 / 255)
C_BORDER = (203 / 255, 213 / 255, 225 / 255)
C_WHITE = (1.0, 1.0, 1.0)

# Approximate Helvetica character width multipliers (per 1 pt font size)
_NARROW_CHARS = set("ilIjtf1.,;:'|!()[] ")
_WIDE_CHARS = set("mwMW@%&_")


def _sanitize_winansi(text: str) -> str:
    """Transliterate Unicode scientific/typographic symbols cleanly to WinAnsi (cp1252) safe text."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    repl = {
        "\u2014": " - ",
        "\u2013": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2260": "!=",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2194": "<->",
        "\u21d2": "=>",
        "\u2248": "~=",
        "\u221e": "inf",
        "\u221a": "sqrt",
        "\u0394": "Delta",
        "\u03a6": "Phi",
        "\u03a3": "Sigma",
        "\u03b1": "alpha",
        "\u03b2": "beta",
        "\u03b3": "gamma",
        "\u03b4": "delta",
        "\u03b5": "eps",
        "\u03b7": "eta",
        "\u03ba": "kappa",
        "\u03bb": "lambda",
        "\u03bc": "\xb5",
        "\u03c0": "pi",
        "\u03c1": "rho",
        "\u03c3": "sigma",
        "\u03c4": "tau",
        "\u03c6": "phi",
        "\u2080": "0",
        "\u2081": "1",
        "\u2082": "2",
        "\u2083": "3",
        "\u2084": "4",
        "\u2085": "5",
        "\u2086": "6",
        "\u2087": "7",
        "\u2088": "8",
        "\u2089": "9",
        "\u2070": "0",
        "\u00b9": "1",
        "\u2074": "4",
        "\u2075": "5",
        "\u2076": "6",
        "\u2077": "7",
        "\u2078": "8",
        "\u2079": "9",
        "\u207a": "+",
        "\u207b": "-",
        "\u25aa": "-",
        "\u25cf": "\u2022",
        "\u2502": "|",
        "\u251c": "|",
        "\u2514": "`",
        "\u2500": "-",
        "\u2713": "[OK]",
        "\u2714": "[OK]",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
    for k, v in repl.items():
        text = text.replace(k, v)
    out = []
    for ch in text:
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            out.append("")
    return "".join(out)


def _strip_md(text: str) -> str:
    """Remove inline markdown markers **, *, `."""
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return text


def _pdf_str_bytes(text: str) -> bytes:
    """Encode cp1252 string and escape PDF string literal parentheses/backslashes."""
    raw = _sanitize_winansi(text).encode("cp1252", errors="replace")
    buf = bytearray(b"(")
    for b in raw:
        if b in (40, 41, 92):  # ( ) \
            buf.append(92)
            buf.append(b)
        elif b < 32 or b > 126:
            buf.extend(f"\\{b:03o}".encode("ascii"))
        else:
            buf.append(b)
    buf.append(41)  # )
    return bytes(buf)


def _estimate_width(text: str, font_size: float, font_key: str = "F1") -> float:
    """Estimate rendered string width in PDF points."""
    s = _sanitize_winansi(text)
    if font_key in ("F4", "F5"):
        return len(s) * font_size * 0.60
    bold_boost = 1.07 if font_key == "F2" else 1.0
    total = 0.0
    for ch in s:
        if ch in _NARROW_CHARS:
            total += 0.29
        elif ch in _WIDE_CHARS:
            total += 0.78
        elif ch.isupper():
            total += 0.66
        else:
            total += 0.52
    return total * font_size * bold_boost


def _wrap_text(text: str, max_w: float, font_size: float, font_key: str = "F1") -> List[str]:
    """Word-wrap text to fit strictly within max_w points."""
    clean = _sanitize_winansi(_strip_md(text)).strip()
    if not clean:
        return [""]
    words = clean.split(" ")
    lines = []
    cur = ""
    for w in words:
        if not w:
            continue
        cand = w if not cur else (cur + " " + w)
        if _estimate_width(cand, font_size, font_key) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            if _estimate_width(w, font_size, font_key) > max_w:
                chunk = ""
                for ch in w:
                    if _estimate_width(chunk + ch, font_size, font_key) <= max_w or not chunk:
                        chunk += ch
                    else:
                        lines.append(chunk)
                        chunk = ch
                cur = chunk
            else:
                cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def _load_image_for_pdf(img_path: Path, max_px_w: int = 1800) -> Optional[Tuple[int, int, bytes, str]]:
    """
    Load an image via Pillow and encode as lossless FlateDecode RGB bytes
    (sharp for scientific plots & diagrams with zero JPEG artifacts).
    Returns (width_px, height_px, compressed_bytes, filter_name).
    """
    if PILImage is None or not img_path.exists():
        return None
    try:
        with PILImage.open(img_path) as im:
            # Composite transparency onto crisp white background
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = PILImage.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            else:
                rgb = im.convert("RGB")

            w, h = rgb.size
            if w > max_px_w:
                scale = max_px_w / float(w)
                new_w = max_px_w
                new_h = max(1, int(round(h * scale)))
                rgb = rgb.resize((new_w, new_h), PILImage.Resampling.LANCZOS)
                w, h = rgb.size

            raw_rgb = rgb.tobytes()
            comp = zlib.compress(raw_rgb, level=6)
            return w, h, comp, "/FlateDecode"
    except Exception:
        return None


class _PDFBuilder:
    def __init__(self, header_label: str):
        self.header_label = _sanitize_winansi(header_label)
        self.pages: List[List[bytes]] = []
        self.page_images: List[List[str]] = []  # XObject names used on each page
        self.images: List[Tuple[str, int, int, bytes, str]] = []  # (name, w, h, data, filter)
        self._img_cache: dict = {}
        self.y = PAGE_H - MARGIN_T
        self._new_page()

    def _new_page(self):
        self.cur_ops: List[bytes] = []
        self.cur_imgs: List[str] = []
        self.pages.append(self.cur_ops)
        self.page_images.append(self.cur_imgs)
        self.y = PAGE_H - MARGIN_T

    def _cmd(self, s: str):
        self.cur_ops.append(s.encode("ascii"))

    def _cmd_bytes(self, b: bytes):
        self.cur_ops.append(b)

    def _set_fill(self, rgb):
        self._cmd(f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg")

    def _set_stroke(self, rgb):
        self._cmd(f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} RG")

    def _rect_fill(self, x: float, y_bottom: float, w: float, h: float, rgb):
        self._set_fill(rgb)
        self._cmd(f"{x:.2f} {y_bottom:.2f} {w:.2f} {h:.2f} re f")

    def _rect_stroke(self, x: float, y_bottom: float, w: float, h: float, rgb, width: float = 0.5):
        self._set_stroke(rgb)
        self._cmd(f"{width:.2f} w {x:.2f} {y_bottom:.2f} {w:.2f} {h:.2f} re S")

    def _line(self, x1: float, y1: float, x2: float, y2: float, rgb, width: float = 0.6):
        self._set_stroke(rgb)
        self._cmd(f"{width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def _draw_text(self, x: float, y: float, text: str, font_key: str, font_size: float, rgb):
        self._set_fill(rgb)
        self._cmd_bytes(
            b"BT /"
            + font_key.encode("ascii")
            + f" {font_size:.2f} Tf {x:.2f} {y:.2f} Td ".encode("ascii")
            + _pdf_str_bytes(text)
            + b" Tj ET"
        )

    def ensure_space(self, needed_h: float):
        if self.y - needed_h < MARGIN_B:
            self._new_page()

    def add_spacer(self, pts: float):
        self.y -= pts
        if self.y < MARGIN_B:
            self._new_page()

    def add_hr(self):
        self.ensure_space(12)
        self.y -= 4
        self._line(MARGIN_L, self.y, PAGE_W - MARGIN_R, self.y, C_BORDER, 0.7)
        self.y -= 8

    def add_title_banner(self, title: str, subtitle: str = ""):
        wrapped = _wrap_text(title, CONTENT_W - 28, 15.0, "F2")
        sub_wrapped = _wrap_text(subtitle, CONTENT_W - 28, 9.2, "F3") if subtitle else []
        line_h = 19.5
        sub_lh = 13.0
        box_h = len(wrapped) * line_h + (len(sub_wrapped) * sub_lh + 6 if sub_wrapped else 0) + 22.0
        self.ensure_space(box_h + 12)
        y_top = self.y
        self._rect_fill(MARGIN_L, y_top - box_h, CONTENT_W, box_h, C_NAVY)
        self._rect_fill(MARGIN_L, y_top - box_h, CONTENT_W, 3.0, C_SKY)
        ty = y_top - 12 - 13
        for ln in wrapped:
            self._draw_text(MARGIN_L + 14, ty, ln, "F2", 15.0, C_WHITE)
            ty -= line_h
        if sub_wrapped:
            ty -= 3
            for ln in sub_wrapped:
                self._draw_text(MARGIN_L + 14, ty, ln, "F3", 9.2, (215 / 255, 228 / 255, 242 / 255))
                ty -= sub_lh
        self.y = y_top - box_h - 12

    def add_heading(self, level: int, text: str):
        cfg = {
            1: (13.5, 17.5, C_NAVY, True, 14, 6),
            2: (11.8, 15.5, C_NAVY, True, 13, 5),
            3: (10.3, 14.0, C_AQUA, False, 10, 4),
            4: (9.5, 13.0, C_SKY, False, 8, 3),
        }
        fs, lh, col, underline, sb, sa = cfg.get(level, cfg[4])
        wrapped = _wrap_text(text, CONTENT_W, fs, "F2")
        total_h = sb + len(wrapped) * lh + sa + (4 if underline else 0)
        self.ensure_space(total_h + 30)
        self.y -= sb
        for ln in wrapped:
            self._draw_text(MARGIN_L, self.y - fs, ln, "F2", fs, col)
            self.y -= lh
        if underline:
            self._line(MARGIN_L, self.y + 2, PAGE_W - MARGIN_R, self.y + 2, C_AQUA if level == 2 else C_NAVY, 0.9)
            self.y -= 3
        self.y -= sa

    def add_paragraph(
        self,
        text: str,
        font_key: str = "F1",
        font_size: float = 9.2,
        indent: float = 0.0,
        bullet: str = "",
        color=None,
        align: str = "left",
        space_after: float = 4.0,
    ):
        col = color or C_DARK
        lh = font_size * 1.42
        avail_w = CONTENT_W - indent - (10.0 if bullet else 0.0)
        wrapped = _wrap_text(text, avail_w, font_size, font_key)
        for idx, ln in enumerate(wrapped):
            self.ensure_space(lh + 2)
            if idx == 0 and bullet:
                self._draw_text(MARGIN_L + indent, self.y - font_size, bullet, "F2", font_size, C_AQUA)
            x_pos = MARGIN_L + indent + (10.0 if bullet else 0.0)
            if align == "center":
                lw = _estimate_width(ln, font_size, font_key)
                x_pos = MARGIN_L + max(0.0, (CONTENT_W - lw) / 2.0)
            self._draw_text(x_pos, self.y - font_size, ln, font_key, font_size, col)
            self.y -= lh
        self.y -= space_after

    def add_image(self, img_path: Path, caption: str = "", max_w: float = None, max_h: float = 415.0):
        """Embed a high-resolution PNG/JPEG image centered with its academic caption kept together."""
        key = str(img_path.resolve())
        if key in self._img_cache:
            im_name, px_w, px_h = self._img_cache[key]
        else:
            loaded = _load_image_for_pdf(img_path)
            if loaded is None:
                if caption:
                    self.add_callout([f"[Gambar tidak ditemukan: {img_path.name}] {caption}"])
                return
            px_w, px_h, comp_bytes, flt = loaded
            im_name = f"Im{len(self.images) + 1}"
            self.images.append((im_name, px_w, px_h, comp_bytes, flt))
            self._img_cache[key] = (im_name, px_w, px_h)

        target_max_w = min(max_w or CONTENT_W, CONTENT_W)
        aspect = px_h / max(float(px_w), 1.0)
        draw_w = target_max_w
        draw_h = draw_w * aspect
        if draw_h > max_h:
            draw_h = max_h
            draw_w = draw_h / max(aspect, 1e-6)

        cap_fs = 8.2
        cap_lh = 11.4
        cap_lines = _wrap_text(caption, CONTENT_W - 16, cap_fs, "F3") if caption else []
        cap_h = (len(cap_lines) * cap_lh + 6.0) if cap_lines else 0.0
        total_h = draw_h + cap_h + 14.0

        self.ensure_space(total_h)
        self.y -= 4.0
        x_img = MARGIN_L + (CONTENT_W - draw_w) / 2.0
        y_img = self.y - draw_h

        if im_name not in self.cur_imgs:
            self.cur_imgs.append(im_name)

        self._cmd(f"q {draw_w:.2f} 0 0 {draw_h:.2f} {x_img:.2f} {y_img:.2f} cm /{im_name} Do Q")
        self.y = y_img - 6.0

        if cap_lines:
            for ln in cap_lines:
                lw = _estimate_width(ln, cap_fs, "F3")
                cx = MARGIN_L + max(0.0, (CONTENT_W - lw) / 2.0)
                self._draw_text(cx, self.y - cap_fs, ln, "F3", cap_fs, C_MUTED)
                self.y -= cap_lh
        self.y -= 8.0

    def add_callout(self, q_lines: List[str]):
        fs = 8.8
        lh = 12.6
        all_wrapped = []
        for ql in q_lines:
            if ql.strip():
                all_wrapped.extend(_wrap_text(ql, CONTENT_W - 22, fs, "F1"))
        if not all_wrapped:
            return
        box_h = len(all_wrapped) * lh + 12.0
        self.ensure_space(box_h + 8)
        y_top = self.y
        self._rect_fill(MARGIN_L, y_top - box_h, CONTENT_W, box_h, C_LIGHT_BLUE)
        self._rect_fill(MARGIN_L, y_top - box_h, 3.0, box_h, C_SKY)
        ty = y_top - 6 - fs
        for ln in all_wrapped:
            self._draw_text(MARGIN_L + 11, ty, ln, "F1", fs, C_NAVY)
            ty -= lh
        self.y = y_top - box_h - 8

    def add_code_block(self, code_lines: List[str], lang: str = ""):
        fs = 7.5
        lh = 10.3
        max_chars = int((CONTENT_W - 18) / (fs * 0.60))
        expanded = []
        for cl in code_lines:
            s = _sanitize_winansi(cl)
            if not s:
                expanded.append(" ")
            else:
                while len(s) > max_chars:
                    expanded.append(s[:max_chars])
                    s = s[max_chars:]
                expanded.append(s)

        if lang:
            self.ensure_space(16)
            self._rect_fill(MARGIN_L, self.y - 13, CONTENT_W, 13, C_BORDER)
            self._draw_text(MARGIN_L + 8, self.y - 10, f"[{lang.upper()}]", "F2", 7.2, C_DARK)
            self.y -= 13

        for ln in expanded:
            self.ensure_space(lh + 2)
            self._rect_fill(MARGIN_L, self.y - lh, CONTENT_W, lh, C_CODE_BG)
            self._rect_fill(MARGIN_L, self.y - lh, 2.0, lh, C_MUTED)
            self._draw_text(MARGIN_L + 8, self.y - fs - 1.5, ln, "F4", fs, C_DARK)
            self.y -= lh
        self.y -= 7

    def add_table(self, headers: List[str], rows: List[List[str]]):
        n_cols = max(len(headers), max((len(r) for r in rows), default=1))
        if n_cols >= 11:
            fs = 6.2
        elif n_cols >= 9:
            fs = 6.8
        elif n_cols >= 7:
            fs = 7.3
        else:
            fs = 8.0
        lh = fs * 1.32
        pad_x = 3.8
        pad_y = 3.5

        col_weights = [max(len(_strip_md(str(headers[c]))) if c < len(headers) else 4, 4) for c in range(n_cols)]
        for r in rows[:50]:
            for c in range(min(len(r), n_cols)):
                col_weights[c] = max(col_weights[c], min(len(_strip_md(str(r[c]))), 30))
        w_sum = sum(col_weights) or 1
        col_ws = [max(CONTENT_W * (w / w_sum), 30.0) for w in col_weights]
        scale = CONTENT_W / sum(col_ws)
        col_ws = [w * scale for w in col_ws]

        def _row_wrapped(cells: List[str], fkey: str):
            wrapped_cols = []
            max_lines = 1
            for c in range(n_cols):
                txt = cells[c] if c < len(cells) else ""
                wl = _wrap_text(txt, max(col_ws[c] - 2 * pad_x, 12.0), fs, fkey)
                wrapped_cols.append(wl)
                max_lines = max(max_lines, len(wl))
            return wrapped_cols, max_lines * lh + 2 * pad_y

        hdr_wrapped, hdr_h = _row_wrapped(headers, "F2")

        def _draw_row(wrapped_cols: list, row_h: float, bg_rgb, fg_rgb, fkey: str, is_header: bool = False):
            y_top = self.y
            y_bot = y_top - row_h
            self._rect_fill(MARGIN_L, y_bot, CONTENT_W, row_h, bg_rgb)
            # Clean booktabs-style horizontal rules (no vertical grid clutter)
            self._line(
                MARGIN_L,
                y_bot,
                MARGIN_L + CONTENT_W,
                y_bot,
                C_NAVY if is_header else C_BORDER,
                0.8 if is_header else 0.35,
            )
            cx = MARGIN_L
            for c in range(n_cols):
                ty = y_top - pad_y - fs
                for ln in wrapped_cols[c]:
                    self._draw_text(cx + pad_x, ty, ln, fkey, fs, fg_rgb)
                    ty -= lh
                cx += col_ws[c]
            self.y = y_bot

        first_h = _row_wrapped(rows[0], "F1")[1] if rows else 0.0
        self.ensure_space(hdr_h + first_h + 6)
        self._line(MARGIN_L, self.y, MARGIN_L + CONTENT_W, self.y, C_NAVY, 1.0)
        _draw_row(hdr_wrapped, hdr_h, C_NAVY, C_WHITE, "F2", is_header=True)

        for r_idx, r in enumerate(rows):
            rw, rh = _row_wrapped(r, "F1")
            if self.y - rh < MARGIN_B:
                self._new_page()
                self._line(MARGIN_L, self.y, MARGIN_L + CONTENT_W, self.y, C_NAVY, 1.0)
                _draw_row(hdr_wrapped, hdr_h, C_NAVY, C_WHITE, "F2", is_header=True)
            bg = C_ZEBRA if r_idx % 2 == 1 else C_WHITE
            _draw_row(rw, rh, bg, C_DARK, "F1", is_header=False)

        self._line(MARGIN_L, self.y, MARGIN_L + CONTENT_W, self.y, C_NAVY, 1.0)
        self.y -= 9

    def save(self, output_pdf: Path):
        total_pages = len(self.pages)
        final_streams = []
        for idx, ops in enumerate(self.pages, 1):
            deco = []
            # Running Header
            hw = _estimate_width(self.header_label, 7.5, "F3")
            hx = max(MARGIN_L, PAGE_W - MARGIN_R - hw)
            deco.append(f"{C_MUTED[0]:.3f} {C_MUTED[1]:.3f} {C_MUTED[2]:.3f} rg".encode("ascii"))
            deco.append(
                b"BT /F3 7.50 Tf "
                + f"{hx:.2f} {PAGE_H - 30:.2f} Td ".encode("ascii")
                + _pdf_str_bytes(self.header_label)
                + b" Tj ET"
            )
            deco.append(
                f"{C_BORDER[0]:.3f} {C_BORDER[1]:.3f} {C_BORDER[2]:.3f} RG 0.50 w "
                f"{MARGIN_L:.2f} {PAGE_H - 35:.2f} m {PAGE_W - MARGIN_R:.2f} {PAGE_H - 35:.2f} l S".encode("ascii")
            )
            # Running Footer
            ftxt = f"Halaman {idx} dari {total_pages}"
            fw = _estimate_width(ftxt, 7.8, "F1")
            fx = (PAGE_W - fw) / 2.0
            deco.append(
                f"{C_BORDER[0]:.3f} {C_BORDER[1]:.3f} {C_BORDER[2]:.3f} RG 0.50 w "
                f"{MARGIN_L:.2f} {34:.2f} m {PAGE_W - MARGIN_R:.2f} {34:.2f} l S".encode("ascii")
            )
            deco.append(f"{C_MUTED[0]:.3f} {C_MUTED[1]:.3f} {C_MUTED[2]:.3f} rg".encode("ascii"))
            deco.append(
                b"BT /F1 7.80 Tf "
                + f"{fx:.2f} {22:.2f} Td ".encode("ascii")
                + _pdf_str_bytes(ftxt)
                + b" Tj ET"
            )
            stream_raw = b"\n".join(deco + ops)
            final_streams.append(zlib.compress(stream_raw, level=6))

        # Assemble PDF 1.4 objects
        # Obj 1: Catalog, Obj 2: Pages, Obj 3..7: Fonts (F1..F5)
        # Obj 8..(8+n_img-1): Image XObjects
        # Obj (8+n_img)..: Page + Content pairs
        objects = []
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")

        n_imgs = len(self.images)
        img_obj_map = {}
        for idx_im, (im_name, _, _, _, _) in enumerate(self.images):
            img_obj_map[im_name] = 8 + idx_im

        base_page_obj = 8 + n_imgs
        page_obj_nums = [base_page_obj + p_idx * 2 for p_idx in range(total_pages)]

        kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)
        objects.append(f"<< /Type /Pages /Kids [{kids_str}] /Count {total_pages} >>".encode("ascii"))

        # Standard Type1 fonts with WinAnsiEncoding
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold /Encoding /WinAnsiEncoding >>")

        # Image XObjects
        for im_name, px_w, px_h, comp_bytes, flt in self.images:
            im_obj = (
                f"<< /Type /XObject /Subtype /Image /Width {px_w} /Height {px_h} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter {flt} "
                f"/Length {len(comp_bytes)} >>\nstream\n".encode("ascii")
                + comp_bytes
                + b"\nendstream"
            )
            objects.append(im_obj)

        font_res = b"<< /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R >>"
        for p_idx, comp in enumerate(final_streams):
            content_obj_num = base_page_obj + p_idx * 2 + 1
            used_imgs = self.page_images[p_idx]
            if used_imgs:
                xobj_entries = " ".join(f"/{nm} {img_obj_map[nm]} 0 R" for nm in used_imgs)
                xobj_res = f" /XObject << {xobj_entries} >>".encode("ascii")
            else:
                xobj_res = b""
            page_dict = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W:.2f} {PAGE_H:.2f}] "
                f"/Resources << /Font ".encode("ascii")
                + font_res
                + xobj_res
                + f" >> /Contents {content_obj_num} 0 R >>".encode("ascii")
            )
            objects.append(page_dict)
            content_obj = (
                f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + comp
                + b"\nendstream"
            )
            objects.append(content_obj)

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for obj_num, obj_body in enumerate(objects, 1):
            offsets.append(len(out))
            out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
            out.extend(obj_body)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )

        output_pdf = Path(output_pdf)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        output_pdf.write_bytes(bytes(out))


def markdown_to_pdf(
    md_text: str,
    output_pdf: Path,
    header_label: str = "CIS_Pekalongan — Dokumentasi Teknis & Evaluasi Model",
    image_base_dir: Optional[Path] = None,
) -> None:
    """Convert Markdown text into a publication-grade A4 PDF 1.4 document with embedded figures."""
    pdf = _PDFBuilder(header_label=header_label)
    lines = md_text.splitlines()
    i = 0
    n = len(lines)
    first_h1 = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.lower() in ("<!-- pagebreak -->", "\\pagebreak"):
            pdf._new_page()
            i += 1
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\((.+)\)$", stripped)
        if m_img:
            cap_txt = m_img.group(1).strip()
            raw_path = m_img.group(2).strip()
            img_p = Path(raw_path)
            if not img_p.is_absolute() and image_base_dir is not None:
                img_p = Path(image_base_dir) / img_p
            if img_p.exists():
                pdf.add_image(img_p, caption=cap_txt)
            elif cap_txt:
                pdf.add_callout([f"[Gambar tidak ditemukan: {raw_path}] {cap_txt}"])
            i += 1
            continue

        if re.match(r"^-{3,}$", stripped) or re.match(r"^\*{3,}$", stripped):
            pdf.add_hr()
            i += 1
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            pdf.add_code_block(code_lines, lang=lang)
            continue

        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1].strip()):
            def _split_row(row_str: str) -> List[str]:
                s = row_str.strip()
                if s.startswith("|"):
                    s = s[1:]
                if s.endswith("|"):
                    s = s[:-1]
                return [c.strip() for c in s.split("|")]

            headers = _split_row(stripped)
            i += 2
            t_rows = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                t_rows.append(_split_row(lines[i]))
                i += 1
            pdf.add_table(headers, t_rows)
            continue

        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            pdf.add_callout(q_lines)
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            htxt = m_h.group(2).strip()
            if lvl == 1 and not first_h1:
                first_h1 = True
                pdf.add_title_banner(htxt)
            else:
                pdf.add_heading(lvl, htxt)
            i += 1
            continue

        m_b = re.match(r"^(\s*)[-*•]\s+(.*)$", line)
        if m_b:
            indent_lvl = len(m_b.group(1)) // 2
            btxt = m_b.group(2).strip()
            pdf.add_paragraph(
                btxt,
                font_key="F1",
                font_size=9.0,
                indent=10.0 + indent_lvl * 12.0,
                bullet="-" if indent_lvl > 0 else "\u2022",
            )
            i += 1
            continue

        m_n = re.match(r"^(\s*)(\d+\.)\s+(.*)$", line)
        if m_n:
            indent_lvl = len(m_n.group(1)) // 2
            num_lbl = m_n.group(2)
            ntxt = m_n.group(3).strip()
            pdf.add_paragraph(f"{num_lbl} {ntxt}", font_key="F1", font_size=9.0, indent=10.0 + indent_lvl * 12.0)
            i += 1
            continue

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
        pdf.add_paragraph(" ".join(para_lines), font_key="F1", font_size=9.2)

    pdf.save(output_pdf)
