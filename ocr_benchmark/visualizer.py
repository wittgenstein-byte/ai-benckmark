"""Visual diff renderer: diff_images/<model>/{all_pages,worst_10,annotated_pages} + PNG & HTML diffs."""

from __future__ import annotations

import html
import shutil
import unicodedata
from pathlib import Path
from typing import Any

from ocr_benchmark._png import encode_rgb_png
from ocr_benchmark.bbox_overlay import (
    build_annotated_boxes,
    render_annotated_document_pil,
    save_annotated_document_png,
)
from ocr_benchmark.metrics import (
    Opcode,
    PageEvalMetrics,
    char_edit_distance_and_opcodes,
    classify_relocated_opcodes,
)
from ocr_benchmark.normalize import normalize_thai_ocr_text
from ocr_benchmark.table_parser import flatten_document_for_eval

_THAI_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/tlwg/Loma.otf",
    "/usr/share/fonts/truetype/tlwg/Loma.ttf",
    "/usr/share/fonts/thai-scalable/Loma.otf",
    "/usr/share/fonts/thai-scalable/Loma.ttf",
    "/usr/share/fonts/truetype/tlwg/Waree.ttf",
    "/usr/share/fonts/thai-scalable/Waree.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "/usr/share/fonts/thai-scalable/Garuda.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/leelawui.ttf",
    "C:/Windows/Fonts/cordia.ttc",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSansThai.ttf",
    "/usr/share/fonts/google-noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThaiUI-Regular.ttf",
)

_LATIN_FONT_CANDIDATES = (
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/opentype/tlwg/Loma.otf",
    "C:/Windows/Fonts/tahoma.ttf",
)


def sanitize_slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in name)


def build_diff_spans(gt_norm: str, pred_norm: str, opcodes: list[Opcode]) -> list[dict[str, str]]:
    """Build structured relocation-aware diff spans for PNG, HTML, and Web UI Diff Inspector."""
    spans, _ = classify_relocated_opcodes(gt_norm, pred_norm, opcodes)
    return spans


def _load_default_font(ImageFont: Any, size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _find_latin_font(size: int) -> Any:
    from PIL import ImageFont  # type: ignore

    for candidate in _LATIN_FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return _load_default_font(ImageFont, size)


def _find_font_pair(size: int) -> tuple[Any, Any | None]:
    """Return `(thai_font, latin_fallback_font)` so Thai-only fonts never render ASCII as tofu."""
    from PIL import ImageFont  # type: ignore

    for candidate in _THAI_FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                font = ImageFont.truetype(candidate, size=size)
                thai_only = "NotoSansThai" in candidate or "DroidSansThai" in candidate
                return font, (_find_latin_font(size) if thai_only else None)
            except Exception:
                continue
    return _load_default_font(ImageFont, size), None


def _find_thai_font(size: int) -> Any:
    font, _ = _find_font_pair(size)
    return font


def _split_script_runs(text: str) -> list[tuple[bool, str]]:
    """Split text into contiguous `(is_thai, substring)` runs for mixed-font rendering."""
    if not text:
        return []
    runs: list[tuple[bool, str]] = []
    cur_thai = "\u0e00" <= text[0] <= "\u0e7f"
    buf = [text[0]]
    for ch in text[1:]:
        is_th = "\u0e00" <= ch <= "\u0e7f"
        if is_th == cur_thai:
            buf.append(ch)
        else:
            runs.append((cur_thai, "".join(buf)))
            cur_thai = is_th
            buf = [ch]
    runs.append((cur_thai, "".join(buf)))
    return runs


def _measure_text_width(draw: Any, text: str, font_thai: Any, font_latin: Any | None = None) -> int:
    if font_latin is None:
        bbox = draw.textbbox((0, 0), text, font=font_thai)
        return max(0, int(bbox[2] - bbox[0]))
    total = 0
    for is_th, seg in _split_script_runs(text):
        fnt = font_thai if is_th else font_latin
        bbox = draw.textbbox((0, 0), seg, font=fnt)
        total += max(0, int(bbox[2] - bbox[0]))
    return total


def _draw_text_mixed(
    draw: Any,
    xy: tuple[int, int],
    text: str,
    fill: tuple[int, int, int],
    font_thai: Any,
    font_latin: Any | None = None,
) -> None:
    if font_latin is None:
        draw.text(xy, text, fill=fill, font=font_thai)
        return
    x, y = xy
    for is_th, seg in _split_script_runs(text):
        fnt = font_thai if is_th else font_latin
        draw.text((x, y), seg, fill=fill, font=fnt)
        bbox = draw.textbbox((0, 0), seg, font=fnt)
        x += max(0, int(bbox[2] - bbox[0]))


def _render_fallback_png(
    out_path: Path,
    opcodes: list[Opcode],
    gt_len: int,
    pred_len: int,
) -> None:
    """Create a valid RGB PNG error-heatmap card using pure Python stdlib."""
    width, height = 640, 320
    bg = bytes((248, 250, 252))
    header = bytes((15, 23, 42))
    border = bytes((203, 213, 225))
    col_eq = bytes((34, 197, 94))
    col_del = bytes((239, 68, 68))
    col_sub = bytes((249, 115, 22))
    col_ins = bytes((234, 179, 8))

    bar_w = width - 64
    total_units = max(1, sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in opcodes))
    bar_colors: list[bytes] = [col_eq] * bar_w
    cursor = 0
    for tag, i1, i2, j1, j2 in opcodes:
        span = max(i2 - i1, j2 - j1)
        px_span = max(1, round((span / total_units) * bar_w)) if span > 0 else 0
        color = col_eq if tag == "equal" else (col_del if tag == "delete" else (col_sub if tag == "replace" else col_ins))
        end = min(bar_w, cursor + px_span)
        for x in range(cursor, end):
            bar_colors[x] = color
        cursor = end

    rows: list[bytes] = []
    for y in range(height):
        if y < 44:
            rows.append(header * width)
        elif y in {44, height - 1}:
            rows.append(border * width)
        elif 96 <= y <= 184:
            row = bytearray(bg * 32)
            for c in bar_colors:
                row.extend(c)
            row.extend(bg * (width - 32 - bar_w))
            rows.append(bytes(row))
        elif 216 <= y <= 246:
            row = bytearray(bg * 32)
            gt_px = min(bar_w, max(8, int(bar_w * (gt_len / max(gt_len, pred_len, 1)))))
            row.extend(bytes((59, 130, 246)) * gt_px)
            row.extend(bg * (width - 32 - gt_px))
            rows.append(bytes(row))
        else:
            rows.append(bg * width)

    out_path.write_bytes(encode_rgb_png(width, height, rows))


_THAI_COMBINING_MARKS = frozenset(
    "\u0e31\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e3a"
    "\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d\u0e4e"
)


def _split_thai_wrap_chunks(text: str, target_len: int = 12) -> list[str]:
    """Split text into wrap chunks without detaching Thai/Unicode combining marks."""
    clusters: list[str] = []
    for ch in text:
        if clusters and (ch in _THAI_COMBINING_MARKS or unicodedata.combining(ch) != 0):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    chunks: list[str] = []
    buf = ""
    for cl in clusters:
        if buf and len(buf) + len(cl) > target_len:
            chunks.append(buf)
            buf = cl
        else:
            buf += cl
    if buf:
        chunks.append(buf)
    return chunks


def _draw_highlighted_tokens(
    draw: Any,
    tokens: list[tuple[str, str]],
    font: Any,
    x_start: int,
    y_start: int,
    max_width: int,
    max_y: int,
    font_latin: Any | None = None,
) -> int:
    """Draw colored inline character/span tokens with automatic line wrapping."""
    x = x_start
    y = y_start
    line_h = 28

    palette = {
        "equal": (None, (20, 83, 45)),
        "delete": ((254, 202, 202), (153, 27, 27)),
        "replace": ((254, 215, 170), (154, 52, 18)),
        "insert": ((254, 240, 138), (133, 77, 14)),
        "relocated": ((219, 234, 254), (30, 64, 175)),
    }

    for op, text in tokens:
        if not text:
            continue
        fill_bg, fill_fg = palette.get(op, (None, (15, 23, 42)))
        chunks = _split_thai_wrap_chunks(text, target_len=12)
        for chunk in chunks:
            w = max(4, _measure_text_width(draw, chunk, font, font_latin))
            if x + w > x_start + max_width:
                x = x_start
                y += line_h
                if y + line_h > max_y:
                    _draw_text_mixed(
                        draw,
                        (x_start, max_y - line_h),
                        "... (truncated in PNG; see HTML diff for full page)",
                        (100, 116, 139),
                        font,
                        font_latin,
                    )
                    return max_y
            if fill_bg is not None:
                draw.rectangle([x - 1, y + 1, x + w + 1, y + line_h - 3], fill=fill_bg)
            _draw_text_mixed(draw, (x, y), chunk, fill_fg, font, font_latin)
            x += w
    return y + line_h


def _render_pillow_png(
    out_path: Path,
    source_image_path: Path,
    model_name: str,
    page_metrics: PageEvalMetrics,
    spans: list[dict[str, str]],
    annotated_boxes: list[dict[str, Any]],
    model_p95_ms: float | None = None,
) -> None:
    from PIL import Image, ImageDraw  # type: ignore

    canvas_w, canvas_h = 1800, 1180
    img = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    font_title, font_title_latin = _find_font_pair(22)
    font_sub, font_sub_latin = _find_font_pair(16)
    font_body, font_body_latin = _find_font_pair(17)

    # Top header bar with Track 1 & Track 2 summary
    draw.rectangle([0, 0, canvas_w, 78], fill=(15, 23, 42))
    p95_txt = f" | p95: {model_p95_ms:.1f}ms" if model_p95_ms is not None else ""
    teds_txt = (
        f" | TEDS: {page_metrics.teds * 100:.1f}%"
        if page_metrics.teds is not None
        else (
            f" | TblValid: {'OK' if page_metrics.pred_table_valid else 'ERR'}"
            if page_metrics.pred_table_count > 0
            else ""
        )
    )
    title = f"Model: {model_name}   |   {page_metrics.config_name} / {page_metrics.doc_id}"
    stats = (
        f"CER: {page_metrics.cer * 100:.2f}%  |  Word F1: {page_metrics.word_f1 * 100:.1f}%  |  "
        f"WER: {page_metrics.thai_wer * 100:.1f}%  |  "
        f"TrueDel: {page_metrics.true_deletions}  Reloc: {page_metrics.relocated_chars}  "
        f"Sub: {page_metrics.substitutions}  Ins: {page_metrics.insertions}{teds_txt}  |  "
        f"Page: {page_metrics.latency_ms:.1f}ms{p95_txt}"
    )
    _draw_text_mixed(draw, (24, 12), title, (248, 250, 252), font_title, font_title_latin)
    _draw_text_mixed(draw, (24, 44), stats, (148, 163, 184), font_sub, font_sub_latin)

    # Left panel: source image with colored bounding-box & polygon overlays
    draw.rectangle([20, 96, 864, 1140], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    _draw_text_mixed(
        draw,
        (34, 104),
        "Document Overlay — Green=OK | Orange=Misread | Red=Missed | Blue=Relocated",
        (51, 65, 85),
        font_sub,
        font_sub_latin,
    )
    if source_image_path.exists():
        try:
            annotated_thumb = render_annotated_document_pil(
                source_image_path,
                annotated_boxes,
                target_size=(820, 995),
            )
            img.paste(annotated_thumb, (32, 134))
        except Exception:
            _draw_text_mixed(draw, (34, 150), "[Unable to decode source image]", (185, 28, 28), font_body, font_body_latin)

    # Right top panel: Ground Truth with missed / relocated / misread highlights
    draw.rectangle([884, 96, 1780, 604], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    _draw_text_mixed(
        draw,
        (898, 104),
        "Ground Truth — Red=Missed | Orange=Misread | Blue=Relocated in Table",
        (30, 41, 59),
        font_sub,
        font_sub_latin,
    )
    gt_tokens: list[tuple[str, str]] = []
    for sp in spans:
        op = sp["op"]
        g_txt = sp.get("gt", "")
        if not g_txt:
            continue
        if op == "delete":
            gt_tokens.append(("delete", g_txt))
        elif op == "relocated_del":
            gt_tokens.append(("relocated", g_txt))
        elif op == "replace":
            gt_tokens.append(("replace", g_txt))
        elif op == "equal":
            gt_tokens.append(("equal", g_txt))
    _draw_highlighted_tokens(draw, gt_tokens, font_body, 900, 136, 864, 594, font_latin=font_body_latin)

    # Right bottom panel: OCR output with inline highlights + true missing / relocated badges
    draw.rectangle([884, 620, 1780, 1140], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    _draw_text_mixed(
        draw,
        (898, 628),
        "OCR Output — Green=OK | Orange=Wrong | Yellow=Extra | Blue=Relocated | Red=[Missing]",
        (30, 41, 59),
        font_sub,
        font_sub_latin,
    )
    pred_tokens: list[tuple[str, str]] = []
    for sp in spans:
        op = sp["op"]
        g_txt = sp.get("gt", "")
        p_txt = sp.get("pred", "")
        if op == "equal":
            pred_tokens.append(("equal", p_txt))
        elif op == "replace":
            pred_tokens.append(("replace", p_txt))
        elif op == "insert":
            pred_tokens.append(("insert", p_txt))
        elif op == "relocated_ins":
            pred_tokens.append(("relocated", p_txt))
        elif op == "relocated_del":
            snippet = g_txt if len(g_txt) <= 18 else g_txt[:15] + "..."
            pred_tokens.append(("relocated", f"[สลับ:{snippet}]"))
        elif op == "delete":
            if not g_txt.strip():
                continue
            snippet = g_txt if len(g_txt) <= 18 else g_txt[:15] + "..."
            pred_tokens.append(("delete", f"[ตก:{snippet}]"))
    _draw_highlighted_tokens(draw, pred_tokens, font_body, 900, 660, 864, 1128, font_latin=font_body_latin)

    img.save(out_path, format="PNG")


def _render_html_diff(
    out_path: Path,
    source_image_path: Path,
    annotated_path: Path,
    model_name: str,
    page_metrics: PageEvalMetrics,
    spans: list[dict[str, str]],
) -> None:
    pred_parts: list[str] = []
    gt_parts: list[str] = []
    for sp in spans:
        op = sp["op"]
        g = html.escape(sp.get("gt", ""))
        p = html.escape(sp.get("pred", ""))
        if op == "equal":
            gt_parts.append(f'<span class="eq">{g}</span>')
            pred_parts.append(f'<span class="eq">{p}</span>')
        elif op == "delete":
            gt_parts.append(f'<span class="del" title="ตกหล่นจริง">{g}</span>')
            if sp.get("gt", "").strip():
                pred_parts.append(f'<span class="del-badge" title="ตกหล่นจริง">[ตกหล่น: {g}]</span>')
        elif op == "relocated_del":
            gt_parts.append(f'<span class="reloc" title="อ่านได้ครบแต่อยู่คนละพิกัดตาราง">{g}</span>')
            pred_parts.append(f'<span class="reloc-badge" title="อ่านได้ครบแต่อยู่คนละพิกัดตาราง">[สลับตำแหน่ง: {g}]</span>')
        elif op == "relocated_ins":
            pred_parts.append(f'<span class="reloc" title="ข้อความถูกต้อง (สลับพิกัดตาราง)">{p}</span>')
        elif op == "insert":
            pred_parts.append(f'<span class="ins" title="อ่านเกิน">{p}</span>')
        else:
            gt_parts.append(f'<span class="sub" title="อ่านเพี้ยน">{g}</span>')
            pred_parts.append(f'<span class="sub" title="เดิม: {g}">{p}</span>')

    safe_model = sanitize_slug(model_name)
    rel_annotated = f"../../diff_images/{safe_model}/annotated_pages/{annotated_path.name}"
    teds_html = (
        f" | TEDS: {page_metrics.teds * 100:.1f}%"
        if page_metrics.teds is not None
        else (
            f" | Table Valid: {'PASS' if page_metrics.pred_table_valid else 'FAIL'}"
            if page_metrics.pred_table_count > 0
            else " | TEDS: N/A (Flat GT)"
        )
    )

    doc = f"""<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<title>{html.escape(model_name)} - {html.escape(page_metrics.doc_id)}</title>
<style>
  body {{ font-family: 'Noto Sans Thai', Tahoma, sans-serif; margin: 16px; background: #f8fafc; color: #0f172a; }}
  .bar {{ background: #0f172a; color: #f8fafc; padding: 12px 16px; border-radius: 8px; margin-bottom: 12px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px; line-height: 1.75; }}
  .eq {{ color: #14532d; }}
  .del {{ background: #fecaca; color: #991b1b; padding: 1px 2px; border-radius: 3px; }}
  .del-badge {{ background: #fee2e2; color: #b91c1c; border: 1px dashed #ef4444; padding: 0 4px; border-radius: 4px; font-size: 0.9em; }}
  .reloc {{ background: #dbeafe; color: #1e40af; padding: 1px 2px; border-radius: 3px; }}
  .reloc-badge {{ background: #eff6ff; color: #1d4ed8; border: 1px dashed #3b82f6; padding: 0 4px; border-radius: 4px; font-size: 0.9em; }}
  .sub {{ background: #fed7aa; color: #9a3412; padding: 1px 2px; border-radius: 3px; }}
  .ins {{ background: #fef08a; color: #854d0e; padding: 1px 2px; border-radius: 3px; }}
  img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; }}
</style>
</head>
<body>
  <div class="bar">
    <strong>{html.escape(model_name)}</strong> | {html.escape(page_metrics.config_name)} / {html.escape(page_metrics.doc_id)}
    | CER: {page_metrics.cer * 100:.2f}% | Word F1: {page_metrics.word_f1 * 100:.1f}%
    | TrueDel: {page_metrics.true_deletions} Reloc: {page_metrics.relocated_chars} Sub: {page_metrics.substitutions} Ins: {page_metrics.insertions}
    {html.escape(teds_html)} | Latency: {page_metrics.latency_ms:.1f} ms
  </div>
  <div class="grid">
    <div class="card">
      <h3>ภาพเอกสารจริงพร้อมกรอบสี (เขียว=ถูก | ส้ม=เพี้ยน | แดง=ตกหล่น | ฟ้า=สลับตำแหน่ง)</h3>
      <img src="{html.escape(rel_annotated)}" alt="Annotated document overlay">
      <p style="font-size:0.82em;color:#64748b;">Source: {html.escape(str(source_image_path))}</p>
    </div>
    <div>
      <div class="card" style="margin-bottom:12px;"><h3>Ground Truth (human_verified)</h3><div>{''.join(gt_parts)}</div></div>
      <div class="card"><h3>ผล OCR (ไฮไลต์รายตัวอักษร)</h3><div>{''.join(pred_parts)}</div></div>
    </div>
  </div>
</body>
</html>"""
    out_path.write_text(doc, encoding="utf-8")


def render_page_diff_artifacts(
    run_dir: Path,
    model_name: str,
    sample_index: int,
    source_image_path: Path,
    page_metrics: PageEvalMetrics,
    gt_raw: str,
    pred_raw: str,
    gt_norm: str | None = None,
    pred_norm: str | None = None,
    opcodes: list[Opcode] | None = None,
    model_p95_ms: float | None = None,
    pred_boxes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Render side-by-side PNG, full-res annotated document overlay PNG, and HTML diff."""
    safe_model = sanitize_slug(model_name)
    all_pages_dir = run_dir / "diff_images" / safe_model / "all_pages"
    worst_dir = run_dir / "diff_images" / safe_model / "worst_10"
    annotated_dir = run_dir / "diff_images" / safe_model / "annotated_pages"
    html_dir = run_dir / "diff_html" / safe_model
    all_pages_dir.mkdir(parents=True, exist_ok=True)
    worst_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    if gt_norm is None:
        gt_norm = normalize_thai_ocr_text(gt_raw, strip_markup=True)
    if pred_norm is None:
        pred_norm, _ = flatten_document_for_eval(pred_raw, gt_norm=gt_norm)
    if opcodes is None:
        _, _, _, _, opcodes = char_edit_distance_and_opcodes(gt_norm, pred_norm)

    spans = build_diff_spans(gt_norm, pred_norm, opcodes)
    annotated_boxes = build_annotated_boxes(
        source_image_path=source_image_path,
        gt_norm=gt_norm,
        pred_norm=pred_norm,
        spans=spans,
        pred_boxes=pred_boxes,
        true_deletions=page_metrics.true_deletions,
    )

    stem = f"{sample_index:03d}__{sanitize_slug(page_metrics.config_name)}__{sanitize_slug(page_metrics.doc_id)}"
    png_path = all_pages_dir / f"{stem}.png"
    annotated_path = annotated_dir / f"{stem}.png"
    html_path = html_dir / f"{stem}.html"

    save_annotated_document_png(annotated_path, source_image_path, annotated_boxes)

    try:
        from PIL import Image  # type: ignore  # noqa: F401

        _render_pillow_png(
            png_path,
            source_image_path,
            model_name,
            page_metrics,
            spans,
            annotated_boxes,
            model_p95_ms=model_p95_ms,
        )
    except ImportError:
        _render_fallback_png(png_path, opcodes, len(gt_norm), len(pred_norm))

    _render_html_diff(html_path, source_image_path, annotated_path, model_name, page_metrics, spans)

    return {
        "png_path": png_path,
        "annotated_path": annotated_path,
        "html_path": html_path,
        "all_pages_dir": all_pages_dir,
        "worst_dir": worst_dir,
        "spans": spans,
        "annotated_boxes": annotated_boxes,
    }


def populate_worst_k_images(
    run_dir: Path,
    model_name: str,
    records: list[dict[str, Any]],
    k: int = 10,
) -> list[Path]:
    """Copy top-k worst-CER PNG diff cards into `diff_images/<model>/worst_10/`."""
    safe_model = sanitize_slug(model_name)
    worst_dir = run_dir / "diff_images" / safe_model / "worst_10"
    worst_dir.mkdir(parents=True, exist_ok=True)

    for existing in worst_dir.glob("*.png"):
        existing.unlink()

    ranked = sorted(
        [r for r in records if r.get("diff_image_path") and Path(r["diff_image_path"]).exists()],
        key=lambda r: (
            float(r.get("metrics", {}).get("cer", 0.0)),
            int(r.get("metrics", {}).get("char_edits", 0)),
        ),
        reverse=True,
    )[:k]

    copied: list[Path] = []
    for rank_idx, rec in enumerate(ranked, 1):
        src = Path(rec["diff_image_path"])
        cer_pct = float(rec.get("metrics", {}).get("cer", 0.0)) * 100.0
        dest = worst_dir / f"rank{rank_idx:02d}_cer{cer_pct:05.2f}__{src.name}"
        shutil.copy2(src, dest)
        copied.append(dest)
    return copied
