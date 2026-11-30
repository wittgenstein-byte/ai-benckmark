"""Visual diff renderer: mkdir diff_images/<model>/{all_pages,worst_10} + PNG & HTML diffs."""

from __future__ import annotations

import html
import shutil
from pathlib import Path
from typing import Any

from ocr_benchmark._png import encode_rgb_png
from ocr_benchmark.metrics import Opcode, PageEvalMetrics, char_edit_distance_and_opcodes
from ocr_benchmark.normalize import normalize_thai_ocr_text

_THAI_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThaiUI-Regular.ttf",
    "/usr/share/fonts/opentype/tlwg/Loma.otf",
    "/usr/share/fonts/truetype/tlwg/Loma.ttf",
    "/usr/share/fonts/truetype/tlwg/Waree.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "C:/Windows/Fonts/leelawui.ttf",
    "C:/Windows/Fonts/cordia.ttc",
)


def sanitize_slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in name)


def build_diff_spans(gt_norm: str, pred_norm: str, opcodes: list[Opcode]) -> list[dict[str, str]]:
    """Build structured diff spans for HTML rendering and Web UI Diff Inspector."""
    spans: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        gt_slice = gt_norm[i1:i2]
        pred_slice = pred_norm[j1:j2]
        if tag == "equal":
            spans.append({"op": "equal", "gt": gt_slice, "pred": pred_slice})
        elif tag == "delete":
            spans.append({"op": "delete", "gt": gt_slice, "pred": ""})
        elif tag == "insert":
            spans.append({"op": "insert", "gt": "", "pred": pred_slice})
        else:
            spans.append({"op": "replace", "gt": gt_slice, "pred": pred_slice})
    return spans


def _find_thai_font(size: int) -> Any:
    from PIL import ImageFont  # type: ignore

    for candidate in _THAI_FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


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

    # Build character-position bar across x=32..608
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
            # Color ratio summary bar: GT vs Pred length
            row = bytearray(bg * 32)
            gt_px = min(bar_w, max(8, int(bar_w * (gt_len / max(gt_len, pred_len, 1)))))
            row.extend(bytes((59, 130, 246)) * gt_px)
            row.extend(bg * (width - 32 - gt_px))
            rows.append(bytes(row))
        else:
            rows.append(bg * width)

    out_path.write_bytes(encode_rgb_png(width, height, rows))


def _draw_highlighted_tokens(
    draw: Any,
    tokens: list[tuple[str, str]],
    font: Any,
    x_start: int,
    y_start: int,
    max_width: int,
    max_y: int,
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
    }

    for op, text in tokens:
        if not text:
            continue
        fill_bg, fill_fg = palette.get(op, (None, (15, 23, 42)))
        # Split into small chunks for clean wrapping across Thai text
        chunks = [text[i : i + 12] for i in range(0, len(text), 12)]
        for chunk in chunks:
            bbox = draw.textbbox((0, 0), chunk, font=font)
            w = max(4, bbox[2] - bbox[0])
            if x + w > x_start + max_width:
                x = x_start
                y += line_h
                if y + line_h > max_y:
                    draw.text((x_start, max_y - line_h), "... (truncated in PNG; see HTML diff for full page)", fill=(100, 116, 139), font=font)
                    return max_y
            if fill_bg is not None:
                draw.rectangle([x - 1, y + 1, x + w + 1, y + line_h - 3], fill=fill_bg)
            draw.text((x, y), chunk, fill=fill_fg, font=font)
            x += w
    return y + line_h


def _render_pillow_png(
    out_path: Path,
    source_image_path: Path,
    model_name: str,
    page_metrics: PageEvalMetrics,
    gt_norm: str,
    pred_norm: str,
    opcodes: list[Opcode],
    model_p95_ms: float | None = None,
) -> None:
    from PIL import Image, ImageDraw  # type: ignore

    canvas_w, canvas_h = 1800, 1180
    img = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    font_title = _find_thai_font(22)
    font_sub = _find_thai_font(16)
    font_body = _find_thai_font(17)

    # Top header bar
    draw.rectangle([0, 0, canvas_w, 78], fill=(15, 23, 42))
    p95_txt = f" | Model p95: {model_p95_ms:.1f} ms" if model_p95_ms is not None else ""
    title = f"Model: {model_name}   |   {page_metrics.config_name} / {page_metrics.doc_id}"
    stats = (
        f"CER: {page_metrics.cer * 100:.2f}%   |   Char Acc: {page_metrics.char_accuracy_pct:.1f}%   |   "
        f"Thai WER: {page_metrics.thai_wer * 100:.2f}%   |   "
        f"Missing(Del): {page_metrics.deletions}  Sub: {page_metrics.substitutions}  Ins: {page_metrics.insertions}   |   "
        f"Page: {page_metrics.latency_ms:.1f} ms{p95_txt}"
    )
    draw.text((24, 12), title, fill=(248, 250, 252), font=font_title)
    draw.text((24, 44), stats, fill=(148, 163, 184), font=font_sub)

    # Left panel: source image
    draw.rectangle([20, 96, 864, 1140], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((34, 104), "Original Document Page", fill=(51, 65, 85), font=font_sub)
    if source_image_path.exists():
        try:
            with Image.open(source_image_path) as src_im:
                src_rgb = src_im.convert("RGB")
                src_rgb.thumbnail((820, 995))
                img.paste(src_rgb, (32, 134))
        except Exception:
            draw.text((34, 150), "[Unable to decode source image]", fill=(185, 28, 28), font=font_body)

    # Right top panel: Ground Truth with missed chars highlighted red
    draw.rectangle([884, 96, 1780, 604], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((898, 104), "Ground Truth (human_verified) — Red = missed by OCR, Orange = misread", fill=(30, 41, 59), font=font_sub)
    gt_tokens: list[tuple[str, str]] = []
    for tag, i1, i2, _, _ in opcodes:
        gt_slice = gt_norm[i1:i2]
        if not gt_slice:
            continue
        if tag == "delete":
            gt_tokens.append(("delete", gt_slice))
        elif tag == "replace":
            gt_tokens.append(("replace", gt_slice))
        else:
            gt_tokens.append(("equal", gt_slice))
    _draw_highlighted_tokens(draw, gt_tokens, font_body, 900, 136, 864, 594)

    # Right bottom panel: OCR output with inline highlights + missing markers
    draw.rectangle([884, 620, 1780, 1140], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((898, 628), "OCR Prediction — Green=OK | Orange=Wrong | Yellow=Extra | [Missing]=Omitted", fill=(30, 41, 59), font=font_sub)
    pred_tokens: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        gt_slice = gt_norm[i1:i2]
        pred_slice = pred_norm[j1:j2]
        if tag == "equal":
            pred_tokens.append(("equal", pred_slice))
        elif tag == "replace":
            pred_tokens.append(("replace", pred_slice))
        elif tag == "insert":
            pred_tokens.append(("insert", pred_slice))
        elif tag == "delete":
            snippet = gt_slice if len(gt_slice) <= 18 else gt_slice[:15] + "..."
            pred_tokens.append(("delete", f"[ตก:{snippet}]"))
    _draw_highlighted_tokens(draw, pred_tokens, font_body, 900, 660, 864, 1128)

    img.save(out_path, format="PNG")


def _render_html_diff(
    out_path: Path,
    source_image_path: Path,
    model_name: str,
    page_metrics: PageEvalMetrics,
    spans: list[dict[str, str]],
) -> None:
    pred_parts: list[str] = []
    gt_parts: list[str] = []
    for sp in spans:
        op = sp["op"]
        g = html.escape(sp["gt"])
        p = html.escape(sp["pred"])
        if op == "equal":
            gt_parts.append(f'<span class="eq">{g}</span>')
            pred_parts.append(f'<span class="eq">{p}</span>')
        elif op == "delete":
            gt_parts.append(f'<span class="del" title="ตกหล่น">{g}</span>')
            pred_parts.append(f'<span class="del-badge" title="ตกหล่น">[ตกหล่น: {g}]</span>')
        elif op == "insert":
            pred_parts.append(f'<span class="ins" title="อ่านเกิน">{p}</span>')
        else:
            gt_parts.append(f'<span class="sub" title="อ่านเพี้ยน">{g}</span>')
            pred_parts.append(f'<span class="sub" title="เดิม: {g}">{p}</span>')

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
  .sub {{ background: #fed7aa; color: #9a3412; padding: 1px 2px; border-radius: 3px; }}
  .ins {{ background: #fef08a; color: #854d0e; padding: 1px 2px; border-radius: 3px; }}
  img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; }}
</style>
</head>
<body>
  <div class="bar">
    <strong>{html.escape(model_name)}</strong> | {html.escape(page_metrics.config_name)} / {html.escape(page_metrics.doc_id)}
    | CER: {page_metrics.cer * 100:.2f}% | Char Acc: {page_metrics.char_accuracy_pct:.1f}%
    | Del: {page_metrics.deletions} Sub: {page_metrics.substitutions} Ins: {page_metrics.insertions}
    | Latency: {page_metrics.latency_ms:.1f} ms
  </div>
  <div class="grid">
    <div class="card"><h3>ภาพเอกสารต้นฉบับ</h3><p>{html.escape(str(source_image_path))}</p></div>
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
) -> dict[str, Any]:
    """Ensure diff directories exist (`mkdir`) and render side-by-side PNG & HTML diffs."""
    safe_model = sanitize_slug(model_name)
    all_pages_dir = run_dir / "diff_images" / safe_model / "all_pages"
    worst_dir = run_dir / "diff_images" / safe_model / "worst_10"
    html_dir = run_dir / "diff_html" / safe_model
    all_pages_dir.mkdir(parents=True, exist_ok=True)
    worst_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    if gt_norm is None:
        gt_norm = normalize_thai_ocr_text(gt_raw, strip_markup=True)
    if pred_norm is None:
        pred_norm = normalize_thai_ocr_text(pred_raw, strip_markup=True)
    if opcodes is None:
        _, _, _, _, opcodes = char_edit_distance_and_opcodes(gt_norm, pred_norm)

    stem = f"{sample_index:03d}__{sanitize_slug(page_metrics.config_name)}__{sanitize_slug(page_metrics.doc_id)}"
    png_path = all_pages_dir / f"{stem}.png"
    html_path = html_dir / f"{stem}.html"

    try:
        from PIL import Image  # type: ignore  # noqa: F401

        _render_pillow_png(
            png_path,
            source_image_path,
            model_name,
            page_metrics,
            gt_norm,
            pred_norm,
            opcodes,
            model_p95_ms=model_p95_ms,
        )
    except ImportError:
        _render_fallback_png(png_path, opcodes, len(gt_norm), len(pred_norm))

    spans = build_diff_spans(gt_norm, pred_norm, opcodes)
    _render_html_diff(html_path, source_image_path, model_name, page_metrics, spans)

    return {
        "png_path": png_path,
        "html_path": html_path,
        "all_pages_dir": all_pages_dir,
        "worst_dir": worst_dir,
        "spans": spans,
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
