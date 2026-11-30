"""Document image bounding-box and rotated-polygon overlay for OCR error visualization."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from ocr_benchmark._png import decode_png_rgb, encode_rgb_png
from ocr_benchmark.normalize import normalize_thai_ocr_text

# RGB strokes matching receipt visual overlay legend
STATUS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "equal": (34, 197, 94),       # Green: exact match
    "replace": (234, 88, 12),     # Orange: partial misread
    "delete": (220, 38, 38),      # Red: omitted / missing
    "relocated": (37, 99, 235),   # Blue: exact text in different table coordinate
    "insert": (202, 138, 4),      # Amber/Gold: extra hallucinated text
    "line_error": (220, 38, 38),  # Red: enclosing line error band
}


def _clamp_pt(x: float, y: float, img_w: int, img_h: int) -> list[float]:
    return [
        max(1.0, min(float(img_w - 2), x)),
        max(1.0, min(float(img_h - 2), y)),
    ]


def _poly_to_bbox(poly: list[list[float]]) -> list[float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def normalize_boxes_to_pixels(
    boxes: list[dict[str, Any]],
    img_w: int,
    img_h: int,
) -> list[dict[str, Any]]:
    """Convert raw model boxes (`norm_1`, `norm_1000`, `auto`, or `pixel`) into pixel polygons."""
    if not boxes or img_w <= 0 or img_h <= 0:
        return []

    # Inspect auto coordinates across batch for consistent scale detection
    auto_max = 0.0
    for b in boxes:
        if b.get("coord_mode", "auto") == "auto":
            pts = b.get("polygon") or []
            bbox = b.get("bbox") or []
            for p in pts:
                auto_max = max(auto_max, float(p[0]), float(p[1]))
            for v in bbox[:4]:
                auto_max = max(auto_max, float(v))

    normalized: list[dict[str, Any]] = []
    for b in boxes:
        mode = str(b.get("coord_mode", "auto")).lower()
        if mode == "auto":
            if auto_max <= 1.05:
                mode = "norm_1"
            elif auto_max <= 1005.0 and (img_w > 1100 or img_h > 1100):
                mode = "norm_1000"
            else:
                mode = "pixel"

        sx = float(img_w) if mode == "norm_1" else (float(img_w) / 1000.0 if mode == "norm_1000" else 1.0)
        sy = float(img_h) if mode == "norm_1" else (float(img_h) / 1000.0 if mode == "norm_1000" else 1.0)

        raw_poly = b.get("polygon")
        raw_bbox = b.get("bbox")
        pts: list[list[float]] = []
        if isinstance(raw_poly, list) and len(raw_poly) >= 4:
            pts = [_clamp_pt(float(p[0]) * sx, float(p[1]) * sy, img_w, img_h) for p in raw_poly[:4]]
        elif isinstance(raw_bbox, list) and len(raw_bbox) >= 4:
            x1, y1, x2, y2 = (float(raw_bbox[0]) * sx, float(raw_bbox[1]) * sy, float(raw_bbox[2]) * sx, float(raw_bbox[3]) * sy)
            lx, rx = min(x1, x2), max(x1, x2)
            ty, by = min(y1, y2), max(y1, y2)
            pts = [
                _clamp_pt(lx, ty, img_w, img_h),
                _clamp_pt(rx, ty, img_w, img_h),
                _clamp_pt(rx, by, img_w, img_h),
                _clamp_pt(lx, by, img_w, img_h),
            ]
        else:
            continue

        bb = _poly_to_bbox(pts)
        if (bb[2] - bb[0]) < 2 or (bb[3] - bb[1]) < 2:
            continue
        normalized.append(
            {
                "text": str(b.get("text", "")),
                "polygon": pts,
                "bbox": bb,
                "score": b.get("score"),
                "category": str(b.get("category", "")),
            }
        )
    return normalized


def _detect_boxes_cv2(image_path: Path, img_w: int, img_h: int) -> list[dict[str, Any]]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []

    # Work at reasonable resolution for speed & consistent kernel sizing
    scale = min(1.0, 1400.0 / max(img_w, img_h, 1))
    work_w = max(32, int(round(img_w * scale)))
    work_h = max(32, int(round(img_h * scale)))
    work = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else img

    # Dark ink foreground mask via adaptive threshold + Otsu fallback
    blur = cv2.GaussianBlur(work, (3, 3), 0)
    adapt = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fg = cv2.bitwise_and(adapt, otsu) if int(np.count_nonzero(otsu)) < work_w * work_h * 0.45 else adapt

    # Gentle horizontal morphological closing to merge characters into word/phrase blobs
    kw = max(7, int(round(work_w * 0.012)))
    kh = max(2, int(round(work_h * 0.0025)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inv_scale = 1.0 / scale
    boxes: list[dict[str, Any]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 8 or h < 6:
            continue
        if w > work_w * 0.92 and h > work_h * 0.50:
            continue
        if h > work_h * 0.25 and w > work_w * 0.25:
            # Skip large illustrations / page borders
            continue

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        angle = abs(rect[2])
        if angle > 45.0:
            angle = abs(90.0 - angle)
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        if angle >= 3.0 and aspect >= 2.2:
            raw_pts = cv2.boxPoints(rect)
            pts = [_clamp_pt(float(px) * inv_scale, float(py) * inv_scale, img_w, img_h) for px, py in raw_pts]
        else:
            pad = 2.0
            lx = (x - pad) * inv_scale
            ty = (y - pad) * inv_scale
            rx = (x + w + pad) * inv_scale
            by = (y + h + pad) * inv_scale
            pts = [
                _clamp_pt(lx, ty, img_w, img_h),
                _clamp_pt(rx, ty, img_w, img_h),
                _clamp_pt(rx, by, img_w, img_h),
                _clamp_pt(lx, by, img_w, img_h),
            ]
        bb = _poly_to_bbox(pts)
        boxes.append({"text": "", "polygon": pts, "bbox": bb, "category": "ink"})

    return _sort_boxes_reading_order(boxes)


def _detect_boxes_gray_bytes(
    gray_bytes: bytes | bytearray,
    sw: int,
    sh: int,
    img_w: int,
    img_h: int,
) -> list[dict[str, Any]]:
    """Pure-Python row/column ink projection detector on grayscale byte buffer."""
    sampled = sorted(gray_bytes[:: max(1, len(gray_bytes) // 2000)])
    bg_lum = sampled[int(len(sampled) * 0.80)] if sampled else 245
    thresh = max(40, min(210, bg_lum - 26))

    row_counts: list[int] = []
    for y in range(sh):
        off = y * sw
        cnt = 0
        for x in range(sw):
            if gray_bytes[off + x] < thresh:
                cnt += 1
        row_counts.append(cnt)

    min_row_px = max(2, int(sw * 0.005))
    bands: list[tuple[int, int]] = []
    in_band = False
    b_start = 0
    gap = 0
    for y, cnt in enumerate(row_counts):
        if cnt >= min_row_px:
            if not in_band:
                in_band = True
                b_start = y
            gap = 0
        elif in_band:
            gap += 1
            if gap > 2:
                bands.append((b_start, y - gap))
                in_band = False
    if in_band:
        bands.append((b_start, sh - 1))

    sx = img_w / max(sw, 1)
    sy = img_h / max(sh, 1)
    max_col_gap = max(4, int(sw * 0.016))
    boxes: list[dict[str, Any]] = []
    for y1, y2 in bands:
        if (y2 - y1) < 2 or (y2 - y1) > sh * 0.35:
            continue
        col_ink = [False] * sw
        for y in range(y1, y2 + 1):
            off = y * sw
            for x in range(sw):
                if gray_bytes[off + x] < thresh:
                    col_ink[x] = True

        in_seg = False
        s_start = 0
        c_gap = 0
        for x, has_ink in enumerate(col_ink):
            if has_ink:
                if not in_seg:
                    in_seg = True
                    s_start = x
                c_gap = 0
            elif in_seg:
                c_gap += 1
                if c_gap > max_col_gap:
                    s_end = x - c_gap
                    if (s_end - s_start) >= 3:
                        lx = max(1.0, (s_start - 2) * sx)
                        rx = min(float(img_w - 2), (s_end + 2) * sx)
                        ty = max(1.0, (y1 - 2) * sy)
                        by = min(float(img_h - 2), (y2 + 2) * sy)
                        pts = [[lx, ty], [rx, ty], [rx, by], [lx, by]]
                        boxes.append({"text": "", "polygon": pts, "bbox": [lx, ty, rx, by], "category": "ink"})
                    in_seg = False
        if in_seg:
            s_end = sw - 1
            if (s_end - s_start) >= 3:
                lx = max(1.0, (s_start - 2) * sx)
                rx = min(float(img_w - 2), (s_end + 2) * sx)
                ty = max(1.0, (y1 - 2) * sy)
                by = min(float(img_h - 2), (y2 + 2) * sy)
                pts = [[lx, ty], [rx, ty], [rx, by], [lx, by]]
                boxes.append({"text": "", "polygon": pts, "bbox": [lx, ty, rx, by], "category": "ink"})

    return _sort_boxes_reading_order(boxes)


def _detect_boxes_pillow(src_gray: Any, img_w: int, img_h: int) -> list[dict[str, Any]]:
    """Pure-Python + Pillow row/column ink projection fallback when OpenCV is absent."""
    max_side = 640
    scale = min(1.0, max_side / max(img_w, img_h, 1))
    sw = max(16, int(round(img_w * scale)))
    sh = max(16, int(round(img_h * scale)))
    small = src_gray.resize((sw, sh)) if scale < 1.0 else src_gray
    return _detect_boxes_gray_bytes(small.tobytes(), sw, sh, img_w, img_h)


def _sort_boxes_reading_order(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not boxes:
        return []
    heights = [max(4.0, b["bbox"][3] - b["bbox"][1]) for b in boxes]
    heights.sort()
    med_h = heights[len(heights) // 2]
    tol = max(med_h * 0.55, 10.0)

    items = sorted(boxes, key=lambda b: ((b["bbox"][1] + b["bbox"][3]) * 0.5, b["bbox"][0]))
    lines: list[list[dict[str, Any]]] = []
    line_y: list[float] = []
    for b in items:
        yc = (b["bbox"][1] + b["bbox"][3]) * 0.5
        if not lines or abs(yc - line_y[-1]) > tol:
            lines.append([b])
            line_y.append(yc)
        else:
            lines[-1].append(b)
            line_y[-1] = sum((x["bbox"][1] + x["bbox"][3]) * 0.5 for x in lines[-1]) / len(lines[-1])

    ordered: list[dict[str, Any]] = []
    for ln in lines:
        ln.sort(key=lambda b: b["bbox"][0])
        ordered.extend(ln)
    return ordered


def _get_image_size(image_path: Path) -> tuple[int, int] | None:
    if not image_path.exists():
        return None
    try:
        from PIL import Image  # type: ignore

        with Image.open(image_path) as im:
            return im.size
    except ImportError:
        decoded = decode_png_rgb(image_path)
        if decoded is not None:
            return decoded[0], decoded[1]
    except Exception:
        pass
    return None


def detect_document_text_boxes(image_path: Path) -> list[dict[str, Any]]:
    """Detect text/stamp ink regions on a document page image (OpenCV + Pillow + stdlib PNG fallback)."""
    if not image_path.exists():
        return []
    try:
        from PIL import Image  # type: ignore

        with Image.open(image_path) as im:
            img_w, img_h = im.size
            gray = im.convert("L")
            try:
                boxes = _detect_boxes_cv2(image_path, img_w, img_h)
                if boxes:
                    return boxes
            except Exception:
                pass
            return _detect_boxes_pillow(gray, img_w, img_h)
    except ImportError:
        decoded = decode_png_rgb(image_path)
        if decoded is None:
            return []
        img_w, img_h, rgb = decoded
        step = max(1, max(img_w, img_h) // 640)
        sw = max(1, img_w // step)
        sh = max(1, img_h // step)
        gray = bytearray(sw * sh)
        for y in range(sh):
            sy_off = (y * step) * img_w * 3
            for x in range(sw):
                off = sy_off + (x * step) * 3
                gray[y * sw + x] = (rgb[off] * 30 + rgb[off + 1] * 59 + rgb[off + 2] * 11) // 100
        return _detect_boxes_gray_bytes(gray, sw, sh, img_w, img_h)
    except Exception:
        return []


def _bbox_ioa(box_a: list[float], box_b: list[float]) -> float:
    """Intersection over area of `box_a`."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    return inter / area_a


def _classify_native_box(
    box_text_norm: str,
    gt_norm: str,
    cursor: int,
    reloc_texts: list[str],
) -> tuple[str, int]:
    """Classify one model box against `gt_norm` and advance sequential cursor."""
    if not box_text_norm:
        return "equal", cursor
    if not gt_norm:
        return "insert", cursor

    # Check relocated phrases first
    for rt in reloc_texts:
        if len(box_text_norm) >= 3 and (box_text_norm in rt or rt in box_text_norm):
            return "relocated", cursor

    # Exact local search near sequential cursor
    win_start = max(0, cursor - 40)
    win_end = min(len(gt_norm), cursor + max(160, len(box_text_norm) * 4))
    idx_local = gt_norm.find(box_text_norm, win_start, win_end)
    if idx_local != -1:
        return "equal", idx_local + len(box_text_norm)

    # Exact match elsewhere in document (table coordinate shift)
    if len(box_text_norm) >= 4 and box_text_norm in gt_norm:
        return "relocated", cursor

    # Fuzzy similarity inside expected local window
    probe = gt_norm[win_start : min(len(gt_norm), cursor + max(80, len(box_text_norm) * 2))]
    sm = difflib.SequenceMatcher(None, box_text_norm, probe, autojunk=False)
    match = sm.find_longest_match(0, len(box_text_norm), 0, len(probe))
    ratio = match.size / max(len(box_text_norm), 1)
    if ratio >= 0.92:
        return "equal", win_start + match.b + match.size
    if ratio >= 0.35:
        return "replace", win_start + match.b + match.size
    return "delete", cursor


def _add_line_error_enclosures(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group multiple error boxes on the same horizontal row with a red enclosing line box."""
    err_boxes = [b for b in boxes if b.get("status") in {"replace", "delete"}]
    if len(err_boxes) < 2:
        return boxes

    heights = [max(4.0, b["bbox"][3] - b["bbox"][1]) for b in err_boxes]
    heights.sort()
    tol = max(heights[len(heights) // 2] * 0.7, 12.0)

    ordered = sorted(err_boxes, key=lambda b: ((b["bbox"][1] + b["bbox"][3]) * 0.5, b["bbox"][0]))
    groups: list[list[dict[str, Any]]] = []
    group_y: list[float] = []
    for b in ordered:
        yc = (b["bbox"][1] + b["bbox"][3]) * 0.5
        if not groups or abs(yc - group_y[-1]) > tol:
            groups.append([b])
            group_y.append(yc)
        else:
            groups[-1].append(b)
            group_y[-1] = sum((x["bbox"][1] + x["bbox"][3]) * 0.5 for x in groups[-1]) / len(groups[-1])

    enclosures: list[dict[str, Any]] = []
    for grp in groups:
        if len(grp) < 2:
            continue
        lx = min(b["bbox"][0] for b in grp) - 4.0
        ty = min(b["bbox"][1] for b in grp) - 4.0
        rx = max(b["bbox"][2] for b in grp) + 4.0
        by = max(b["bbox"][3] for b in grp) + 4.0
        enclosures.append(
            {
                "text": "",
                "bbox": [lx, ty, rx, by],
                "polygon": [[lx, ty], [rx, ty], [rx, by], [lx, by]],
                "status": "line_error",
                "category": "line_enclosure",
            }
        )
    return enclosures + boxes


def build_annotated_boxes(
    source_image_path: Path,
    gt_norm: str,
    pred_norm: str,
    spans: list[dict[str, str]],
    pred_boxes: list[dict[str, Any]] | None = None,
    true_deletions: int = 0,
) -> list[dict[str, Any]]:
    """Build color-coded bounding boxes/polygons on `source_image_path` from model boxes or ink detection."""
    size = _get_image_size(source_image_path)
    if size is None:
        return []
    img_w, img_h = size

    reloc_texts = [
        normalize_thai_ocr_text(sp["pred"], strip_markup=False)
        for sp in spans
        if sp.get("op") == "relocated_ins" and sp.get("pred", "").strip()
    ]

    px_boxes = normalize_boxes_to_pixels(pred_boxes or [], img_w, img_h)
    annotated: list[dict[str, Any]] = []

    if px_boxes:
        cursor = 0
        for b in px_boxes:
            b_norm = normalize_thai_ocr_text(b.get("text", ""), strip_markup=True)
            status, cursor = _classify_native_box(b_norm, gt_norm, cursor, reloc_texts)
            annotated.append(
                {
                    "text": b.get("text", ""),
                    "polygon": b["polygon"],
                    "bbox": b["bbox"],
                    "status": status,
                    "category": b.get("category", ""),
                }
            )
        if true_deletions > 0:
            ink_boxes = detect_document_text_boxes(source_image_path)
            max_omitted = max(1, min(12, true_deletions // 4 + 1))
            added = 0
            for ib in ink_boxes:
                if added >= max_omitted:
                    break
                if all(_bbox_ioa(ib["bbox"], pb["bbox"]) < 0.15 for pb in px_boxes):
                    annotated.append(
                        {
                            "text": "",
                            "polygon": ib["polygon"],
                            "bbox": ib["bbox"],
                            "status": "delete",
                            "category": "omitted_ink",
                        }
                    )
                    added += 1
        return _add_line_error_enclosures(annotated)

    # Fallback path (VLMs without bounding boxes, Mock engine, or legacy --re-evaluate):
    # Detect real ink regions on the scan and map spans proportionally in reading order.
    ink_boxes = detect_document_text_boxes(source_image_path)
    if not ink_boxes:
        return []

    # Build weighted character stream across spans for proportional reading-order projection
    stream: list[tuple[str, int]] = []
    for sp in spans:
        op = sp.get("op", "equal")
        txt = sp.get("gt") if op in {"delete", "relocated_del"} else sp.get("pred", "")
        n_ch = max(1, len(txt or ""))
        mapped_op = "relocated" if op in {"relocated_del", "relocated_ins"} else op
        stream.append((mapped_op, n_ch))

    total_stream = max(1, sum(cnt for _, cnt in stream))
    total_width = max(1.0, sum(max(8.0, b["bbox"][2] - b["bbox"][0]) for b in ink_boxes))

    # Build cumulative end-offsets for spans
    cum_spans: list[tuple[float, float, str]] = []
    acc = 0.0
    for mapped_op, cnt in stream:
        lo = acc / total_stream
        acc += cnt
        hi = acc / total_stream
        cum_spans.append((lo, hi, mapped_op))

    w_acc = 0.0
    priority = {"delete": 4, "replace": 3, "relocated": 2, "insert": 1, "equal": 0}
    for ib in ink_boxes:
        bw = max(8.0, ib["bbox"][2] - ib["bbox"][0])
        b_lo = w_acc / total_width
        w_acc += bw
        b_hi = w_acc / total_width

        chosen = "equal"
        best_score = -1
        for s_lo, s_hi, mapped_op in cum_spans:
            if s_hi <= b_lo or s_lo >= b_hi:
                continue
            ov = min(b_hi, s_hi) - max(b_lo, s_lo)
            if ov <= 0:
                continue
            sc = priority.get(mapped_op, 0)
            if sc > best_score:
                best_score = sc
                chosen = mapped_op
        annotated.append(
            {
                "text": "",
                "polygon": ib["polygon"],
                "bbox": ib["bbox"],
                "status": chosen,
                "category": "ink_mapped",
            }
        )

    return _add_line_error_enclosures(annotated)


def render_annotated_document_pil(
    source_image_path: Path,
    annotated_boxes: list[dict[str, Any]],
    target_size: tuple[int, int] | None = None,
) -> Any:
    """Return a PIL RGB Image with crisp scaled colored bounding polygons drawn over the document."""
    from PIL import Image, ImageDraw  # type: ignore

    with Image.open(source_image_path) as src_im:
        orig_w, orig_h = src_im.size
        canvas = src_im.convert("RGB")
        if target_size is not None:
            canvas.thumbnail(target_size)
        new_w, new_h = canvas.size

    sx = new_w / max(orig_w, 1)
    sy = new_h / max(orig_h, 1)
    stroke_w = max(2, round(min(new_w, new_h) / 360))

    draw = ImageDraw.Draw(canvas)
    for box in annotated_boxes:
        pts = box.get("polygon") or []
        if len(pts) < 4:
            continue
        status = str(box.get("status", "equal"))
        color = STATUS_COLORS_RGB.get(status, STATUS_COLORS_RGB["equal"])
        w = max(2, stroke_w + (1 if status == "line_error" else 0))
        scaled = [(round(p[0] * sx), round(p[1] * sy)) for p in pts[:4]]
        draw.line(scaled + [scaled[0]], fill=color, width=w, joint="curve")

    return canvas


def _draw_thick_line_rgb(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    steps = max(1, dx, dy)
    r_col, g_col, b_col = color
    rad = max(0, thickness // 2)
    for step in range(steps + 1):
        px = round(x0 + (x1 - x0) * (step / steps))
        py = round(y0 + (y1 - y0) * (step / steps))
        for oy in range(-rad, rad + 1):
            yy = py + oy
            if yy < 0 or yy >= height:
                continue
            for ox in range(-rad, rad + 1):
                xx = px + ox
                if 0 <= xx < width:
                    idx = (yy * width + xx) * 3
                    buf[idx] = r_col
                    buf[idx + 1] = g_col
                    buf[idx + 2] = b_col


def save_annotated_document_png(
    out_path: Path,
    source_image_path: Path,
    annotated_boxes: list[dict[str, Any]],
) -> None:
    """Save full-resolution annotated document scan to `out_path` (with stdlib PNG overlay fallback)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if source_image_path.exists():
        try:
            rendered = render_annotated_document_pil(source_image_path, annotated_boxes, target_size=None)
            rendered.save(out_path, format="PNG")
            return
        except ImportError:
            decoded = decode_png_rgb(source_image_path)
            if decoded is not None:
                img_w, img_h, rgb = decoded
                stroke_w = max(2, round(min(img_w, img_h) / 360))
                for box in annotated_boxes:
                    pts = box.get("polygon") or []
                    if len(pts) < 4:
                        continue
                    status = str(box.get("status", "equal"))
                    color = STATUS_COLORS_RGB.get(status, STATUS_COLORS_RGB["equal"])
                    w = max(2, stroke_w + (1 if status == "line_error" else 0))
                    coords = [(round(p[0]), round(p[1])) for p in pts[:4]]
                    for k in range(4):
                        x0, y0 = coords[k]
                        x1, y1 = coords[(k + 1) % 4]
                        _draw_thick_line_rgb(rgb, img_w, img_h, x0, y0, x1, y1, color, w)
                out_path.write_bytes(encode_rgb_png(img_w, img_h, rgb))
                return
        except Exception:
            pass

    # Pure-stdlib empty card fallback when source cannot be decoded
    w, h = 480, 320
    bg = bytes((248, 250, 252))
    rows = [bg * w for _ in range(h)]
    out_path.write_bytes(encode_rgb_png(w, h, rows))
