"""Decoupled per-model-family post-processing registry for live OCR engines and offline re-evaluation."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ocr_benchmark.config import OCRModelSpec
from ocr_benchmark.normalize import strip_thinking_and_fences


def bbox_to_polygon(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    """Convert `[x1, y1, x2, y2]` coordinates into a 4-point clockwise polygon."""
    lx, rx = (x1, x2) if x1 <= x2 else (x2, x1)
    ty, by = (y1, y2) if y1 <= y2 else (y2, y1)
    return [[lx, ty], [rx, ty], [rx, by], [lx, by]]


_JSON_ESCAPE_RE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])')
_JSON_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


def _unescape_json_str_fragment(text: str) -> str:
    """Decode standard JSON string escapes inside a salvaged fragment."""

    def _repl(m: re.Match[str]) -> str:
        esc = m.group(1)
        if esc.startswith("u") and len(esc) == 5:
            try:
                return chr(int(esc[1:], 16))
            except ValueError:
                return m.group(0)
        return _JSON_SIMPLE_ESCAPES.get(esc, esc)

    return _JSON_ESCAPE_RE.sub(_repl, text)


def _salvage_typhoon_json_items(stripped: str) -> tuple[list[dict[str, Any]], bool]:
    """Recover layout objects from truncated or slightly malformed Typhoon JSON output."""
    items: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    cursor = 0
    n = len(stripped)
    schema_keys = {"bbox", "category", "text", "polygon"}
    wrapper_keys = ("elements", "layouts", "blocks", "pages")

    while cursor < n:
        pos = stripped.find("{", cursor)
        if pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(stripped, pos)
            if isinstance(obj, dict):
                wrapped = next((obj.get(k) for k in wrapper_keys if isinstance(obj.get(k), list)), None)
                if wrapped is not None:
                    items.extend(x for x in wrapped if isinstance(x, dict))
                elif schema_keys.intersection(obj.keys()):
                    items.append(obj)
            cursor = max(end_pos, pos + 1)
            continue
        except json.JSONDecodeError:
            pass

        next_obj_m = re.search(r"\}\s*,\s*\{", stripped[pos + 1 :])
        if next_obj_m:
            chunk = stripped[pos : pos + 1 + next_obj_m.start() + 1]
            cursor = pos + 1 + next_obj_m.end() - 1
        else:
            chunk = stripped[pos:]
            cursor = n

        salvaged: dict[str, Any] = {}
        bbox_m = re.search(
            r'"bbox"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
            chunk,
        )
        if bbox_m:
            salvaged["bbox"] = [float(bbox_m.group(i)) for i in range(1, 5)]

        cat_m = re.search(r'"category"\s*:\s*"([^"]*)"', chunk)
        if cat_m:
            salvaged["category"] = cat_m.group(1)

        if next_obj_m:
            txt_m = re.search(r'"text"\s*:\s*"([\s\S]*?)"(?:\s*,\s*"|\s*\}\s*$)', chunk)
            if not txt_m:
                txt_m = re.search(r'"text"\s*:\s*"([\s\S]*)"', chunk)
        else:
            txt_m = re.search(r'"text"\s*:\s*"((?:\\.|[^"\\])*)"?', chunk)
        if txt_m:
            salvaged["text"] = _unescape_json_str_fragment(txt_m.group(1))

        if salvaged:
            items.append(salvaged)

    return items, bool(items)


def _infer_box_coord_mode(boxes_or_items: list[dict[str, Any]]) -> str:
    max_coord = 0.0
    for item in boxes_or_items:
        if not isinstance(item, dict):
            continue
        raw_bbox = item.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            for v in raw_bbox[:4]:
                try:
                    max_coord = max(max_coord, abs(float(v)))
                except (TypeError, ValueError):
                    pass
        raw_poly = item.get("polygon")
        if isinstance(raw_poly, (list, tuple)) and len(raw_poly) >= 4:
            for pt in raw_poly[:4]:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    try:
                        max_coord = max(max_coord, abs(float(pt[0])), abs(float(pt[1])))
                    except (TypeError, ValueError):
                        pass
    if max_coord <= 1.05:
        return "norm_1"
    if max_coord <= 1005.0:
        return "norm_1000"
    return "auto"


def _extract_typhoon_text_and_boxes(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """If Typhoon OCR2 returned JSON layout blocks (even truncated), extract text and boxes in reading order."""
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    elif "```" in stripped:
        fence_m = re.search(r"```(?:json|[a-zA-Z0-9_-]*)\s*([\s\S]*?)(?:```|$)", stripped)
        if fence_m and ('"bbox"' in fence_m.group(1) or '"text"' in fence_m.group(1)):
            stripped = fence_m.group(1).strip()

    if not (stripped.startswith("[") or stripped.startswith("{")):
        start_m = re.search(
            r'(\[\s*\{|\{\s*"(?:elements|layouts|blocks|pages|bbox|category|text)")',
            stripped,
        )
        if not start_m:
            return raw_text, []
        stripped = stripped[start_m.start() :]

    items: list[Any] | None = None
    saw_layout_schema = False
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            for key in ("elements", "layouts", "blocks", "pages"):
                if isinstance(parsed.get(key), list):
                    items = parsed[key]
                    saw_layout_schema = True
                    break
            else:
                if any(k in parsed for k in ("bbox", "category", "text", "polygon")):
                    items = [parsed]
                    saw_layout_schema = True
                elif isinstance(parsed.get("text"), str):
                    return parsed["text"], []
        elif isinstance(parsed, list):
            items = parsed
            if len(parsed) == 0:
                saw_layout_schema = True
    except json.JSONDecodeError:
        salvaged, ok = _salvage_typhoon_json_items(stripped)
        if not ok:
            return raw_text, []
        items = salvaged
        saw_layout_schema = True

    if not isinstance(items, list):
        return raw_text, []

    coord_mode = _infer_box_coord_mode([it for it in items if isinstance(it, dict)])

    parts: list[str] = []
    boxes: list[dict[str, Any]] = []
    seen_box_text: set[tuple[int, int, int, int, str]] = set()
    prev_txt = ""
    repeat_streak = 0

    for item in items:
        if not isinstance(item, dict):
            continue
        if any(k in item for k in ("bbox", "category", "text", "polygon")):
            saw_layout_schema = True

        txt = str(item.get("text", "") or "").strip()
        cat = str(item.get("category", "") or "").strip()

        raw_bbox = item.get("bbox")
        raw_poly = item.get("polygon")
        coords_bbox: tuple[float, float, float, float] | None = None
        poly_pts: list[list[float]] | None = None

        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            try:
                coords_bbox = (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
            except (TypeError, ValueError):
                coords_bbox = None
        elif isinstance(raw_poly, (list, tuple)) and len(raw_poly) >= 4:
            try:
                pts = [[float(p[0]), float(p[1])] for p in raw_poly[:4]]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                poly_pts = pts
                coords_bbox = (min(xs), min(ys), max(xs), max(ys))
            except (TypeError, ValueError, IndexError):
                poly_pts = None

        if not txt or cat.lower() == "figure":
            continue

        if coords_bbox is not None:
            box_key = (
                round(coords_bbox[0]),
                round(coords_bbox[1]),
                round(coords_bbox[2]),
                round(coords_bbox[3]),
                txt,
            )
            if box_key in seen_box_text:
                continue
            seen_box_text.add(box_key)

        if txt == prev_txt:
            repeat_streak += 1
            if (len(txt) >= 12 and repeat_streak >= 1) or repeat_streak >= 2:
                continue
        else:
            prev_txt = txt
            repeat_streak = 0

        parts.append(txt)
        if coords_bbox is not None:
            x1, y1, x2, y2 = coords_bbox
            boxes.append(
                {
                    "text": txt,
                    "bbox": [x1, y1, x2, y2],
                    "polygon": poly_pts if poly_pts is not None else bbox_to_polygon(x1, y1, x2, y2),
                    "coord_mode": coord_mode,
                    "score": None,
                    "category": cat,
                }
            )

    if parts or saw_layout_schema:
        return "\n".join(parts), boxes
    return raw_text, []


_NEMOTRON_COORD_TAG_RE = re.compile(r"<(?:x_\d+(?:\.\d+)?|y_\d+(?:\.\d+)?|/?s|predict_[^>\s]+|output_[^>\s]+)>")
_NEMOTRON_CLASS_TAG_RE = re.compile(r"<class_[^>\s]+>")
_NEMOTRON_SPAN_BOX_RE = re.compile(
    r"<x_(\d+(?:\.\d+)?)><y_(\d+(?:\.\d+)?)>(.*?)<x_(\d+(?:\.\d+)?)><y_(\d+(?:\.\d+)?)>(?:<class_([^>\s]+)>)?",
    flags=re.DOTALL,
)


def _clean_nemotron_markdown(raw_text: str) -> str:
    cleaned = _NEMOTRON_CLASS_TAG_RE.sub("\n", raw_text)
    cleaned = _NEMOTRON_COORD_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def _extract_nemotron_markdown_and_boxes(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract cleaned Markdown text plus normalized `[0..1]` boxes from Nemotron-Parse tags."""
    boxes: list[dict[str, Any]] = []
    for m in _NEMOTRON_SPAN_BOX_RE.finditer(raw_text):
        x1, y1, inner, x2, y2, cat = m.groups()
        clean_inner = _clean_nemotron_markdown(inner)
        if not clean_inner:
            continue
        fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
        boxes.append(
            {
                "text": clean_inner,
                "bbox": [min(fx1, fx2), min(fy1, fy2), max(fx1, fx2), max(fy1, fy2)],
                "polygon": bbox_to_polygon(fx1, fy1, fx2, fy2),
                "coord_mode": "norm_1",
                "score": None,
                "category": str(cat or ""),
            }
        )
    return _clean_nemotron_markdown(raw_text), boxes


def _strip_vlm_wrappers(raw_text: str) -> str:
    """Strip `<think>...</think>` blocks and outer Markdown code fences while preserving content."""
    if not raw_text:
        return ""
    cleaned = strip_thinking_and_fences(raw_text)
    # Handle truncated unclosed outer code fence if model output started with ```lang\n
    if cleaned.startswith("```") and "\n" in cleaned:
        first_nl = cleaned.find("\n")
        if "```" not in cleaned[first_nl + 1 :]:
            cleaned = cleaned[first_nl + 1 :].strip()
    return cleaned


@dataclass
class PostProcessResult:
    """Normalized model output text, layout boxes, and resolved adapter metadata."""

    text: str
    boxes: list[dict[str, Any]]
    profile: str
    table_capable: bool


class ModelOutputPostProcessor(ABC):
    """Base adapter transforming a model family's raw output into canonical Markdown/HTML/Text."""

    profile_name: str = "structured_md"
    default_table_capable: bool = True

    @abstractmethod
    def process(self, raw_text: str, boxes: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
        """Return `(cleaned_text, boxes)` preserving tables and reading order."""


class PlainLineOcrPostProcessor(ModelOutputPostProcessor):
    """Plain line/word OCR adapter (e.g., Tesseract 5 TSV) without table markup."""

    profile_name = "plain_ocr"
    default_table_capable = False

    def process(self, raw_text: str, boxes: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
        return str(raw_text or "").strip(), list(boxes or [])


class NemotronMarkdownPostProcessor(ModelOutputPostProcessor):
    """Adapter for OpenThai2.0/2.1/2.2-OCR-Markdown (Nemotron coordinate tags + LaTeX tabular)."""

    profile_name = "nemotron_md"
    default_table_capable = True

    def process(self, raw_text: str, boxes: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
        raw = str(raw_text or "")
        cleaned, extracted_boxes = _extract_nemotron_markdown_and_boxes(raw)
        return cleaned, (extracted_boxes if extracted_boxes else list(boxes or []))


class TyphoonLayoutJsonPostProcessor(ModelOutputPostProcessor):
    """Adapter for Typhoon OCR2 JSON layout arrays (`bbox`, `category`, `text`, HTML tables)."""

    profile_name = "typhoon_layout_json"
    default_table_capable = True

    def process(self, raw_text: str, boxes: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
        raw = str(raw_text or "")
        cleaned, salvaged_boxes = _extract_typhoon_text_and_boxes(raw)
        out_boxes = salvaged_boxes if salvaged_boxes else list(boxes or [])
        if out_boxes and _infer_box_coord_mode(out_boxes) == "norm_1000":
            for b in out_boxes:
                if isinstance(b, dict) and b.get("coord_mode", "auto") == "auto":
                    b["coord_mode"] = "norm_1000"
        return cleaned, out_boxes


class GeneralVlmPostProcessor(ModelOutputPostProcessor):
    """Adapter for general chat VLMs (`openthai2.0-qwen3.8-27b`, `qwen36-35b-a3b-vlm`)."""

    profile_name = "general_vlm"
    default_table_capable = True

    def process(self, raw_text: str, boxes: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
        return _strip_vlm_wrappers(str(raw_text or "")), list(boxes or [])


class StructuredMarkdownPostProcessor(ModelOutputPostProcessor):
    """Adapter for structured document Markdown OCR engines (`docling-easyocr`, `akson-ocr-lite`)."""

    profile_name = "structured_md"
    default_table_capable = True

    def process(self, raw_text: str, boxes: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
        return _strip_vlm_wrappers(str(raw_text or "")), list(boxes or [])


class PaddleStructureHtmlPostProcessor(ModelOutputPostProcessor):
    """Adapter for PaddleOCR PP-StructureV3 / PP-TableMagic outputting HTML tables + Markdown."""

    profile_name = "paddle_html"
    default_table_capable = True

    def process(self, raw_text: str, boxes: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
        return _strip_vlm_wrappers(str(raw_text or "")), list(boxes or [])


POSTPROCESSOR_REGISTRY: dict[str, ModelOutputPostProcessor] = {
    "plain_ocr": PlainLineOcrPostProcessor(),
    "nemotron_md": NemotronMarkdownPostProcessor(),
    "typhoon_layout_json": TyphoonLayoutJsonPostProcessor(),
    "general_vlm": GeneralVlmPostProcessor(),
    "structured_md": StructuredMarkdownPostProcessor(),
    "paddle_html": PaddleStructureHtmlPostProcessor(),
}


def _spec_fields(spec: OCRModelSpec | dict[str, Any] | None) -> tuple[str, str, dict[str, Any]]:
    if spec is None:
        return "", "", {}
    if isinstance(spec, OCRModelSpec):
        name = spec.base_model_name or spec.name
        return name, spec.engine_type, dict(spec.engine_options or {})
    if isinstance(spec, dict):
        name = str(spec.get("base_model_name") or spec.get("name") or "")
        etype = str(spec.get("engine_type") or "").lower()
        opts = dict(spec.get("engine_options") or {})
        return name, etype, opts
    return "", "", {}


def resolve_postprocess_profile(spec: OCRModelSpec | dict[str, Any] | None) -> str:
    """Resolve the model-family post-processing profile from `engine_options`, `engine_type`, or `name`."""
    name, engine_type, opts = _spec_fields(spec)
    explicit = str(opts.get("postprocess_profile") or "").strip().lower()
    if explicit and explicit in POSTPROCESSOR_REGISTRY:
        return explicit

    low_name = name.lower()
    low_type = engine_type.lower()
    if low_type == "tesseract" or "tesseract" in low_name:
        return "plain_ocr"
    if low_type == "openthai_md" or "openthai-ocr-md" in low_name or "nemotron" in low_name:
        return "nemotron_md"
    if "typhoon" in low_name:
        return "typhoon_layout_json"
    if low_type == "paddleocr_v5_thai" or "paddle" in low_name:
        return "paddle_html"
    if low_type in {"docling_easyocr", "akson_ocr"} or "docling" in low_name or "akson" in low_name:
        return "structured_md"
    if low_type == "vllm_vision" or "qwen" in low_name:
        return "general_vlm"
    return "structured_md"


def is_model_table_capable(spec: OCRModelSpec | dict[str, Any] | None) -> bool:
    """Return True when the model family is expected to emit structured table markup."""
    _, _, opts = _spec_fields(spec)
    if "table_capable" in opts and opts["table_capable"] is not None:
        val = opts["table_capable"]
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() not in {"false", "0", "no", "off"}
        return bool(val)
    profile = resolve_postprocess_profile(spec)
    return POSTPROCESSOR_REGISTRY[profile].default_table_capable


def apply_model_postprocessor(
    raw_text: str,
    boxes: list[dict[str, Any]] | None,
    spec: OCRModelSpec | dict[str, Any] | None,
) -> PostProcessResult:
    """Run the decoupled post-processor matching `spec` and return cleaned text, boxes, and flags."""
    profile = resolve_postprocess_profile(spec)
    adapter = POSTPROCESSOR_REGISTRY.get(profile, POSTPROCESSOR_REGISTRY["structured_md"])
    cleaned_text, cleaned_boxes = adapter.process(raw_text, boxes=boxes)
    return PostProcessResult(
        text=cleaned_text,
        boxes=cleaned_boxes,
        profile=profile,
        table_capable=is_model_table_capable(spec),
    )


def reprocess_saved_record(rec: dict[str, Any], spec: OCRModelSpec | dict[str, Any] | None) -> PostProcessResult:
    """Re-run model-specific post-processing on a saved `predictions.jsonl` record offline."""
    current_pred = str(rec.get("prediction", ""))
    source_raw = str(rec.get("prediction_raw") if "prediction_raw" in rec else current_pred)
    res = apply_model_postprocessor(source_raw, rec.get("pred_boxes"), spec)
    if res.text != current_pred:
        rec.setdefault("prediction_raw", current_pred)
        rec["prediction"] = res.text
    if res.boxes:
        rec["pred_boxes"] = res.boxes
    return res
