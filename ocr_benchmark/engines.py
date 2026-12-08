"""OCR & VLM inference adapters for all 9 models plus reading-order sorting and mock backend."""

from __future__ import annotations

import asyncio
import base64
import gc
import importlib.util
import inspect
import json
import mimetypes
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ocr_benchmark.config import OCRModelSpec
from ocr_benchmark.lifecycle import ensure_nonroot_user_env


@dataclass
class OCRPagePrediction:
    """Single-page OCR output, bounding boxes, and timing telemetry."""

    success: bool
    text: str
    latency_ms: float
    ttft_ms: float | None = None
    decode_tps: float | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    boxes: list[dict[str, Any]] = field(default_factory=list)


def sort_ocr_boxes_reading_order(
    items: list[dict[str, Any]],
    line_tol_ratio: float = 0.5,
) -> list[dict[str, Any]]:
    """Group OCR text boxes into lines top-to-bottom and sort left-to-right within each line."""
    if not items:
        return []

    enriched: list[dict[str, Any]] = []
    heights: list[float] = []
    for item in items:
        text = str(item.get("text", "")).strip()
        poly = item.get("polygon") or item.get("bbox") or []
        if not text or not poly:
            continue
        xs = [float(pt[0]) for pt in poly]
        ys = [float(pt[1]) for pt in poly]
        y_min, y_max = min(ys), max(ys)
        h = max(1.0, y_max - y_min)
        heights.append(h)
        enriched.append(
            {
                "text": text,
                "score": float(item.get("score", 1.0)),
                "polygon": poly,
                "_x_min": min(xs),
                "_y_center": (y_min + y_max) / 2.0,
            }
        )

    if not enriched:
        return []

    median_h = statistics.median(heights) if heights else 20.0
    tol = max(median_h * line_tol_ratio, 8.0)

    enriched.sort(key=lambda b: (b["_y_center"], b["_x_min"]))
    lines: list[list[dict[str, Any]]] = []
    line_means: list[float] = []

    for box in enriched:
        if not lines:
            lines.append([box])
            line_means.append(box["_y_center"])
            continue
        if abs(box["_y_center"] - line_means[-1]) <= tol:
            lines[-1].append(box)
            line_means[-1] = sum(b["_y_center"] for b in lines[-1]) / len(lines[-1])
        else:
            lines.append([box])
            line_means.append(box["_y_center"])

    ordered: list[dict[str, Any]] = []
    for line in lines:
        line.sort(key=lambda b: b["_x_min"])
        for b in line:
            ordered.append({"text": b["text"], "score": b["score"], "polygon": b["polygon"], "_line_idx": len(ordered)})
    return ordered


def join_reading_order_lines(items: list[dict[str, Any]], line_tol_ratio: float = 0.5) -> str:
    """Sort OCR boxes in reading order and join boxes on the same line with spaces."""
    if not items:
        return ""
    enriched: list[dict[str, Any]] = []
    heights: list[float] = []
    for item in items:
        text = str(item.get("text", "")).strip()
        poly = item.get("polygon") or item.get("bbox") or []
        if not text or not poly:
            continue
        xs = [float(pt[0]) for pt in poly]
        ys = [float(pt[1]) for pt in poly]
        y_min, y_max = min(ys), max(ys)
        heights.append(max(1.0, y_max - y_min))
        enriched.append({"text": text, "_x_min": min(xs), "_y_center": (y_min + y_max) / 2.0})

    if not enriched:
        return ""

    tol = max((statistics.median(heights) if heights else 20.0) * line_tol_ratio, 8.0)
    enriched.sort(key=lambda b: (b["_y_center"], b["_x_min"]))

    lines: list[list[dict[str, Any]]] = []
    line_means: list[float] = []
    for box in enriched:
        if not lines or abs(box["_y_center"] - line_means[-1]) > tol:
            lines.append([box])
            line_means.append(box["_y_center"])
        else:
            lines[-1].append(box)
            line_means[-1] = sum(b["_y_center"] for b in lines[-1]) / len(lines[-1])

    rendered_lines: list[str] = []
    for line in lines:
        line.sort(key=lambda b: b["_x_min"])
        rendered_lines.append(" ".join(b["text"] for b in line))
    return "\n".join(rendered_lines)


def _image_to_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _bbox_to_polygon(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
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

    max_coord = 0.0
    for item in items:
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
        coord_mode = "norm_1"
    elif max_coord <= 1005.0:
        coord_mode = "norm_1000"
    else:
        coord_mode = "auto"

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
                    "polygon": poly_pts if poly_pts is not None else _bbox_to_polygon(x1, y1, x2, y2),
                    "coord_mode": coord_mode,
                    "score": None,
                    "category": cat,
                }
            )

    if parts or saw_layout_schema:
        return "\n".join(parts), boxes
    return raw_text, []


def _extract_typhoon_or_json_text(raw_text: str) -> str:
    """If Typhoon OCR2 returned JSON layout blocks, extract text in reading order."""
    text, _ = _extract_typhoon_text_and_boxes(raw_text)
    return text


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
                "polygon": _bbox_to_polygon(fx1, fy1, fx2, fy2),
                "coord_mode": "norm_1",
                "score": None,
                "category": str(cat or ""),
            }
        )
    return _clean_nemotron_markdown(raw_text), boxes


class OCREngineAdapter(ABC):
    """Unified async interface for OCR and VLM page transcription."""

    @abstractmethod
    async def predict_page(
        self,
        image_path: Path,
        spec: OCRModelSpec,
        timeout_s: float,
        ground_truth_hint: str = "",
    ) -> OCRPagePrediction:
        """Transcribe a full document page image into text/Markdown."""

    async def close(self) -> None:
        return None


class VLLMVisionEngine(OCREngineAdapter):
    """Streaming OpenAI-compatible Vision-Language client for vLLM endpoints."""

    def __init__(self, max_connections: int = 32) -> None:
        try:
            import httpx  # type: ignore

            limits = httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_connections,
            )
            self._httpx = httpx
            self._client = httpx.AsyncClient(limits=limits)
        except ImportError:
            self._httpx = None
            self._client = None

    def _build_payload(self, image_path: Path, spec: OCRModelSpec, stream: bool) -> dict[str, Any]:
        data_url = _image_to_data_url(image_path)
        messages: list[dict[str, Any]] = []
        if spec.system_prompt:
            messages.append({"role": "system", "content": spec.system_prompt})
        prompt_text = spec.user_prompt or "Transcribe all text on this document page accurately."
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt_text},
                ],
            }
        )
        served_name = spec.name
        if "--served-model-name" in spec.vllm_serve_args:
            idx = spec.vllm_serve_args.index("--served-model-name")
            if idx + 1 < len(spec.vllm_serve_args):
                served_name = spec.vllm_serve_args[idx + 1]

        payload: dict[str, Any] = {
            "model": served_name,
            "messages": messages,
            "temperature": spec.temperature,
            "max_tokens": spec.max_tokens,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if spec.extra_body:
            payload.update(spec.extra_body)
        return payload

    def _post_process(self, text: str, spec: OCRModelSpec) -> tuple[str, list[dict[str, Any]]]:
        if "typhoon" in spec.name.lower():
            return _extract_typhoon_text_and_boxes(text)
        return text, []

    async def predict_page(
        self,
        image_path: Path,
        spec: OCRModelSpec,
        timeout_s: float,
        ground_truth_hint: str = "",
    ) -> OCRPagePrediction:
        url = f"{spec.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {spec.api_key}",
            "Content-Type": "application/json",
        }
        start_t = time.perf_counter()

        if self._client is None:
            payload = self._build_payload(image_path, spec, stream=False)

            def _sync_urllib() -> dict[str, Any]:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            try:
                data = await asyncio.to_thread(_sync_urllib)
                elapsed_ms = (time.perf_counter() - start_t) * 1000.0
                content = data["choices"][0]["message"]["content"] or ""
                clean_txt, boxes = self._post_process(content, spec)
                usage = data.get("usage") or {}
                out_tok = int(usage.get("completion_tokens") or max(1, len(clean_txt) // 4))
                return OCRPagePrediction(
                    success=True,
                    text=clean_txt,
                    latency_ms=elapsed_ms,
                    ttft_ms=elapsed_ms,
                    decode_tps=out_tok / max(elapsed_ms / 1000.0, 1e-3),
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    output_tokens=out_tok,
                    boxes=boxes,
                )
            except Exception as exc:
                return OCRPagePrediction(
                    success=False,
                    text="",
                    latency_ms=(time.perf_counter() - start_t) * 1000.0,
                    error=f"{type(exc).__name__}: {exc}",
                )

        payload = self._build_payload(image_path, spec, stream=True)
        first_token_t: float | None = None
        parts: list[str] = []
        prompt_tokens = 0
        output_tokens = 0

        try:
            async with self._client.stream("POST", url, headers=headers, json=payload, timeout=timeout_s) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    return OCRPagePrediction(
                        success=False,
                        text="",
                        latency_ms=(time.perf_counter() - start_t) * 1000.0,
                        error=f"HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:300]}",
                    )

                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            output_tokens = int(usage["completion_tokens"])
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        token_txt = delta.get("content") or ""
                        if token_txt:
                            if first_token_t is None:
                                first_token_t = time.perf_counter()
                            parts.append(str(token_txt))

            end_t = time.perf_counter()
            total_s = max(end_t - start_t, 1e-6)
            ttft_s = (first_token_t - start_t) if first_token_t is not None else total_s
            text, boxes = self._post_process("".join(parts), spec)
            if output_tokens <= 0 and text:
                output_tokens = max(1, len(text) // 4)
            decode_s = max(total_s - ttft_s, 1e-3)
            decode_tps = output_tokens / decode_s if output_tokens > 0 else 0.0
            return OCRPagePrediction(
                success=True,
                text=text,
                latency_ms=total_s * 1000.0,
                ttft_ms=ttft_s * 1000.0,
                decode_tps=decode_tps,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                boxes=boxes,
            )
        except Exception as exc:
            return OCRPagePrediction(
                success=False,
                text="",
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()


class OpenThaiMarkdownEngine(VLLMVisionEngine):
    """Adapter for OpenThai2.0-OCR-Markdown and OpenThai2.1-OCR-Markdown via vLLM."""

    _DEFAULT_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"

    def _build_payload(self, image_path: Path, spec: OCRModelSpec, stream: bool) -> dict[str, Any]:
        payload = super()._build_payload(image_path, spec, stream=stream)
        data_url = _image_to_data_url(image_path)
        prompt_text = spec.user_prompt or self._DEFAULT_PROMPT
        payload["messages"] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        payload.setdefault("repetition_penalty", 1.1)
        payload.setdefault("top_k", 1)
        payload.setdefault("skip_special_tokens", False)
        return payload

    def _post_process(self, text: str, spec: OCRModelSpec) -> tuple[str, list[dict[str, Any]]]:
        return _extract_nemotron_markdown_and_boxes(text)


def _parse_tesseract_tsv(tsv_text: str) -> tuple[str, list[dict[str, Any]]] | None:
    lines = tsv_text.splitlines()
    if not lines or not lines[0].startswith("level\t"):
        return None
    header = lines[0].split("\t")
    if len(header) < 12:
        return None
    col_idx = {name: i for i, name in enumerate(header)}
    required = {"level", "block_num", "par_num", "line_num", "left", "top", "width", "height", "conf", "text"}
    if not required.issubset(col_idx):
        return None

    grouped: dict[tuple[int, int, int], list[str]] = {}
    boxes: list[dict[str, Any]] = []
    for row_ln in lines[1:]:
        parts = row_ln.split("\t")
        if len(parts) < len(header):
            continue
        try:
            lvl = int(parts[col_idx["level"]])
            if lvl != 5:
                continue
            word = parts[col_idx["text"]].strip()
            if not word:
                continue
            left = float(parts[col_idx["left"]])
            top = float(parts[col_idx["top"]])
            width = float(parts[col_idx["width"]])
            height = float(parts[col_idx["height"]])
            conf = float(parts[col_idx["conf"]])
            key = (
                int(parts[col_idx["block_num"]]),
                int(parts[col_idx["par_num"]]),
                int(parts[col_idx["line_num"]]),
            )
        except ValueError:
            continue
        grouped.setdefault(key, []).append(word)
        if width > 0 and height > 0:
            x2, y2 = left + width, top + height
            boxes.append(
                {
                    "text": word,
                    "bbox": [left, top, x2, y2],
                    "polygon": _bbox_to_polygon(left, top, x2, y2),
                    "coord_mode": "pixel",
                    "score": (conf / 100.0) if conf >= 0 else None,
                    "category": "word",
                }
            )
    if not grouped:
        return "", []
    text = "\n".join(" ".join(words) for words in grouped.values())
    return text, boxes


class TesseractEngine(OCREngineAdapter):
    """Adapter for Tesseract 5 with tessdata_best (`tha+eng`) + word bounding boxes."""

    def __init__(self, env_overrides: dict[str, str] | None = None) -> None:
        self._env = dict(os.environ)
        if env_overrides:
            self._env.update(env_overrides)

    async def predict_page(
        self,
        image_path: Path,
        spec: OCRModelSpec,
        timeout_s: float,
        ground_truth_hint: str = "",
    ) -> OCRPagePrediction:
        lang = str(spec.engine_options.get("lang", "tha+eng"))
        oem = str(spec.engine_options.get("oem", 1))
        psm = str(spec.engine_options.get("psm", 3))
        start_t = time.perf_counter()

        def _run() -> tuple[str, list[dict[str, Any]]]:
            cmd = ["tesseract", str(image_path), "stdout", "-l", lang, "--oem", oem, "--psm", psm, "tsv"]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=self._env,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or f"tesseract exited with {proc.returncode}")
            parsed = _parse_tesseract_tsv(proc.stdout)
            if parsed is not None:
                return parsed
            return proc.stdout, []

        try:
            text, boxes = await asyncio.to_thread(_run)
            return OCRPagePrediction(
                success=True,
                text=text.strip(),
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
                boxes=boxes,
            )
        except Exception as exc:
            return OCRPagePrediction(
                success=False,
                text="",
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )


class AksonOCREngine(OCREngineAdapter):
    """Adapter for Remtir/AksonOCR-Lite ONNX pipeline."""

    def __init__(self, env_overrides: dict[str, str] | None = None) -> None:
        self._env = dict(os.environ)
        if env_overrides:
            self._env.update(env_overrides)

    async def predict_page(
        self,
        image_path: Path,
        spec: OCRModelSpec,
        timeout_s: float,
        ground_truth_hint: str = "",
    ) -> OCRPagePrediction:
        start_t = time.perf_counter()

        def _run() -> str:
            try:
                import aksonocr  # type: ignore

                if hasattr(aksonocr, "ocr"):
                    res = aksonocr.ocr(str(image_path))
                    return res if isinstance(res, str) else getattr(res, "markdown", str(res))
            except ImportError:
                pass

            proc = subprocess.run(
                ["aksonocr", str(image_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=self._env,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or f"aksonocr exited with {proc.returncode}")
            return proc.stdout

        try:
            text = await asyncio.to_thread(_run)
            return OCRPagePrediction(
                success=True,
                text=text.strip(),
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
            )
        except Exception as exc:
            return OCRPagePrediction(
                success=False,
                text="",
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )


class DoclingEasyOCREngine(OCREngineAdapter):
    """Adapter for Docling DocumentConverter with EasyOCR (`th`, `en`)."""

    # Docling + EasyOCR/torch._inductor mega-cache registration and GPU pipeline
    # calls are not thread-safe when invoked concurrently from worker threads.
    _DOCLING_LOCK = threading.RLock()

    def __init__(self, spec: OCRModelSpec) -> None:
        self._spec = spec
        self._converter: Any = None
        self._lock = threading.RLock()

    def _ensure_converter(self) -> Any:
        if self._converter is not None:
            return self._converter
        with DoclingEasyOCREngine._DOCLING_LOCK:
            if self._converter is not None:
                return self._converter
            ensure_nonroot_user_env()
            from docling.datamodel.base_models import InputFormat  # type: ignore
            from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions  # type: ignore
            from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption  # type: ignore

            langs = list(self._spec.engine_options.get("lang", ["th", "en"]))
            cuda_ok = False
            try:
                import torch  # type: ignore

                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                cuda_ok = False
            use_gpu = bool(self._spec.engine_options.get("use_gpu", True)) and cuda_ok
            ocr_opts = EasyOcrOptions(lang=langs, use_gpu=use_gpu)
            pipe_opts = PdfPipelineOptions()
            pipe_opts.do_ocr = True
            pipe_opts.ocr_options = ocr_opts

            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipe_opts),
                    InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipe_opts),
                }
            )
            return self._converter

    async def predict_page(
        self,
        image_path: Path,
        spec: OCRModelSpec,
        timeout_s: float,
        ground_truth_hint: str = "",
    ) -> OCRPagePrediction:
        start_t = time.perf_counter()

        def _run() -> tuple[str, list[dict[str, Any]]]:
            with DoclingEasyOCREngine._DOCLING_LOCK, self._lock:
                converter = self._ensure_converter()
                res = converter.convert(str(image_path))
                md = res.document.export_to_markdown()
                boxes: list[dict[str, Any]] = []
                try:
                    pages = getattr(res.document, "pages", {}) or {}
                    iterate_fn = getattr(res.document, "iterate_items", None)
                    if callable(iterate_fn):
                        for item, _level in iterate_fn():
                            txt = str(getattr(item, "text", "") or "").strip()
                            provs = getattr(item, "prov", None) or []
                            if not txt or not provs:
                                continue
                            prov = provs[0]
                            bbox_obj = getattr(prov, "bbox", None)
                            if bbox_obj is None:
                                continue
                            x1 = float(getattr(bbox_obj, "l", 0.0))
                            x2 = float(getattr(bbox_obj, "r", 0.0))
                            t_val = float(getattr(bbox_obj, "t", 0.0))
                            b_val = float(getattr(bbox_obj, "b", 0.0))
                            origin = str(getattr(bbox_obj, "coord_origin", "")).upper()
                            page_no = getattr(prov, "page_no", 1)
                            page_obj = pages.get(page_no) if isinstance(pages, dict) else None
                            page_h = float(getattr(getattr(page_obj, "size", None), "height", 0.0) or 0.0)
                            if "BOTTOMLEFT" in origin and page_h > 0:
                                y1 = page_h - max(t_val, b_val)
                                y2 = page_h - min(t_val, b_val)
                            else:
                                y1, y2 = min(t_val, b_val), max(t_val, b_val)
                            boxes.append(
                                {
                                    "text": txt,
                                    "bbox": [min(x1, x2), y1, max(x1, x2), y2],
                                    "polygon": _bbox_to_polygon(min(x1, x2), y1, max(x1, x2), y2),
                                    "coord_mode": "pixel",
                                    "score": None,
                                    "category": str(getattr(item, "label", "")),
                                }
                            )
                except Exception:
                    pass
                return md, boxes

        try:
            text, boxes = await asyncio.to_thread(_run)
            return OCRPagePrediction(
                success=True,
                text=text.strip(),
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
                boxes=boxes,
            )
        except Exception as exc:
            return OCRPagePrediction(
                success=False,
                text="",
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )


def _filter_callable_kwargs(callable_obj: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword args to those accepted by `callable_obj` when `**kwargs` is absent."""
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _extract_ocr_dict_boxes(ocr_dict: dict[str, Any], category: str = "line") -> list[dict[str, Any]]:
    """Extract normalized pixel-space boxes from a PaddleOCR 3.x OCR result dictionary."""
    if not isinstance(ocr_dict, dict):
        return []
    texts = ocr_dict.get("rec_texts") or []
    scores = ocr_dict.get("rec_scores") or []
    polys = ocr_dict.get("rec_polys")
    if polys is None or len(polys) == 0:
        polys = ocr_dict.get("dt_polys") or []

    boxes: list[dict[str, Any]] = []
    for idx, text in enumerate(texts):
        t = str(text or "").strip()
        if not t or idx >= len(polys):
            continue
        raw_poly = polys[idx]
        try:
            poly_list = [[float(pt[0]), float(pt[1])] for pt in raw_poly]
        except Exception:
            continue
        if not poly_list:
            continue
        xs = [pt[0] for pt in poly_list]
        ys = [pt[1] for pt in poly_list]
        score = float(scores[idx]) if idx < len(scores) and scores[idx] is not None else None
        boxes.append(
            {
                "text": t,
                "score": score,
                "polygon": poly_list,
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "coord_mode": "pixel",
                "category": category,
            }
        )
    return boxes


def _group_boxes_into_y_lines(boxes: list[dict[str, Any]], line_tol_ratio: float = 0.5) -> list[tuple[float, str]]:
    """Group pixel boxes into horizontal lines preserving each line's mean vertical center."""
    if not boxes:
        return []
    heights: list[float] = []
    enriched: list[dict[str, Any]] = []
    for box in boxes:
        poly = box.get("polygon") or []
        bbox = box.get("bbox")
        if poly:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            x_min, y_min, y_max = min(xs), min(ys), max(ys)
        elif isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            x_min = float(bbox[0])
            y_min, y_max = float(bbox[1]), float(bbox[3])
        else:
            continue
        heights.append(max(y_max - y_min, 1.0))
        enriched.append({**box, "_y_center": (y_min + y_max) / 2.0, "_x_min": x_min})

    if not enriched:
        return []
    tol = max((statistics.median(heights) if heights else 20.0) * line_tol_ratio, 8.0)
    enriched.sort(key=lambda b: (b["_y_center"], b["_x_min"]))

    lines: list[list[dict[str, Any]]] = []
    line_means: list[float] = []
    for box in enriched:
        if not lines or abs(box["_y_center"] - line_means[-1]) > tol:
            lines.append([box])
            line_means.append(box["_y_center"])
        else:
            lines[-1].append(box)
            line_means[-1] = sum(b["_y_center"] for b in lines[-1]) / len(lines[-1])

    out: list[tuple[float, str]] = []
    for mean_y, line in zip(line_means, lines):
        line.sort(key=lambda b: b["_x_min"])
        txt = " ".join(str(b.get("text", "")).strip() for b in line if str(b.get("text", "")).strip())
        if txt:
            out.append((mean_y, txt))
    return out


def _enrich_sorted_boxes(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sort_ocr_boxes_reading_order(boxes)
    enriched: list[dict[str, Any]] = []
    for ob in ordered:
        pts = ob.get("polygon", [])
        xs = [float(p[0]) for p in pts] if pts else [0.0]
        ys = [float(p[1]) for p in pts] if pts else [0.0]
        enriched.append(
            {
                "text": ob["text"],
                "score": ob.get("score"),
                "polygon": pts,
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "coord_mode": "pixel",
                "category": str(ob.get("category", "line")),
            }
        )
    return enriched


def _unwrap_paddle_json(res: Any) -> dict[str, Any]:
    data = getattr(res, "json", res)
    data = data() if callable(data) else data
    if not isinstance(data, dict):
        return {}
    inner = data.get("res", data)
    return inner if isinstance(inner, dict) else {}


def _parse_plain_paddleocr_results(raw_results: Any) -> tuple[str, list[dict[str, Any]]]:
    boxes: list[dict[str, Any]] = []
    for res in raw_results or []:
        data = _unwrap_paddle_json(res)
        boxes.extend(_extract_ocr_dict_boxes(data, category="line"))
    return join_reading_order_lines(boxes), _enrich_sorted_boxes(boxes)


def _parse_ppstructure_v3_results(raw_results: Any) -> tuple[str, list[dict[str, Any]]]:
    """Parse PaddleOCR PP-StructureV3 results into Markdown+HTML tables plus reading-order boxes."""
    page_texts: list[str] = []
    all_boxes: list[dict[str, Any]] = []

    for res in raw_results or []:
        md_raw = getattr(res, "markdown", None)
        md_raw = md_raw() if callable(md_raw) else md_raw
        md_text = ""
        if isinstance(md_raw, dict):
            md_text = str(md_raw.get("markdown_texts") or md_raw.get("text") or "").strip()
        elif isinstance(md_raw, str):
            md_text = md_raw.strip()

        data = _unwrap_paddle_json(res)
        page_boxes = _extract_ocr_dict_boxes(data.get("overall_ocr_res") or {}, category="line")

        table_htmls: list[str] = []
        for tbl in data.get("table_res_list") or []:
            if not isinstance(tbl, dict):
                continue
            html_str = str(tbl.get("pred_html") or "").strip()
            if html_str:
                table_htmls.append(html_str)
            if not page_boxes:
                page_boxes.extend(_extract_ocr_dict_boxes(tbl.get("table_ocr_pred") or {}, category="table"))

        if not page_boxes:
            for blk in data.get("parsing_res_list") or []:
                if not isinstance(blk, dict):
                    continue
                txt = str(blk.get("block_content") or blk.get("text") or "").strip()
                bb = blk.get("block_bbox") or blk.get("bbox")
                if txt and isinstance(bb, (list, tuple)) and len(bb) >= 4:
                    x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                    page_boxes.append(
                        {
                            "text": txt,
                            "score": None,
                            "polygon": _bbox_to_polygon(x1, y1, x2, y2),
                            "bbox": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
                            "coord_mode": "pixel",
                            "category": str(blk.get("block_label") or "block"),
                        }
                    )

        if table_htmls and "<table" not in md_text.lower():
            md_text = (md_text + "\n\n" + "\n\n".join(table_htmls)).strip() if md_text else "\n\n".join(table_htmls)

        if not md_text and page_boxes:
            md_text = join_reading_order_lines(page_boxes)

        if md_text:
            page_texts.append(md_text)
        all_boxes.extend(page_boxes)

    return "\n\n".join(page_texts), _enrich_sorted_boxes(all_boxes)


def _infer_table_bbox(tbl: dict[str, Any]) -> tuple[float, float, float, float] | None:
    for key in ("bbox", "table_box", "box"):
        bb = tbl.get(key)
        if isinstance(bb, (list, tuple)) and len(bb) >= 4:
            try:
                x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
            except (TypeError, ValueError):
                pass
    xs: list[float] = []
    ys: list[float] = []
    for cell in tbl.get("cell_box_list") or []:
        if isinstance(cell, (list, tuple)) and len(cell) >= 4 and not isinstance(cell[0], (list, tuple)):
            try:
                xs.extend([float(cell[0]), float(cell[2])])
                ys.extend([float(cell[1]), float(cell[3])])
            except (TypeError, ValueError):
                pass
        elif isinstance(cell, (list, tuple)):
            for pt in cell:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    try:
                        xs.append(float(pt[0]))
                        ys.append(float(pt[1]))
                    except (TypeError, ValueError):
                        pass
    if xs and ys:
        return min(xs), min(ys), max(xs), max(ys)
    return None


def _parse_table_v2_results(raw_results: Any) -> tuple[str, list[dict[str, Any]]]:
    """Parse PaddleOCR TableRecognitionPipelineV2 (PP-TableMagic) into text + HTML tables."""
    page_texts: list[str] = []
    all_boxes: list[dict[str, Any]] = []

    for res in raw_results or []:
        data = _unwrap_paddle_json(res)
        overall_boxes = _extract_ocr_dict_boxes(data.get("overall_ocr_res") or {}, category="line")
        table_blocks: list[tuple[float, str]] = []
        table_regions: list[tuple[float, float, float, float]] = []

        for tbl in data.get("table_res_list") or []:
            if not isinstance(tbl, dict):
                continue
            html_str = str(tbl.get("pred_html") or "").strip()
            t_bbox = _infer_table_bbox(tbl)
            if t_bbox is not None:
                table_regions.append(t_bbox)
            if not overall_boxes:
                all_boxes.extend(_extract_ocr_dict_boxes(tbl.get("table_ocr_pred") or {}, category="table"))
            if html_str:
                y_anchor = ((t_bbox[1] + t_bbox[3]) / 2.0) if t_bbox is not None else float(len(table_blocks)) * 1e6
                table_blocks.append((y_anchor, html_str))

        if overall_boxes:
            all_boxes.extend(overall_boxes)

        if not table_blocks:
            txt = join_reading_order_lines(overall_boxes or all_boxes)
            if txt:
                page_texts.append(txt)
            continue

        non_table_boxes: list[dict[str, Any]] = []
        for b in overall_boxes:
            bb = b.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            cx = (float(bb[0]) + float(bb[2])) / 2.0
            cy = (float(bb[1]) + float(bb[3])) / 2.0
            inside_table = any(
                (rx1 - 4.0) <= cx <= (rx2 + 4.0) and (ry1 - 4.0) <= cy <= (ry2 + 4.0)
                for rx1, ry1, rx2, ry2 in table_regions
            )
            if not inside_table:
                non_table_boxes.append(b)

        ordered_segments = _group_boxes_into_y_lines(non_table_boxes) + table_blocks
        ordered_segments.sort(key=lambda item: item[0])
        page_texts.append("\n".join(seg for _, seg in ordered_segments if seg))

    return "\n\n".join(page_texts), _enrich_sorted_boxes(all_boxes)


def _maybe_downscale_image_for_paddle(image_path: Path, max_side: int) -> tuple[Path, float, Path | None]:
    """Downscale oversized scans above `max_side` px to prevent CPU OOM in PaddleOCR pipelines."""
    if max_side <= 0:
        return image_path, 1.0, None
    try:
        from PIL import Image  # type: ignore
    except ImportError:
        return image_path, 1.0, None

    try:
        with Image.open(image_path) as img:
            w, h = img.size
            longest = max(w, h)
            if longest <= max_side:
                return image_path, 1.0, None
            scale = max_side / float(longest)
            new_w = max(1, round(w * scale))
            new_h = max(1, round(h * scale))
            resample_ns = getattr(Image, "Resampling", Image)
            resized = img.convert("RGB").resize((new_w, new_h), resample=getattr(resample_ns, "LANCZOS"))
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_path = Path(tf.name)
            resized.save(tmp_path, format="PNG")
            return tmp_path, scale, tmp_path
    except Exception:
        return image_path, 1.0, None


def _rescale_boxes(boxes: list[dict[str, Any]], inv_scale: float) -> list[dict[str, Any]]:
    """Scale downscaled-image box/polygon coordinates back to original image pixel coordinates."""
    if not boxes or abs(inv_scale - 1.0) <= 1e-6:
        return boxes
    scaled: list[dict[str, Any]] = []
    for box in boxes:
        poly = box.get("polygon") or []
        new_poly = [[float(pt[0]) * inv_scale, float(pt[1]) * inv_scale] for pt in poly]
        bbox = box.get("bbox") or []
        new_bbox = [float(v) * inv_scale for v in bbox[:4]]
        scaled.append({**box, "polygon": new_poly, "bbox": new_bbox})
    return scaled


class PaddleOCRV5ThaiEngine(OCREngineAdapter):
    """Adapter for PaddleOCR PP-StructureV3 / PP-TableMagic (PP-OCRv5 Thai + HTML Tables)."""

    def __init__(self, spec: OCRModelSpec) -> None:
        self._spec = spec
        self._ocr: Any = None
        self._active_mode: str = "ocr"
        self._effective_max_side: int = 1600
        self._init_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    def _build_runtime_kwargs(self) -> tuple[dict[str, Any], str, str]:
        opts = self._spec.engine_options
        det_model = str(opts.get("det_model", "PP-OCRv5_server_det"))
        rec_model = str(opts.get("rec_model", "th_PP-OCRv5_mobile_rec"))
        use_gpu = bool(opts.get("use_gpu", False))
        cpu_threads = int(opts.get("cpu_threads", 4))
        prefer_engine = str(opts.get("engine", "auto")).lower()
        has_paddle = importlib.util.find_spec("paddle") is not None

        runtime_kwargs: dict[str, Any] = {}
        if prefer_engine == "onnxruntime" or (prefer_engine == "auto" and not has_paddle):
            runtime_kwargs.update(
                device="cpu",
                engine="onnxruntime",
                engine_config={
                    "onnxruntime": {
                        "device_type": "cpu",
                        "providers": ["CPUExecutionProvider"],
                        "intra_op_num_threads": cpu_threads,
                        "inter_op_num_threads": 1,
                        "execution_mode": "sequential",
                        "graph_optimization_level": 99,
                    }
                },
            )
        else:
            runtime_kwargs["device"] = "gpu:0" if use_gpu else "cpu"
            if not use_gpu:
                runtime_kwargs["cpu_threads"] = cpu_threads
                runtime_kwargs["enable_mkldnn"] = bool(opts.get("enable_mkldnn", False))
        return runtime_kwargs, det_model, rec_model

    def _ensure_ocr(self) -> Any:
        if self._ocr is not None:
            return self._ocr
        with self._init_lock:
            if self._ocr is not None:
                return self._ocr
            ensure_nonroot_user_env()
            opts = self._spec.engine_options
            use_gpu = bool(opts.get("use_gpu", False))
            if not use_gpu and not bool(opts.get("enable_mkldnn", False)):
                os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
                os.environ.setdefault("FLAGS_use_mkldnn", "0")
            import paddleocr  # type: ignore
            requested_mode = str(opts.get("pipeline", "pp_structurev3")).lower()
            use_table = bool(opts.get("use_table_recognition", True))
            if not use_table:
                requested_mode = "ocr"

            max_side = int(opts.get("max_side", 1920))
            if max_side > 0 and requested_mode in {"pp_structurev3", "table_v2"}:
                self._effective_max_side = max(1600, max_side)
            else:
                self._effective_max_side = max_side

            runtime_kwargs, det_model, rec_model = self._build_runtime_kwargs()
            if self._effective_max_side > 0:
                runtime_kwargs.setdefault("text_det_limit_side_len", self._effective_max_side)
                runtime_kwargs.setdefault("text_det_limit_type", "max")

            allow_plain_fallback = bool(opts.get("allow_plain_ocr_fallback", False))
            if requested_mode == "pp_structurev3":
                candidates = ["pp_structurev3", "table_v2"] + (["ocr"] if allow_plain_fallback else [])
            elif requested_mode == "table_v2":
                candidates = ["table_v2"] + (["ocr"] if allow_plain_fallback else [])
            else:
                candidates = ["ocr"]
            last_exc: Exception | None = None
            for mode in candidates:
                try:
                    if mode == "pp_structurev3":
                        cls = getattr(paddleocr, "PPStructureV3", None)
                        if cls is None:
                            continue
                        raw_kwargs: dict[str, Any] = {
                            "text_detection_model_name": det_model,
                            "text_recognition_model_name": rec_model,
                            "use_doc_orientation_classify": False,
                            "use_doc_unwarping": False,
                            "use_textline_orientation": False,
                            "use_table_recognition": True,
                            "use_seal_recognition": False,
                            "use_formula_recognition": False,
                            "use_chart_recognition": False,
                            **runtime_kwargs,
                        }
                        self._ocr = cls(**_filter_callable_kwargs(cls, raw_kwargs))
                        self._active_mode = "pp_structurev3"
                        return self._ocr
                    if mode == "table_v2":
                        cls = getattr(paddleocr, "TableRecognitionPipelineV2", None)
                        if cls is None:
                            continue
                        raw_kwargs = {
                            "text_detection_model_name": det_model,
                            "text_recognition_model_name": rec_model,
                            "use_doc_orientation_classify": False,
                            "use_doc_unwarping": False,
                            "use_ocr_model": True,
                            **runtime_kwargs,
                        }
                        self._ocr = cls(**_filter_callable_kwargs(cls, raw_kwargs))
                        self._active_mode = "table_v2"
                        return self._ocr
                    cls = getattr(paddleocr, "PaddleOCR")
                    raw_kwargs = {
                        "text_detection_model_name": det_model,
                        "text_recognition_model_name": rec_model,
                        "use_doc_orientation_classify": False,
                        "use_doc_unwarping": False,
                        "use_textline_orientation": False,
                        **runtime_kwargs,
                    }
                    self._ocr = cls(**_filter_callable_kwargs(cls, raw_kwargs))
                    self._active_mode = "ocr"
                    return self._ocr
                except Exception as exc:
                    last_exc = exc
                    print(
                        f"[PaddleOCR] WARNING: '{mode}' pipeline init failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue

            if last_exc is not None:
                exc_msg = f"{type(last_exc).__name__}: {last_exc}"
                if "doc-parser" in exc_msg or "DependencyError" in exc_msg:
                    raise RuntimeError(
                        f"{last_exc} (Hint: install `pip install \"paddleocr[doc-parser]>=3.0.0\"`)"
                    ) from last_exc
                raise last_exc
            raise RuntimeError("No supported PaddleOCR pipeline class found in `paddleocr` package.")

    async def predict_page(
        self,
        image_path: Path,
        spec: OCRModelSpec,
        timeout_s: float,
        ground_truth_hint: str = "",
    ) -> OCRPagePrediction:
        start_t = time.perf_counter()

        def _run() -> tuple[str, list[dict[str, Any]]]:
            pipeline = self._ensure_ocr()
            infer_path, scale, tmp_path = _maybe_downscale_image_for_paddle(
                image_path,
                self._effective_max_side,
            )
            try:
                with self._predict_lock:
                    raw_results = pipeline.predict(input=str(infer_path))
                if self._active_mode == "pp_structurev3":
                    text, boxes = _parse_ppstructure_v3_results(raw_results)
                elif self._active_mode == "table_v2":
                    text, boxes = _parse_table_v2_results(raw_results)
                else:
                    text, boxes = _parse_plain_paddleocr_results(raw_results)
                if scale > 0.0 and abs(scale - 1.0) > 1e-6:
                    boxes = _rescale_boxes(boxes, 1.0 / scale)
                return text, boxes
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                gc.collect()

        try:
            text, boxes = await asyncio.to_thread(_run)
            return OCRPagePrediction(
                success=True,
                text=text.strip(),
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
                boxes=boxes,
            )
        except Exception as exc:
            return OCRPagePrediction(
                success=False,
                text="",
                latency_ms=(time.perf_counter() - start_t) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )


class MockOCREngine(OCREngineAdapter):
    """Deterministic simulator for all 9 models when running `--backend mock` without GPUs."""

    _PROFILE_PARAMS: dict[str, tuple[float, float, bool]] = {
        "tesseract5-tha": (0.14, 180.0, False),
        "akson-ocr-lite": (0.06, 95.0, False),
        "openthai-ocr-md-2.0": (0.04, 140.0, True),
        "openthai-ocr-md-2.1": (0.025, 130.0, True),
        "typhoon-ocr-2": (0.03, 155.0, True),
        "qwen36-35b-a3b-vlm": (0.02, 260.0, True),
        "docling-easyocr": (0.11, 220.0, False),
        "paddleocr-ppocrv5-thai": (0.05, 110.0, False),
        "openthai2.0-qwen3.8-27b": (0.018, 290.0, True),
    }

    async def predict_page(
        self,
        image_path: Path,
        spec: OCRModelSpec,
        timeout_s: float,
        ground_truth_hint: str = "",
    ) -> OCRPagePrediction:
        err_rate, base_ms, is_vlm = self._PROFILE_PARAMS.get(spec.name, (0.05, 120.0, False))
        rng = random.Random(f"{spec.name}:{image_path.name}")
        delay_s = max(0.002, (base_ms * (0.85 + rng.random() * 0.35)) / 5000.0)
        await asyncio.sleep(delay_s)

        chars = list(ground_truth_hint or "ทดสอบระบบอ่านเอกสารราชการไทย")
        mutated: list[str] = []
        i = 0
        while i < len(chars):
            ch = chars[i]
            roll = rng.random()
            if ch != " " and roll < err_rate * 0.45:
                # Simulated omission (deletion)
                i += 1
                continue
            if ch != " " and roll < err_rate * 0.85:
                # Simulated substitution
                mutated.append("ด" if ch != "ด" else "ต")
                i += 1
                continue
            mutated.append(ch)
            if ch != " " and roll < err_rate:
                mutated.append(" ")
            i += 1

        text = "".join(mutated)
        sim_latency_ms = base_ms * (0.82 + rng.random() * 0.45)
        out_tokens = max(16, len(text) // 3)
        ttft_ms = sim_latency_ms * 0.28 if is_vlm else None
        decode_tps = (out_tokens / max((sim_latency_ms * 0.72) / 1000.0, 1e-3)) if is_vlm else None
        return OCRPagePrediction(
            success=True,
            text=text,
            latency_ms=sim_latency_ms,
            ttft_ms=ttft_ms,
            decode_tps=decode_tps,
            prompt_tokens=1024 if is_vlm else 0,
            output_tokens=out_tokens if is_vlm else 0,
        )


def create_ocr_engine(
    spec: OCRModelSpec,
    backend_override: str | None = None,
    env_overrides: dict[str, str] | None = None,
) -> OCREngineAdapter:
    """Factory creating the requested OCR or VLM engine adapter."""
    if backend_override == "mock" or spec.engine_type == "mock":
        return MockOCREngine()
    if spec.engine_type == "vllm_vision":
        return VLLMVisionEngine(max_connections=max(spec.concurrency + 8, 16))
    if spec.engine_type == "openthai_md":
        return OpenThaiMarkdownEngine(max_connections=max(spec.concurrency + 8, 16))
    if spec.engine_type == "tesseract":
        return TesseractEngine(env_overrides=env_overrides)
    if spec.engine_type == "akson_ocr":
        return AksonOCREngine(env_overrides=env_overrides)
    if spec.engine_type == "docling_easyocr":
        return DoclingEasyOCREngine(spec)
    if spec.engine_type == "paddleocr_v5_thai":
        return PaddleOCRV5ThaiEngine(spec)
    raise ValueError(f"Unsupported OCR engine_type: '{spec.engine_type}'")
