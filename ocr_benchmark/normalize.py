"""Thai OCR canonical text normalization and markup stripping helpers."""

from __future__ import annotations

import html
import re
import unicodedata

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", flags=re.DOTALL)
_BLOCK_BREAK_TAG_RE = re.compile(r"</?(?:br|tr|p|div|li|h[1-6])\b[^>]*>", flags=re.IGNORECASE)
_CELL_BREAK_TAG_RE = re.compile(r"</?(?:td|th)\b[^>]*>", flags=re.IGNORECASE)
_ANY_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$", flags=re.MULTILINE)
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", flags=re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+", flags=re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"\*\*|__|\*")
_LATEX_BLOCK_RE = re.compile(r"\$\$(.*?)\$\$", flags=re.DOTALL)
_LATEX_INLINE_RE = re.compile(r"(?<!\\)\$(.+?)(?<!\\)\$")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
_DECOMPOSED_SARA_AM_RE = re.compile(r"\u0e4d\s*\u0e32")
_WHITESPACE_RE = re.compile(r"\s+")


def strip_thinking_and_fences(text: str) -> str:
    """Remove VLM <think> blocks and outer Markdown code fences."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def flatten_markup_to_text(text: str) -> str:
    """Convert HTML tables/tags, Markdown formatting, and LaTeX delimiters to plain reading text."""
    if not text:
        return ""
    out = _BLOCK_BREAK_TAG_RE.sub("\n", text)
    out = _CELL_BREAK_TAG_RE.sub(" ", out)
    out = _ANY_HTML_TAG_RE.sub(" ", out)
    out = html.unescape(out)

    out = _LATEX_BLOCK_RE.sub(r" \1 ", out)
    out = _LATEX_INLINE_RE.sub(r" \1 ", out)

    out = _MD_TABLE_SEP_RE.sub(" ", out)
    out = out.replace("|", " ")
    out = _MD_HEADING_RE.sub("", out)
    out = _MD_BULLET_RE.sub("", out)
    out = _MD_EMPHASIS_RE.sub("", out)
    return out


def normalize_thai_ocr_text(text: str, strip_markup: bool = True) -> str:
    """Normalize Thai Unicode characters, SARA AM, zero-width glyphs, and whitespace."""
    if not text:
        return ""
    cleaned = strip_thinking_and_fences(text)
    if strip_markup:
        cleaned = flatten_markup_to_text(cleaned)

    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = _DECOMPOSED_SARA_AM_RE.sub("\u0e33", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
