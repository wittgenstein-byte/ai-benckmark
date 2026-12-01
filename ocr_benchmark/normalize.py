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

_LATEX_ENV_WRAPPER_RE = re.compile(
    r"\\(?:begin|end)\{(?:table\*?|center|flushleft|flushright|minipage)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?",
    flags=re.IGNORECASE,
)
_LATEX_RULE_WITH_ARG_RE = re.compile(
    r"\\(?:cline|cmidrule|vspace\*?|hspace\*?|addlinespace)\s*(?:\([^)]*\))?\s*(?:\[[^\]]*\])?\s*(?:\{[^}]*\})?",
    flags=re.IGNORECASE,
)
_LATEX_SETLEN_RE = re.compile(r"\\setlength\s*\{[^}]*\}\s*\{[^}]*\}", flags=re.IGNORECASE)
_LATEX_STANDALONE_CMD_RE = re.compile(
    r"\\(?:hline|toprule|midrule|bottomrule|vline|tabularnewline|centering|raggedright|raggedleft|"
    r"noindent|footnotesize|scriptsize|tiny|small|normalsize|large|Large|LARGE|huge|Huge|"
    r"bfseries|itshape|mdseries|rmfamily|sffamily|ttfamily|newline|par|item|label\{[^}]*\})\b"
)
_LATEX_SPACE_CMD_RE = re.compile(r"\\(?:qquad|quad|,|;|:|!)")
_LATEX_ROWBREAK_RE = re.compile(r"\\\\(?:\*?\s*\[[^\]]*\])?")

_UNWRAP_1ARG_COMMANDS = (
    "textbf",
    "textit",
    "underline",
    "emph",
    "textrm",
    "textsf",
    "texttt",
    "text",
    "mathrm",
    "mathbf",
    "mathit",
    "mathsf",
    "mbox",
    "hbox",
    "section*",
    "section",
    "subsection*",
    "subsection",
    "subsubsection*",
    "subsubsection",
    "caption",
    "title",
)
_UNWRAP_1ARG_START_RE = re.compile(
    r"\\(" + "|".join(re.escape(c) for c in _UNWRAP_1ARG_COMMANDS) + r")(?:\s*\[[^\]]*\])?\s*\{"
)
_UNWRAP_MULTIARG_START_RE = re.compile(r"\\(resizebox|scalebox|rotatebox|parbox)(?:\s*\[[^\]]*\])?\s*\{")


def read_balanced_braces(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """Read `{...}` starting at `open_brace_idx` and return `(inner, next_idx_after_close)`."""
    if open_brace_idx < 0 or open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    i = open_brace_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i], i + 1
        i += 1
    return None


def _unwrap_latex_commands(text: str) -> str:
    """Iteratively unwrap LaTeX formatting and box wrapper commands while preserving inner text."""
    out = text
    for _ in range(6):
        changed = False

        # Unwrap 2-arg / 3-arg box wrappers (keep final content brace)
        pos = 0
        buf: list[str] = []
        while pos < len(out):
            m = _UNWRAP_MULTIARG_START_RE.search(out, pos)
            if not m:
                buf.append(out[pos:])
                break
            cmd = m.group(1)
            arg_count = 3 if cmd == "resizebox" else 2
            cur = m.end() - 1
            last_inner = None
            ok = True
            for _arg_idx in range(arg_count):
                while cur < len(out) and out[cur].isspace():
                    cur += 1
                if cur < len(out) and out[cur] == "[":
                    close_sq = out.find("]", cur + 1)
                    if close_sq != -1:
                        cur = close_sq + 1
                        while cur < len(out) and out[cur].isspace():
                            cur += 1
                res = read_balanced_braces(out, cur)
                if res is None:
                    ok = False
                    break
                last_inner, cur = res
            if ok and last_inner is not None:
                buf.append(out[pos : m.start()])
                buf.append(last_inner)
                pos = cur
                changed = True
            else:
                buf.append(out[pos : m.end()])
                pos = m.end()
        out = "".join(buf)

        # Unwrap 1-arg commands
        pos = 0
        buf = []
        while pos < len(out):
            m = _UNWRAP_1ARG_START_RE.search(out, pos)
            if not m:
                buf.append(out[pos:])
                break
            res = read_balanced_braces(out, m.end() - 1)
            if res is None:
                buf.append(out[pos : m.end()])
                pos = m.end()
                continue
            inner, next_idx = res
            buf.append(out[pos : m.start()])
            buf.append(inner)
            pos = next_idx
            changed = True
        out = "".join(buf)

        if not changed:
            break
    return out


def clean_latex_inline_markup(text: str) -> str:
    """Strip inline LaTeX commands, math delimiters, rules, and unescape symbols cleanly."""
    if not text:
        return ""
    out = text
    out = _LATEX_ENV_WRAPPER_RE.sub(" ", out)
    out = _LATEX_BLOCK_RE.sub(r" \1 ", out)
    out = _LATEX_INLINE_RE.sub(r" \1 ", out)
    out = _unwrap_latex_commands(out)
    out = _LATEX_SETLEN_RE.sub(" ", out)
    out = _LATEX_RULE_WITH_ARG_RE.sub(" ", out)
    out = _LATEX_STANDALONE_CMD_RE.sub(" ", out)
    out = _LATEX_SPACE_CMD_RE.sub(" ", out)
    out = _LATEX_ROWBREAK_RE.sub(" ", out)

    # Unescape LaTeX literal special characters
    for esc, lit in (
        (r"\%", "%"),
        (r"\&", "&"),
        (r"\_", "_"),
        (r"\#", "#"),
        (r"\$", "$"),
        (r"\{", "{"),
        (r"\}", "}"),
    ):
        out = out.replace(esc, lit)
    return out


_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_ANNOTATION_KEYWORDS = (
    r"signed|signature|sign|qr[\s_-]*code|qr|bar[\s_-]*code|barcode|"
    r"stamp|seal|logo|garuda|emblem|image|img|figure|fig|photo|picture|icon|"
    r"chart|diagram|handwrit(?:ing|ten)|scribble|illegible|unreadable|unclear|"
    r"redacted|masked|blank|empty|checkbox|checked|unchecked|tick|watermark|"
    r"ลายเซ็น|ลายมือชื่อ|ลงนาม|ตราประทับ|ตรายาง|ตราครุฑ|ครุฑ|"
    r"คิวอาร์โค้ด|บาร์โค้ด|โลโก้|รูปภาพ|ภาพประกอบ|อ่านไม่ออก|ไม่ชัดเจน"
)
_ANNOTATION_BRACKET_RE = re.compile(
    r"\[\s*(?:" + _ANNOTATION_KEYWORDS + r")(?:\s*[:\-][^\]]*)?\s*\]",
    flags=re.IGNORECASE,
)
_ANNOTATION_ANGLE_RE = re.compile(
    r"<\s*(?:signed|signature|qr[\s_-]*code|bar[\s_-]*code|stamp|seal|logo|garuda|illegible|unreadable|blank)\s*>",
    flags=re.IGNORECASE,
)
_SPACED_DOTS_LEADER_RE = re.compile(r"(?:\.\s+){2,}\.?")
_MULTI_DOT_LEADER_RE = re.compile(r"\.{2,}|[\u2026\u22ef\ufe19]+|_{2,}|~{2,}|={2,}")
_HYPHEN_DASH_RE = re.compile(r"[-\u2010-\u2015\u2212\ufe58\ufe63\uff0d]+")


def clean_ocr_eval_artifacts(text: str) -> str:
    """Remove non-text placeholder tags ([SIGNED], [QRCODE]), dotted fill leaders, and hyphens/dashes."""
    if not text:
        return ""
    out = _MD_IMAGE_RE.sub(" ", text)
    out = _ANNOTATION_BRACKET_RE.sub(" ", out)
    out = _ANNOTATION_ANGLE_RE.sub(" ", out)
    out = _SPACED_DOTS_LEADER_RE.sub(" ", out)
    out = _MULTI_DOT_LEADER_RE.sub(" ", out)
    out = _HYPHEN_DASH_RE.sub(" ", out)
    return out


def normalize_thai_chars(text: str) -> str:
    """Normalize Thai Unicode NFC, decomposed SARA AM, zero-width chars, and whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _DECOMPOSED_SARA_AM_RE.sub("\u0e33", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def strip_thinking_and_fences(text: str) -> str:
    """Remove VLM <think> blocks and outer Markdown code fences."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def flatten_markup_to_text(text: str, table_mode: str = "row_major") -> str:
    """Convert LaTeX/HTML/Markdown tables and inline formatting to plain reading text."""
    if not text:
        return ""
    from ocr_benchmark.table_parser import flatten_tables_in_text

    out = flatten_tables_in_text(text, mode=table_mode)

    out = _BLOCK_BREAK_TAG_RE.sub("\n", out)
    out = _CELL_BREAK_TAG_RE.sub(" ", out)
    out = _ANY_HTML_TAG_RE.sub(" ", out)
    out = html.unescape(out)

    out = clean_latex_inline_markup(out)

    out = _MD_TABLE_SEP_RE.sub(" ", out)
    out = out.replace("|", " ")
    out = _MD_HEADING_RE.sub("", out)
    out = _MD_BULLET_RE.sub("", out)
    out = _MD_EMPHASIS_RE.sub("", out)
    out = clean_ocr_eval_artifacts(out)
    return out


def normalize_thai_ocr_text(text: str, strip_markup: bool = True) -> str:
    """Normalize Thai Unicode characters, SARA AM, zero-width glyphs, and whitespace."""
    if not text:
        return ""
    cleaned = strip_thinking_and_fences(text)
    if strip_markup:
        cleaned = flatten_markup_to_text(cleaned)
    return normalize_thai_chars(cleaned)
