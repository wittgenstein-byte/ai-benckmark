"""Pure-Python LaTeX/HTML/Markdown table parser, smart cell-merged flattener, and Zhang-Shasha TEDS."""

from __future__ import annotations

import html as html_lib
import re
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from ocr_benchmark._editdist import levenshtein_distance

from ocr_benchmark.normalize import (
    _UNWRAP_1ARG_START_RE,
    clean_latex_inline_markup,
    clean_ocr_eval_artifacts,
    normalize_thai_chars,
    read_balanced_braces,
    strip_thinking_and_fences,
)

_LATEX_TABULAR_BEGIN_RE = re.compile(
    r"\\begin\{(tabular\*?|tabularx|longtable|array)\}",
    flags=re.IGNORECASE,
)
_LATEX_TABLE_ENV_WRAPPER_RE = re.compile(
    r"\\(?:begin|end)\{(?:table\*?)\}(?:\[[^\]]*\])?",
    flags=re.IGNORECASE,
)
_MULTICOLUMN_RE = re.compile(r"^\s*\\multicolumn\s*\{(\d+)\}\s*\{")
_MULTIROW_RE = re.compile(r"^\s*\\multirow(?:\s*\[[^\]]*\])?\s*\{(-?\d+)\}\s*(\{|[ *=])")
_MAKECELL_START_RE = re.compile(r"\\(?:makecell|thead)(?:\s*\[[^\]]*\])?\s*\{")
_HLINE_TOKEN_RE = re.compile(r"\\(?:hline|toprule|midrule|bottomrule)\b")
_CLINE_TOKEN_RE = re.compile(r"\\(?:cline|cmidrule(?:\([^)]*\))?)\s*\{[^}]*\}")
_LONGTABLE_SECTION_RE = re.compile(r"\\(?:endfirsthead|endhead|endfoot|endlastfoot|kill)\b", flags=re.IGNORECASE)
_LONGTABLE_REPEAT_HEAD_RE = re.compile(r"\\endfirsthead\b.*?\\endhead\b", flags=re.IGNORECASE | re.DOTALL)
_LONGTABLE_REPEAT_FOOT_RE = re.compile(r"\\endfoot\b.*?\\endlastfoot\b", flags=re.IGNORECASE | re.DOTALL)
_CELL_LEADING_STYLE_RE = re.compile(
    r"^(?:\s*\\(?:rowcolor|cellcolor)(?:\s*\[[^\]]*\])?\s*\{[^}]*\}|\s*\\(?:centering|raggedright|raggedleft|noindent)\b)+",
    flags=re.IGNORECASE,
)
_INNER_ENV_BEGIN_RE = re.compile(
    r"\\begin\{(tabular\*?|tabularx|array|matrix|pmatrix|bmatrix|vmatrix|Bmatrix|Vmatrix|aligned|align\*?|cases|split|gathered|subarray)\}",
    flags=re.IGNORECASE,
)
_INNER_ENV_END_RE = re.compile(
    r"\\end\{(tabular\*?|tabularx|array|matrix|pmatrix|bmatrix|vmatrix|Bmatrix|Vmatrix|aligned|align\*?|cases|split|gathered|subarray)\}",
    flags=re.IGNORECASE,
)
_ROW_END_RE = re.compile(r"\\\\(?:\*?\s*\[[^\]]*\])?|\\tabularnewline\b")
_HTML_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", flags=re.IGNORECASE | re.DOTALL)
_MD_SEP_LINE_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-*:?\s*\|?\s*$")

_ESC_AMP_SENTINEL = "\x00ESC_AMP\x00"
_INNER_NL_SENTINEL = "\x00CELL_NL\x00"


@dataclass
class TableCell:
    """Single table cell with span metadata and header flag."""

    text: str
    rowspan: int = 1
    colspan: int = 1
    is_header: bool = False


@dataclass
class ParsedTable:
    """Normalized 2D table representation extracted from LaTeX, HTML, or Markdown."""

    rows: list[list[TableCell]]
    source_format: str
    is_valid: bool = True
    validation_notes: list[str] = field(default_factory=list)
    parse_valid: bool = True
    render_valid: bool = True
    grid_strict_valid: bool = True
    row_consistency: float = 1.0
    target_cols: int = 0
    declared_cols: int | None = None
    overflow_rows: list[int] = field(default_factory=list)
    underflow_rows: list[int] = field(default_factory=list)
    has_row_overflow: bool = False
    has_row_underflow: bool = False
    has_dangling_rowspan: bool = False
    has_span_collision: bool = False
    row_barriers: list[bool] = field(default_factory=list)

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def num_cols(self) -> int:
        if self.target_cols > 0:
            return self.target_cols
        if not self.rows:
            return 0
        return max(sum(max(1, c.colspan) for c in row) for row in self.rows)

    @property
    def cell_count(self) -> int:
        return sum(1 for row in self.rows for cell in row if cell.text.strip())

    def to_dataframe_grid(self) -> tuple[list[list[str]], dict[str, Any]]:
        """Normalize into a rectangular grid for downstream DataFrame/Excel export (never for TEDS)."""
        matrix = self.expand_to_matrix()
        meta = {
            "source_format": self.source_format,
            "target_cols": self.target_cols,
            "declared_cols": self.declared_cols,
            "parse_valid": self.parse_valid,
            "render_valid": self.render_valid,
            "grid_strict_valid": self.grid_strict_valid,
            "row_consistency": self.row_consistency,
            "has_row_overflow": self.has_row_overflow,
            "has_row_underflow": self.has_row_underflow,
            "overflow_rows": list(self.overflow_rows),
            "underflow_rows": list(self.underflow_rows),
            "validation_notes": list(self.validation_notes),
        }
        return matrix, meta

    def expand_to_matrix(self) -> list[list[str]]:
        """Expand cells with rowspan/colspan into a dense R x C grid of cell texts."""
        if not self.rows:
            return []
        num_r = len(self.rows)
        # Estimate grid width safely across spans
        grid: list[list[str | None]] = []
        for r_idx, row in enumerate(self.rows):
            while len(grid) <= r_idx:
                grid.append([])
            c_idx = 0
            for cell in row:
                while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                    c_idx += 1
                rs = max(1, cell.rowspan)
                cs = max(1, cell.colspan)
                for dr in range(rs):
                    rr = r_idx + dr
                    while len(grid) <= rr:
                        grid.append([])
                    while len(grid[rr]) < c_idx + cs:
                        grid[rr].append(None)
                    for dc in range(cs):
                        if dr == 0 and dc == 0:
                            grid[rr][c_idx + dc] = cell.text
                        else:
                            grid[rr][c_idx + dc] = ""
                c_idx += cs
        max_c = max((len(r) for r in grid), default=0)
        return [[(r[c] if c < len(r) and r[c] is not None else "") for c in range(max_c)] for r in grid[:num_r]]

    def serialize(self, mode: str = "row_major") -> str:
        """Flatten the 2D table into a linear string under `row_major`, `col_major`, or `header_col_major`."""
        matrix = self.expand_to_matrix()
        if not matrix:
            return ""
        num_r = len(matrix)
        num_c = len(matrix[0]) if num_r else 0
        parts: list[str] = []
        if mode == "col_major":
            for c in range(num_c):
                for r in range(num_r):
                    val = matrix[r][c].strip()
                    if val:
                        parts.append(val)
        elif mode == "header_col_major":
            if num_r >= 1:
                for c in range(num_c):
                    val = matrix[0][c].strip()
                    if val:
                        parts.append(val)
            for c in range(num_c):
                for r in range(1, num_r):
                    val = matrix[r][c].strip()
                    if val:
                        parts.append(val)
        else:
            for r in range(num_r):
                for c in range(num_c):
                    val = matrix[r][c].strip()
                    if val:
                        parts.append(val)
        return normalize_thai_chars(" ".join(parts))

    def to_canonical_html(self) -> str:
        """Render table as canonical PubTabNet-style HTML (`<table><tr><td ...>`)."""
        row_html: list[str] = []
        for row in self.rows:
            cell_html: list[str] = []
            for cell in row:
                attrs: list[str] = []
                if cell.rowspan > 1:
                    attrs.append(f'rowspan="{cell.rowspan}"')
                if cell.colspan > 1:
                    attrs.append(f'colspan="{cell.colspan}"')
                attr_str = (" " + " ".join(attrs)) if attrs else ""
                escaped = html_lib.escape(normalize_thai_chars(cell.text))
                cell_html.append(f"<td{attr_str}>{escaped}</td>")
            row_html.append("<tr>" + "".join(cell_html) + "</tr>")
        return "<table>" + "".join(row_html) + "</table>"


def validate_table_grid(
    rows: list[list[TableCell]],
    source_format: str,
    parse_ok: bool,
    declared_cols: int | None = None,
    base_notes: list[str] | None = None,
    row_barriers: list[bool] | None = None,
) -> ParsedTable:
    """Expand cells with colspan/rowspan into a 2D occupancy grid and score multi-level validity."""
    notes = list(base_notes or [])
    num_r = len(rows)
    if num_r == 0:
        return ParsedTable(
            rows=[],
            source_format=source_format,
            is_valid=False,
            validation_notes=notes,
            parse_valid=False,
            render_valid=False,
            grid_strict_valid=False,
            row_consistency=0.0,
            target_cols=declared_cols or 0,
            declared_cols=declared_cols,
        )

    occupied: set[tuple[int, int]] = set()
    row_collisions = [False] * num_r
    span_collision = False
    dangling_rowspan = False

    for r_idx, row in enumerate(rows):
        c_idx = 0
        for cell in row:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            rs = max(1, cell.rowspan)
            cs = max(1, cell.colspan)
            if r_idx + rs > num_r:
                dangling_rowspan = True
            for dr in range(rs):
                rr = r_idx + dr
                if rr >= num_r:
                    break
                for dc in range(cs):
                    coord = (rr, c_idx + dc)
                    if coord in occupied:
                        span_collision = True
                        row_collisions[rr] = True
                    occupied.add(coord)
            c_idx += cs

    row_max_extents: list[int] = []
    row_filled_slots: list[int] = []
    for r_idx in range(num_r):
        cols_in_row = [c for (r, c) in occupied if r == r_idx]
        max_ext = (max(cols_in_row) + 1) if cols_in_row else 0
        filled = len(cols_in_row)
        row_max_extents.append(max_ext)
        row_filled_slots.append(filled)

    eff_widths = [
        (filled if filled == max_ext else max_ext)
        for max_ext, filled in zip(row_max_extents, row_filled_slots)
        if max_ext > 0
    ]
    if eff_widths:
        counts = Counter(eff_widths)
        header_w = eff_widths[0]
        modal_cols = max(
            counts.keys(),
            key=lambda w: (counts[w], 1 if w == header_w else 0, -w),
        )
    else:
        modal_cols = 0

    if declared_cols is not None and declared_cols > 0:
        target_cols = declared_cols
        if modal_cols > 0 and modal_cols != declared_cols:
            notes.append(f"colspec_mismatch:declared={declared_cols},modal={modal_cols}")
    else:
        target_cols = modal_cols

    overflow_rows: list[int] = []
    underflow_rows: list[int] = []
    consistent_rows = 0
    for r_idx in range(num_r):
        max_ext = row_max_extents[r_idx]
        filled = row_filled_slots[r_idx]
        if target_cols > 0 and max_ext > target_cols:
            overflow_rows.append(r_idx)
        if target_cols > 0 and (filled < target_cols or max_ext < target_cols):
            underflow_rows.append(r_idx)
        if target_cols > 0 and max_ext == target_cols and filled == target_cols and not row_collisions[r_idx]:
            consistent_rows += 1

    has_overflow = bool(overflow_rows)
    has_underflow = bool(underflow_rows)
    if has_overflow:
        notes.append(f"row_overflow:{overflow_rows}")
    if has_underflow:
        notes.append(f"row_underflow:{underflow_rows}")
    if dangling_rowspan:
        notes.append("dangling_rowspan")
    if span_collision:
        notes.append("span_collision")

    parse_valid = bool(parse_ok and num_r > 0)
    render_valid = bool(parse_valid and target_cols > 0 and not has_overflow and not span_collision)
    grid_strict_valid = bool(render_valid and not has_underflow and not dangling_rowspan)
    row_consistency = (consistent_rows / num_r) if (parse_valid and num_r > 0) else 0.0

    return ParsedTable(
        rows=rows,
        source_format=source_format,
        is_valid=grid_strict_valid,
        validation_notes=notes,
        parse_valid=parse_valid,
        render_valid=render_valid,
        grid_strict_valid=grid_strict_valid,
        row_consistency=row_consistency,
        target_cols=target_cols,
        declared_cols=declared_cols,
        overflow_rows=overflow_rows,
        underflow_rows=underflow_rows,
        has_row_overflow=has_overflow,
        has_row_underflow=has_underflow,
        has_dangling_rowspan=dangling_rowspan,
        has_span_collision=span_collision,
        row_barriers=list(row_barriers) if row_barriers is not None else [False] * num_r,
    )


def _is_thai_char(ch: str) -> bool:
    return "\u0e00" <= ch <= "\u0e7f"


def join_thai_multiline_fragments(fragments: list[str], join_mode: str = "smart_thai") -> str:
    """Join continuation line fragments belonging to the same table cell."""
    cleaned_parts: list[str] = []
    for frag in fragments:
        cleaned = normalize_thai_chars(clean_ocr_eval_artifacts(clean_latex_inline_markup(frag)))
        if cleaned:
            cleaned_parts.append(cleaned)
    if not cleaned_parts:
        return ""
    if join_mode == "space":
        return normalize_thai_chars(" ".join(cleaned_parts))

    merged = cleaned_parts[0]
    for nxt in cleaned_parts[1:]:
        if not merged:
            merged = nxt
            continue
        if _is_thai_char(merged[-1]) and _is_thai_char(nxt[0]):
            merged = merged + nxt
        else:
            merged = merged + " " + nxt
    return normalize_thai_chars(merged)


def _protect_inner_latex_cell_commands(body: str) -> str:
    """Protect escaped `\\&`, nested environments, and `\\\\` nested inside braces/inner envs."""
    # Unwrap \makecell{...} / \thead{...} and nested tabular/matrix envs by replacing internal \\ with sentinel
    out: list[str] = []
    i = 0
    n = len(body)
    brace_depth = 0
    inner_env_depth = 0
    while i < n:
        m_env_begin = _INNER_ENV_BEGIN_RE.match(body, i)
        if m_env_begin:
            inner_env_depth += 1
            next_pos = m_env_begin.end()
            env_low = m_env_begin.group(1).lower()
            if env_low in {"tabular", "tabular*", "tabularx", "array"}:
                req_b = 2 if env_low in {"tabular*", "tabularx"} else 1
                next_pos = _skip_optional_bracket_and_braces(body, next_pos, req_b)
            out.append(" ")
            i = next_pos
            continue
        m_env_end = _INNER_ENV_END_RE.match(body, i)
        if m_env_end and inner_env_depth > 0:
            inner_env_depth -= 1
            out.append(" ")
            i = m_env_end.end()
            continue
        if body[i : i + 2] == "\\\\":
            if brace_depth > 0 or inner_env_depth > 0:
                out.append(_INNER_NL_SENTINEL)
            else:
                out.append("\\\\")
            i += 2
            continue
        if body[i : i + 2] == r"\&":
            out.append(_ESC_AMP_SENTINEL)
            i += 2
            continue
        if inner_env_depth > 0 and body[i] == "&":
            out.append(" ")
            i += 1
            continue
        if brace_depth == 0:
            m = _MAKECELL_START_RE.match(body, i)
            if m:
                res = read_balanced_braces(body, m.end() - 1)
                if res is not None:
                    inner, next_idx = res
                    inner_safe = _ROW_END_RE.sub(_INNER_NL_SENTINEL, inner).replace(r"\&", _ESC_AMP_SENTINEL)
                    out.append(inner_safe)
                    i = next_idx
                    continue
        ch = body[i]
        if ch == "\\" and i + 1 < n and body[i + 1] in "{}":
            out.append(body[i : i + 2])
            i += 2
            continue
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level_ampersands(row_str: str) -> list[str]:
    """Split a LaTeX row on unescaped `&` at brace depth 0."""
    cells: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(row_str)
    while i < n:
        if row_str[i : i + 2] == "\\\\":
            cur.append("\\\\")
            i += 2
            continue
        ch = row_str[i]
        if ch == "\\" and i + 1 < n and row_str[i + 1] in "{}&":
            cur.append(row_str[i : i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "&" and depth == 0:
            cells.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur))
    return cells


def _parse_latex_cell_meta(raw_cell: str) -> tuple[list[str], int, int]:
    """Extract `(line_fragments, rowspan, colspan)` from a raw LaTeX table cell."""
    text = raw_cell.strip()
    rowspan = 1
    colspan = 1

    # Unwrap \multicolumn{n}{align}{content} and \multirow{n}{width}{content} (in either nesting order)
    for _ in range(4):
        text = _CELL_LEADING_STYLE_RE.sub("", text).strip()
        mc_m = _MULTICOLUMN_RE.match(text)
        if mc_m:
            colspan = max(colspan, int(mc_m.group(1)))
            align_res = read_balanced_braces(text, mc_m.end() - 1)
            if align_res is not None:
                _, after_align = align_res
                while after_align < len(text) and text[after_align].isspace():
                    after_align += 1
                content_res = read_balanced_braces(text, after_align)
                if content_res is not None:
                    text = content_res[0].strip()
                    continue
        mr_m = _MULTIROW_RE.match(text)
        if mr_m:
            raw_rs = int(mr_m.group(1))
            if raw_rs > 0:
                rowspan = max(rowspan, raw_rs)
            width_token = mr_m.group(2)
            width_ok = False
            after_width = mr_m.end()
            if width_token == "{":
                width_res = read_balanced_braces(text, mr_m.end() - 1)
                if width_res is not None:
                    _, after_width = width_res
                    width_ok = True
            else:
                width_ok = True
            if width_ok:
                while after_width < len(text) and text[after_width].isspace():
                    after_width += 1
                if after_width < len(text) and text[after_width] == "[":
                    close_sq = text.find("]", after_width + 1)
                    if close_sq != -1:
                        after_width = close_sq + 1
                        while after_width < len(text) and text[after_width].isspace():
                            after_width += 1
                content_res = read_balanced_braces(text, after_width)
                if content_res is not None:
                    text = content_res[0].strip()
                    continue
        wrap_m = _UNWRAP_1ARG_START_RE.match(text)
        if wrap_m:
            wrap_res = read_balanced_braces(text, wrap_m.end() - 1)
            if wrap_res is not None and wrap_res[1] == len(text):
                inner_wrap = wrap_res[0]
                if "\\multirow" in inner_wrap or "\\multicolumn" in inner_wrap:
                    text = inner_wrap.strip()
                    continue
        break

    text = text.replace(_ESC_AMP_SENTINEL, r"\&")
    frags = [part for part in text.split(_INNER_NL_SENTINEL)]
    return frags, rowspan, colspan


def _consume_colspec_token(colspec: str, i: int) -> tuple[int, int]:
    """Consume one LaTeX column specifier token starting at `i`; return `(cols_added, next_idx)`."""
    n = len(colspec)
    ch = colspec[i]
    if ch.isspace() or ch in "|:":
        return 0, i + 1
    if ch == "\\":
        if i + 1 < n and colspec[i + 1].isalpha():
            j = i + 1
            while j < n and colspec[j].isalpha():
                j += 1
            while j < n:
                k = j
                while k < n and colspec[k].isspace():
                    k += 1
                if k < n and colspec[k] == "{":
                    arg_res = read_balanced_braces(colspec, k)
                    if arg_res is None:
                        break
                    j = arg_res[1]
                else:
                    break
            return 0, j
        return 0, min(n, i + 2)
    if ch == "*":
        j = i + 1
        while j < n and colspec[j].isspace():
            j += 1
        if j < n and colspec[j] == "{":
            rep_res = read_balanced_braces(colspec, j)
            if rep_res is None:
                return 0, j
            rep_str, j = rep_res
            try:
                reps = max(0, int(rep_str.strip()))
            except ValueError:
                reps = 0
        elif j < n and colspec[j].isdigit():
            reps = int(colspec[j])
            j += 1
        else:
            return 0, j
        while j < n and colspec[j].isspace():
            j += 1
        if j < n and colspec[j] == "{":
            sub_res = read_balanced_braces(colspec, j)
            if sub_res is None:
                return 0, j
            sub_spec, j = sub_res
            sub_cnt = _parse_latex_colspec_count(sub_spec) or 0
        elif j < n:
            sub_cnt, j = _consume_colspec_token(colspec, j)
        else:
            sub_cnt = 0
        return reps * sub_cnt, j
    if ch in "@!><":
        j = i + 1
        while j < n and colspec[j].isspace():
            j += 1
        if j < n and colspec[j] == "{":
            mod_res = read_balanced_braces(colspec, j)
            if mod_res is not None:
                j = mod_res[1]
        return 0, j
    if ch.isalpha():
        j = i + 1
        while j < n and colspec[j].isspace():
            j += 1
        if j < n and colspec[j] == "[":
            close_sq = colspec.find("]", j + 1)
            if close_sq != -1:
                j = close_sq + 1
                while j < n and colspec[j].isspace():
                    j += 1
        max_braces = 3 if ch == "D" else (2 if ch in {"w", "W"} else 1)
        for _ in range(max_braces):
            while j < n and colspec[j].isspace():
                j += 1
            if j < n and colspec[j] == "{":
                arg_res = read_balanced_braces(colspec, j)
                if arg_res is None:
                    break
                j = arg_res[1]
            else:
                break
        return 1, j
    if ch == "{":
        grp_res = read_balanced_braces(colspec, i)
        if grp_res is not None:
            return 0, grp_res[1]
    return 0, i + 1


def _parse_latex_colspec_count(colspec: str) -> int | None:
    """Count declared columns in a LaTeX tabular preamble such as `|c|p{6cm}|*{2}{l}|`."""
    if not colspec:
        return None
    count = 0
    i = 0
    n = len(colspec)
    while i < n:
        added, next_i = _consume_colspec_token(colspec, i)
        count += added
        i = next_i if next_i > i else i + 1
    return count if count > 0 else None


def _extract_latex_header_braces(text: str, pos: int, required_braces: int) -> tuple[int, list[str]]:
    n = len(text)
    cur = pos
    captured: list[str] = []
    for _ in range(required_braces):
        while cur < n and text[cur].isspace():
            cur += 1
        while cur < n and text[cur] == "[":
            close_sq = text.find("]", cur + 1)
            if close_sq == -1:
                break
            cur = close_sq + 1
            while cur < n and text[cur].isspace():
                cur += 1
        res = read_balanced_braces(text, cur)
        if res is None:
            break
        captured.append(res[0])
        cur = res[1]
    return cur, captured


def _skip_optional_bracket_and_braces(text: str, pos: int, required_braces: int) -> int:
    cur, _ = _extract_latex_header_braces(text, pos, required_braces)
    return cur


def _find_matching_latex_end(text: str, search_start: int, env_name: str) -> tuple[int, int] | None:
    """Find matching `\\end{env_name}` handling nested tables of the same environment name."""
    pat = re.compile(
        r"\\(begin|end)\{" + re.escape(env_name) + r"\}",
        flags=re.IGNORECASE,
    )
    depth = 1
    for m in pat.finditer(text, search_start):
        if m.group(1).lower() == "begin":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return m.start(), m.end()
    return None


@dataclass
class _PhysicalLaTeXRow:
    cells: list[tuple[list[str], int, int]]
    had_rule_before: bool


@dataclass
class _ActiveLaTeXSpan:
    cell: TableCell
    c0: int
    cs: int
    max_extra: int
    actual_extra: int = 0


def parse_latex_tabular(raw_block: str, join_mode: str = "smart_thai") -> ParsedTable:
    """Parse a LaTeX tabular/longtable/array environment into a merged 2D ParsedTable."""
    notes: list[str] = []
    m = _LATEX_TABULAR_BEGIN_RE.search(raw_block)
    if not m:
        return validate_table_grid([], source_format="latex", parse_ok=False, base_notes=["missing_begin_tabular"])

    env_name = m.group(1)
    is_longtable = env_name.lower() == "longtable"
    required_braces = 2 if env_name.lower() in {"tabular*", "tabularx"} else 1
    body_start, header_braces = _extract_latex_header_braces(raw_block, m.end(), required_braces)
    declared_cols = _parse_latex_colspec_count(header_braces[-1]) if len(header_braces) >= required_braces else None
    end_match = _find_matching_latex_end(raw_block, body_start, env_name)
    is_closed = end_match is not None
    if end_match is not None:
        body = raw_block[body_start : end_match[0]]
    else:
        body = raw_block[body_start:]
        notes.append("unclosed_latex_environment")

    if is_longtable:
        body = _LONGTABLE_REPEAT_HEAD_RE.sub(r"\\hline ", body)
        body = _LONGTABLE_REPEAT_FOOT_RE.sub("", body)

    safe_body = _protect_inner_latex_cell_commands(body)
    raw_segments = _ROW_END_RE.split(safe_body)

    phys_rows: list[_PhysicalLaTeXRow] = []
    pending_rule = False
    rem_phys_rowspan = 0
    for seg in raw_segments:
        had_rule = (
            pending_rule
            or bool(_HLINE_TOKEN_RE.search(seg))
            or bool(_CLINE_TOKEN_RE.search(seg))
            or bool(_LONGTABLE_SECTION_RE.search(seg))
        )
        pending_rule = False
        cleaned_seg = _HLINE_TOKEN_RE.sub("", seg)
        cleaned_seg = _CLINE_TOKEN_RE.sub("", cleaned_seg)
        cleaned_seg = _LONGTABLE_SECTION_RE.sub("", cleaned_seg)
        cleaned_seg = _LATEX_TABLE_ENV_WRAPPER_RE.sub("", cleaned_seg).strip()
        if not cleaned_seg:
            if had_rule and phys_rows:
                pending_rule = True
            continue
        raw_cells = _split_top_level_ampersands(cleaned_seg)
        parsed_cells = [_parse_latex_cell_meta(rc) for rc in raw_cells]
        if is_longtable and len(raw_cells) == 1 and re.match(r"^\s*\\caption\*?\s*(?:\[[^\]]*\])?\s*\{", raw_cells[0]):
            if declared_cols and declared_cols > 1:
                parsed_cells[0] = (parsed_cells[0][0], parsed_cells[0][1], declared_cols)
        has_raw_content = any(
            normalize_thai_chars(clean_latex_inline_markup(" ".join(frags)))
            for frags, _, _ in parsed_cells
        ) or any(rs > 1 or cs > 1 for _, rs, cs in parsed_cells)
        is_spanned_shadow_row = rem_phys_rowspan > 0 and len(parsed_cells) > 1
        is_explicit_empty_row = len(raw_cells) > 1
        if not has_raw_content and not is_spanned_shadow_row and not is_explicit_empty_row:
            if had_rule:
                pending_rule = True
            continue
        phys_rows.append(_PhysicalLaTeXRow(cells=parsed_cells, had_rule_before=(had_rule or is_spanned_shadow_row)))
        rem_phys_rowspan = max(
            max(0, rem_phys_rowspan - 1),
            max((rs - 1 for _, rs, _ in parsed_cells), default=0),
        )

    if not phys_rows:
        return validate_table_grid(
            [], source_format="latex", parse_ok=False, declared_cols=declared_cols,
            base_notes=notes + ["empty_table"],
        )

    # Build raw pre-merge physical rows identically to HTML/Markdown (sub-row merging moves to canonicalize_table_grid)
    final_rows: list[list[TableCell]] = []
    final_barriers: list[bool] = []
    for prow in phys_rows:
        row_cells: list[TableCell] = []
        is_hdr = len(final_rows) == 0
        for frags, rs, cs in prow.cells:
            cell_txt = join_thai_multiline_fragments(frags, join_mode=join_mode)
            row_cells.append(TableCell(text=cell_txt, rowspan=rs, colspan=cs, is_header=is_hdr))
        final_rows.append(row_cells)
        final_barriers.append(bool(prow.had_rule_before))

    # Resolve 2D \multirow spans: strip empty shadowed placeholders, handle HTML-style omitted `&`,
    # and clamp line-height \multirow{k} values when the following row places real content in that column.
    raw_widths = [sum(max(1, c.colspan) for c in r) for r in final_rows if r]
    if raw_widths:
        w_counts = Counter(raw_widths)
        modal_raw_w = max(w_counts.keys(), key=lambda w: (w_counts[w], 1 if w == raw_widths[0] else 0, -w))
    else:
        modal_raw_w = 0
    ref_cols = declared_cols if (declared_cols and declared_cols > 0) else modal_raw_w

    active_spans: list[_ActiveLaTeXSpan] = []
    cleaned_rows: list[list[TableCell]] = []
    for row in final_rows:
        placed: list[tuple[int, int, TableCell]] = []
        implicit_omitted_cols: set[int] = set()
        c_pos = 0
        idx = 0
        eff_w = sum(max(1, c.colspan) for c in row)
        span_at_c0 = {sp.c0: sp for sp in active_spans}

        while idx < len(row) or any(sp.c0 >= c_pos for sp in active_spans):
            if c_pos in span_at_c0:
                sp = span_at_c0[c_pos]
                if (
                    ref_cols > 0
                    and eff_w + sp.cs <= ref_cols
                    and (idx >= len(row) or bool(row[idx].text.strip()) or row[idx].rowspan > 1)
                ):
                    implicit_omitted_cols.update(range(sp.c0, sp.c0 + sp.cs))
                    eff_w += sp.cs
                    c_pos += sp.cs
                    continue
            if idx >= len(row):
                break
            cell = row[idx]
            cs = max(1, cell.colspan)
            placed.append((c_pos, cs, cell))
            c_pos += cs
            idx += 1

        empty_cell_cols: set[int] = set()
        for c_start, cs, cell in placed:
            if not cell.text.strip() and cell.rowspan <= 1:
                empty_cell_cols.update(range(c_start, c_start + cs))

        continuing_spans: list[_ActiveLaTeXSpan] = []
        continuing_shadow_cols: set[int] = set()
        for sp in active_spans:
            sp_cols = range(sp.c0, sp.c0 + sp.cs)
            if all(c in implicit_omitted_cols or c in empty_cell_cols for c in sp_cols):
                sp.actual_extra += 1
                continuing_shadow_cols.update(c for c in sp_cols if c in empty_cell_cols)
                if sp.actual_extra >= sp.max_extra:
                    sp.cell.rowspan = 1 + sp.actual_extra
                else:
                    continuing_spans.append(sp)
            else:
                sp.cell.rowspan = 1 + sp.actual_extra

        kept_cells: list[TableCell] = []
        had_shadow = bool(continuing_shadow_cols or implicit_omitted_cols)
        next_active = list(continuing_spans)
        for c_start, cs, cell in placed:
            cell_cols = list(range(c_start, c_start + cs))
            shadowed_cnt = sum(1 for c in cell_cols if c in continuing_shadow_cols)
            if not cell.text.strip() and cell.rowspan <= 1 and shadowed_cnt > 0:
                if shadowed_cnt < cs:
                    kept_cells.append(
                        TableCell(
                            text=cell.text,
                            rowspan=1,
                            colspan=cs - shadowed_cnt,
                            is_header=cell.is_header,
                        )
                    )
                continue
            kept_cells.append(cell)
            if cell.rowspan > 1:
                next_active.append(
                    _ActiveLaTeXSpan(cell=cell, c0=c_start, cs=cs, max_extra=cell.rowspan - 1)
                )

        next_active.sort(key=lambda sp: sp.c0)
        active_spans = next_active
        cleaned_rows.append(kept_cells if (kept_cells or had_shadow) else row)

    if is_closed:
        for sp in active_spans:
            sp.cell.rowspan = 1 + sp.actual_extra

    return validate_table_grid(
        rows=cleaned_rows,
        source_format="latex",
        parse_ok=is_closed,
        declared_cols=declared_cols,
        base_notes=notes,
        row_barriers=final_barriers,
    )


class _HTMLTableParser(HTMLParser):
    def __init__(self, join_mode: str = "smart_thai") -> None:
        super().__init__(convert_charrefs=True)
        self.join_mode = join_mode
        self.rows: list[list[TableCell]] = []
        self.colgroup_cols: int = 0
        self._in_colgroup = False
        self._colgroup_span_pending = 0
        self._colgroup_saw_col = False
        self._in_row = False
        self._in_cell = False
        self._cur_row: list[TableCell] = []
        self._cur_cell_parts: list[str] = []
        self._cur_frag: list[str] = []
        self._cur_rowspan = 1
        self._cur_colspan = 1
        self._cur_is_header = False

    def _flush_cell(self) -> None:
        if not self._in_cell:
            return
        if self._cur_frag:
            self._cur_cell_parts.append("".join(self._cur_frag))
            self._cur_frag = []
        txt = join_thai_multiline_fragments(self._cur_cell_parts, join_mode=self.join_mode)
        self._cur_row.append(
            TableCell(
                text=txt,
                rowspan=self._cur_rowspan,
                colspan=self._cur_colspan,
                is_header=self._cur_is_header,
            )
        )
        self._in_cell = False

    def _flush_row(self) -> None:
        self._flush_cell()
        if self._in_row and self._cur_row:
            self.rows.append(self._cur_row)
        self._cur_row = []
        self._in_row = False

    def close(self) -> None:
        super().close()
        if self._in_colgroup and not self._colgroup_saw_col:
            self.colgroup_cols += self._colgroup_span_pending
        self._in_colgroup = False
        self._flush_row()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "colgroup":
            self._in_colgroup = True
            self._colgroup_saw_col = False
            try:
                self._colgroup_span_pending = max(1, int(attr_map.get("span", "1") or "1"))
            except ValueError:
                self._colgroup_span_pending = 1
        elif t == "col":
            try:
                span = max(1, int(attr_map.get("span", "1") or "1"))
            except ValueError:
                span = 1
            self.colgroup_cols += span
            self._colgroup_saw_col = True
        elif t == "tr":
            self._flush_row()
            self._in_row = True
            self._cur_row = []
        elif t in {"td", "th"} and self._in_row:
            self._flush_cell()
            self._in_cell = True
            self._cur_cell_parts = []
            self._cur_frag = []
            try:
                self._cur_rowspan = max(1, int(attr_map.get("rowspan", "1") or "1"))
            except ValueError:
                self._cur_rowspan = 1
            try:
                self._cur_colspan = max(1, int(attr_map.get("colspan", "1") or "1"))
            except ValueError:
                self._cur_colspan = 1
            self._cur_is_header = t == "th"
        elif t in {"br", "p", "div", "li"} and self._in_cell:
            if self._cur_frag:
                self._cur_cell_parts.append("".join(self._cur_frag))
                self._cur_frag = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "colgroup":
            if self._in_colgroup and not self._colgroup_saw_col:
                self.colgroup_cols += self._colgroup_span_pending
            self._in_colgroup = False
        elif t in {"td", "th"} and self._in_cell:
            self._flush_cell()
        elif t == "tr" and self._in_row:
            self._flush_row()
        elif t == "table":
            self._flush_row()

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_frag.append(data)


def parse_html_table(raw_html: str, join_mode: str = "smart_thai") -> ParsedTable:
    """Parse an HTML `<table>...</table>` block into a ParsedTable."""
    parser = _HTMLTableParser(join_mode=join_mode)
    parser.feed(raw_html)
    parser.close()

    table_tags = re.findall(r"<(/?)table\b", raw_html, flags=re.IGNORECASE)
    open_cnt = sum(1 for slash in table_tags if not slash)
    close_cnt = sum(1 for slash in table_tags if slash)
    is_closed = open_cnt >= 1 and open_cnt == close_cnt
    notes: list[str] = []
    if not is_closed:
        notes.append("unclosed_html_table")
    if not parser.rows:
        notes.append("empty_table")

    declared = parser.colgroup_cols if parser.colgroup_cols > 0 else None
    return validate_table_grid(
        rows=parser.rows,
        source_format="html",
        parse_ok=is_closed,
        declared_cols=declared,
        base_notes=notes,
    )


def _split_md_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    parts = re.split(r"(?<!\\)\|", stripped)
    return [p.replace(r"\|", "|").strip() for p in parts]


def _is_outer_pipe_line(line: str) -> bool:
    s = line.strip()
    return bool(s.startswith("|") and s.endswith("|") and not s.endswith(r"\|") and len(_split_md_pipe_row(s)) >= 2)


def _is_pipe_table_row_candidate(line: str, min_inner_cols: int = 3) -> bool:
    s = line.strip()
    if not s or _MD_SEP_LINE_RE.match(s):
        return False
    if _is_outer_pipe_line(s):
        return True
    return "|" in s and len(_split_md_pipe_row(s)) >= min_inner_cols


def parse_markdown_table(raw_md: str, join_mode: str = "smart_thai") -> ParsedTable:
    """Parse a headered or headerless Markdown pipe table into a ParsedTable."""
    lines = [ln for ln in raw_md.splitlines() if ln.strip()]
    sep_indices = [idx for idx, ln in enumerate(lines) if _MD_SEP_LINE_RE.match(ln.strip())]
    if sep_indices:
        sep_cols = len(_split_md_pipe_row(lines[sep_indices[0]]))
        declared = sep_cols if sep_cols > 0 else None
        data_lines = [ln for idx, ln in enumerate(lines) if idx not in sep_indices]
    else:
        all_outer = all(_is_outer_pipe_line(ln) for ln in lines)
        all_pipe_cand = all(_is_pipe_table_row_candidate(ln, min_inner_cols=2) for ln in lines)
        max_cols = max((len(_split_md_pipe_row(ln)) for ln in lines), default=0)
        if len(lines) < 2 or not (all_outer or (all_pipe_cand and max_cols >= 3)):
            return validate_table_grid([], source_format="markdown", parse_ok=False, base_notes=["invalid_md_table"])
        declared = None
        data_lines = lines

    rows: list[list[TableCell]] = []
    for idx, ln in enumerate(data_lines):
        cells_raw = _split_md_pipe_row(ln)
        row_cells = [
            TableCell(
                text=join_thai_multiline_fragments([c], join_mode=join_mode),
                is_header=(idx == 0 and bool(sep_indices)),
            )
            for c in cells_raw
        ]
        rows.append(row_cells)
    return validate_table_grid(
        rows=rows,
        source_format="markdown",
        parse_ok=bool(rows),
        declared_cols=declared,
        base_notes=[],
    )


def _find_html_table_spans(text: str) -> list[tuple[int, int]]:
    """Find character `(start, end)` spans of HTML tables (including unclosed EOF tables)."""
    spans: list[tuple[int, int]] = []
    depth = 0
    start_pos: int | None = None
    for m in re.finditer(r"<(/?)table\b[^>]*>", text, flags=re.IGNORECASE):
        is_close = bool(m.group(1))
        if not is_close:
            if depth == 0:
                start_pos = m.start()
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0 and start_pos is not None:
                spans.append((start_pos, m.end()))
                start_pos = None
    if depth > 0 and start_pos is not None:
        spans.append((start_pos, len(text)))
    return spans


def _find_md_table_spans(text: str) -> list[tuple[int, int]]:
    """Find character `(start, end)` spans of headered or headerless Markdown pipe tables in `text`."""
    spans: list[tuple[int, int]] = []
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    i = 0
    n = len(lines)
    while i + 1 < n:
        ln0 = lines[i].strip()
        ln1 = lines[i + 1].strip()
        if "|" in ln0 and _MD_SEP_LINE_RE.match(ln1):
            sep_cols = len(_split_md_pipe_row(ln1))
            min_cols = max(3, sep_cols - 1) if sep_cols >= 3 else max(2, sep_cols)
            j = i + 2
            while j < n and lines[j].strip():
                cand = lines[j].strip()
                if (
                    _is_outer_pipe_line(cand)
                    or _MD_SEP_LINE_RE.match(cand)
                    or ("|" in cand and len(_split_md_pipe_row(cand)) >= min_cols)
                ):
                    j += 1
                else:
                    break
            start_off = offsets[i]
            end_off = offsets[j - 1] + len(lines[j - 1])
            spans.append((start_off, end_off))
            i = j
        elif _is_pipe_table_row_candidate(ln0):
            j = i + 1
            while j < n and lines[j].strip():
                cand = lines[j].strip()
                if _is_pipe_table_row_candidate(cand) or _MD_SEP_LINE_RE.match(cand):
                    j += 1
                else:
                    break
            data_lines = [lines[k] for k in range(i, j) if not _MD_SEP_LINE_RE.match(lines[k].strip())]
            if len(data_lines) >= 2 and any(any(c.strip() for c in _split_md_pipe_row(dl)) for dl in data_lines):
                col_counts = [len(_split_md_pipe_row(dl)) for dl in data_lines]
                modal_cols = Counter(col_counts).most_common(1)[0][0]
                all_outer = all(_is_outer_pipe_line(dl) for dl in data_lines)
                ok_shape = (
                    (modal_cols >= 3 and sum(1 for c in col_counts if abs(c - modal_cols) <= 1) >= 2)
                    or (all_outer and modal_cols == 2 and len(data_lines) >= 3 and len(set(col_counts)) == 1)
                )
                if ok_shape:
                    start_off = offsets[i]
                    end_off = offsets[j - 1] + len(lines[j - 1])
                    spans.append((start_off, end_off))
                    i = j
                    continue
            i += 1
        else:
            i += 1
    return spans


def _find_all_raw_table_spans(cleaned: str) -> list[tuple[int, int, str]]:
    """Locate ordered non-overlapping `(start, end, format)` table spans in cleaned text."""
    raw_spans: list[tuple[int, int, str]] = []

    cursor = 0
    while cursor < len(cleaned):
        m = _LATEX_TABULAR_BEGIN_RE.search(cleaned, cursor)
        if not m:
            break
        env_name = m.group(1)
        required_braces = 2 if env_name.lower() in {"tabular*", "tabularx"} else 1
        body_start = _skip_optional_bracket_and_braces(cleaned, m.end(), required_braces)
        end_match = _find_matching_latex_end(cleaned, body_start, env_name)
        end_idx = end_match[1] if end_match is not None else len(cleaned)
        raw_spans.append((m.start(), end_idx, "latex"))
        cursor = end_idx

    for s_off, e_off in _find_html_table_spans(cleaned):
        if not any(s <= s_off < e or s < e_off <= e for s, e, _ in raw_spans):
            raw_spans.append((s_off, e_off, "html"))

    for s_off, e_off in _find_md_table_spans(cleaned):
        if not any(s <= s_off < e or s < e_off <= e for s, e, _ in raw_spans):
            raw_spans.append((s_off, e_off, "markdown"))

    raw_spans.sort(key=lambda item: item[0])
    return raw_spans


def extract_raw_table_blocks(raw_text: str) -> str:
    """Extract only raw LaTeX/HTML/Markdown table blocks (excluding prose and page footers)."""
    if not raw_text:
        return ""
    cleaned = strip_thinking_and_fences(raw_text)
    if not cleaned:
        return ""
    spans = _find_all_raw_table_spans(cleaned)
    if not spans:
        return ""
    blocks = [cleaned[s:e].strip() for s, e, _ in spans if cleaned[s:e].strip()]
    return "\n\n".join(blocks)


def extract_tables_and_segments(
    raw_text: str,
    join_mode: str = "smart_thai",
) -> tuple[list[tuple[str, str | ParsedTable]], list[ParsedTable]]:
    """Extract ordered document segments (`('text', str)` / `('table', ParsedTable)`) and tables."""
    if not raw_text:
        return [], []
    cleaned = strip_thinking_and_fences(raw_text)
    if not cleaned:
        return [], []

    raw_spans = _find_all_raw_table_spans(cleaned)

    segments: list[tuple[str, str | ParsedTable]] = []
    tables: list[ParsedTable] = []
    pos = 0
    for s_off, e_off, fmt in raw_spans:
        if s_off > pos:
            txt = cleaned[pos:s_off]
            if txt.strip():
                segments.append(("text", txt))
        block = cleaned[s_off:e_off]
        if fmt == "latex":
            tbl = parse_latex_tabular(block, join_mode=join_mode)
        elif fmt == "html":
            tbl = parse_html_table(block, join_mode=join_mode)
        else:
            tbl = parse_markdown_table(block, join_mode=join_mode)
        if tbl.rows:
            segments.append(("table", tbl))
        tables.append(tbl)
        pos = e_off

    if pos < len(cleaned):
        tail = cleaned[pos:]
        if tail.strip():
            segments.append(("text", tail))

    return segments, tables


def _clean_plain_segment(raw_seg: str) -> str:
    out = _LATEX_TABLE_ENV_WRAPPER_RE.sub(" ", raw_seg)
    out = re.sub(r"</?(?:br|tr|p|div|li|h[1-6])\b[^>]*>", "\n", out, flags=re.IGNORECASE)
    out = re.sub(r"</?(?:td|th)\b[^>]*>", " ", out, flags=re.IGNORECASE)
    out = re.sub(r"<[^>]+>", " ", out)
    out = html_lib.unescape(out)
    out = clean_latex_inline_markup(out)
    out = re.sub(r"^\s*#{1,6}\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*[-*+]\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"\*\*|__|\*", "", out)
    out = clean_ocr_eval_artifacts(out)
    return normalize_thai_chars(out)


_NUMERIC_CELL_RE = re.compile(r"^(?:[-+]?\d[\d,]*(?:\.\d+)?\s*%?|-|–|—)$")
_NUMBERED_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|\(\d+\))")


def _is_numeric_cell(val: str) -> bool:
    s = val.strip()
    return bool(s and _NUMERIC_CELL_RE.match(s))


def canonicalize_table_grid(tbl: ParsedTable, join_mode: str = "smart_thai") -> ParsedTable:
    """Normalize any parsed table format into a canonical 2D grid for fair Track 1 & TEDS-Norm."""
    if not tbl.rows:
        return tbl

    num_r = len(tbl.rows)
    grid: list[list[str | None]] = []
    shadow_grid: list[set[int]] = []
    colspan_ext_cols: set[int] = set()
    for r_idx, row in enumerate(tbl.rows):
        while len(grid) <= r_idx:
            grid.append([])
        while len(shadow_grid) <= r_idx:
            shadow_grid.append(set())
        c_idx = 0
        for cell in row:
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            rs = max(1, cell.rowspan)
            cs = max(1, cell.colspan)
            for dr in range(rs):
                rr = r_idx + dr
                while len(grid) <= rr:
                    grid.append([])
                while len(shadow_grid) <= rr:
                    shadow_grid.append(set())
                while len(grid[rr]) < c_idx + cs:
                    grid[rr].append(None)
                for dc in range(cs):
                    if dr == 0 and dc == 0:
                        grid[rr][c_idx + dc] = cell.text
                    else:
                        grid[rr][c_idx + dc] = ""
                        shadow_grid[rr].add(c_idx + dc)
                        if dc > 0:
                            colspan_ext_cols.add(c_idx + dc)
            c_idx += cs

    raw_grid = grid[:num_r]
    max_c = max((len(r) for r in raw_grid), default=0)
    dense_rows = [
        [(r[c] if c < len(r) and r[c] is not None else "") for c in range(max_c)]
        for r in raw_grid
    ]

    kept_rows: list[list[str]] = []
    kept_shadows: list[set[int]] = []
    kept_barriers: list[bool] = []
    pending_barrier = False
    for r_idx, row_vals in enumerate(dense_rows):
        row_barrier = bool(r_idx < len(tbl.row_barriers) and tbl.row_barriers[r_idx])
        if all(not v.strip() for v in row_vals):
            if kept_rows or row_barrier:
                pending_barrier = True
            continue
        kept_rows.append(list(row_vals))
        kept_shadows.append(set(shadow_grid[r_idx]) if r_idx < len(shadow_grid) else set())
        kept_barriers.append(True if not kept_rows[:-1] else (pending_barrier or row_barrier))
        pending_barrier = False

    if not kept_rows:
        return validate_table_grid(
            [], source_format=tbl.source_format, parse_ok=tbl.parse_valid, declared_cols=None, base_notes=[]
        )

    if not tbl.has_row_overflow and not tbl.has_span_collision:
        keep_cols = [
            c
            for c in range(max_c)
            if any(row[c].strip() for row in kept_rows) or (c in colspan_ext_cols)
        ]
        if keep_cols and len(keep_cols) < max_c:
            col_remap = {old_c: new_c for new_c, old_c in enumerate(keep_cols)}
            kept_rows = [[row[c] for c in keep_cols] for row in kept_rows]
            kept_shadows = [{col_remap[c] for c in sh if c in col_remap} for sh in kept_shadows]

        k_cols = len(kept_rows[0]) if kept_rows else 0
        consolidated: list[list[str]] = []
        cons_shadows: list[set[int]] = []
        cons_barriers: list[bool] = []
        i = 0
        n_rows = len(kept_rows)
        while i < n_rows:
            row_a = kept_rows[i]
            sh_a = kept_shadows[i]
            bar_a = kept_barriers[i]

            # Rule M1: Y-offset split where Row A holds right-side numeric values and Row B holds left-side labels
            if (
                i + 1 < n_rows
                and not kept_barriers[i + 1]
                and not sh_a
                and not kept_shadows[i + 1]
                and k_cols >= 3
            ):
                row_b = kept_rows[i + 1]
                fa = {c for c in range(k_cols) if row_a[c].strip()}
                fb = {c for c in range(k_cols) if row_b[c].strip()}
                if (
                    fa
                    and fb
                    and fa.isdisjoint(fb)
                    and max(fb) < min(fa)
                    and sum(1 for c in fa if _is_numeric_cell(row_a[c])) >= (len(fa) + 1) // 2
                    and (len(fa) + len(fb)) >= max(3, (k_cols + 1) // 2)
                ):
                    merged = [row_b[c] if c in fb else row_a[c] for c in range(k_cols)]
                    consolidated.append(merged)
                    cons_shadows.append(set())
                    cons_barriers.append(bar_a)
                    i += 2
                    continue

            cur_row = list(row_a)
            cur_sh = set(sh_a)
            consolidated.append(cur_row)
            cons_shadows.append(cur_sh)
            cons_barriers.append(bar_a)
            i += 1

            # Rule M2: Un-ruled wrapped multi-line cell continuation
            while i < n_rows and not kept_barriers[i] and k_cols >= 2:
                nxt_row = kept_rows[i]
                nxt_sh = kept_shadows[i]
                fa = {c for c in range(k_cols) if cur_row[c].strip()}
                fb = {c for c in range(k_cols) if nxt_row[c].strip()}
                if (
                    fb
                    and (0 not in fb)
                    and (0 not in cur_sh)
                    and not nxt_sh
                    and fb.issubset(fa)
                    and len(fa) > len(fb)
                    and (k_cols - len(fb)) >= (k_cols + 1) // 2
                    and not _NUMBERED_ITEM_RE.match(nxt_row[min(fb)])
                    and not any(_is_numeric_cell(cur_row[c]) and _is_numeric_cell(nxt_row[c]) for c in fb)
                ):
                    for c in fb:
                        cur_row[c] = join_thai_multiline_fragments([cur_row[c], nxt_row[c]], join_mode=join_mode)
                    i += 1
                else:
                    break

        kept_rows = consolidated
        kept_barriers = cons_barriers

    cell_rows = [
        [TableCell(text=val, rowspan=1, colspan=1, is_header=(r_idx == 0)) for val in row]
        for r_idx, row in enumerate(kept_rows)
    ]
    return validate_table_grid(
        rows=cell_rows,
        source_format=tbl.source_format,
        parse_ok=tbl.parse_valid,
        declared_cols=None,
        base_notes=[],
        row_barriers=kept_barriers,
    )


def flatten_tables_in_text(raw_text: str, mode: str = "row_major", join_mode: str = "smart_thai") -> str:
    """Replace all structured tables in `raw_text` with serialized flat text."""
    segments, tables = extract_tables_and_segments(raw_text, join_mode=join_mode)
    if not tables:
        return raw_text
    parts: list[str] = []
    for kind, payload in segments:
        if kind == "table" and isinstance(payload, ParsedTable):
            s = canonicalize_table_grid(payload, join_mode=join_mode).serialize(mode=mode)
            if s:
                parts.append(s)
        elif kind == "text" and isinstance(payload, str):
            s = _clean_plain_segment(payload)
            if s:
                parts.append(s)
    return normalize_thai_chars(" ".join(parts))


def _fast_edit_distance(a: str, b: str) -> int:
    return levenshtein_distance(a, b)


def flatten_document_for_eval(pred_raw: str, gt_norm: str | None = None) -> tuple[str, str]:
    """Flatten `pred_raw` to plain Thai text; adapt table reading order if `gt_norm` is provided."""
    if not pred_raw:
        return "", "none"

    segments_smart, tables_smart = extract_tables_and_segments(pred_raw, join_mode="smart_thai")
    if not tables_smart:
        from ocr_benchmark.normalize import normalize_thai_ocr_text

        return normalize_thai_ocr_text(pred_raw, strip_markup=True), "none"

    if not gt_norm:
        rendered = flatten_tables_in_text(pred_raw, mode="row_major", join_mode="smart_thai")
        return rendered, "row_major"

    segments_space, _ = extract_tables_and_segments(pred_raw, join_mode="space")
    candidates: list[tuple[str, str]] = []

    for join_mode, segs in (("smart_thai", segments_smart), ("space", segments_space)):
        canonical_cache = [
            canonicalize_table_grid(payload, join_mode=join_mode)
            if (kind == "table" and isinstance(payload, ParsedTable))
            else payload
            for kind, payload in segs
        ]
        for trav_mode in ("row_major", "col_major", "header_col_major"):
            if join_mode == "space" and trav_mode != "row_major":
                continue
            parts: list[str] = []
            for (kind, _), item in zip(segs, canonical_cache):
                if kind == "table" and isinstance(item, ParsedTable):
                    s = item.serialize(mode=trav_mode)
                    if s:
                        parts.append(s)
                elif kind == "text" and isinstance(item, str):
                    s = _clean_plain_segment(item)
                    if s:
                        parts.append(s)
            candidates.append((trav_mode, normalize_thai_chars(" ".join(parts))))

    best_mode = "row_major"
    best_text = candidates[0][1]
    best_dist = _fast_edit_distance(gt_norm, best_text)
    for trav_mode, cand_text in candidates[1:]:
        dist = _fast_edit_distance(gt_norm, cand_text)
        if dist < best_dist:
            best_dist = dist
            best_mode = trav_mode
            best_text = cand_text
    return best_text, best_mode


@dataclass
class _TreeNode:
    tag: str
    colspan: int = 1
    rowspan: int = 1
    text: str = ""
    children: list["_TreeNode"] = field(default_factory=list)


def _tables_to_tree(tables: list[ParsedTable]) -> _TreeNode:
    root = _TreeNode(tag="tables")
    for tbl in tables:
        t_node = _TreeNode(tag="table")
        for row in tbl.rows:
            r_node = _TreeNode(tag="tr")
            for cell in row:
                r_node.children.append(
                    _TreeNode(
                        tag="td",
                        colspan=max(1, cell.colspan),
                        rowspan=max(1, cell.rowspan),
                        text=normalize_thai_chars(cell.text),
                    )
                )
            t_node.children.append(r_node)
        root.children.append(t_node)
    return root


def _index_postorder(root: _TreeNode) -> tuple[list[_TreeNode], list[int], list[int]]:
    """Return 1-indexed `(nodes, leftmost_leaf, keyroots)` for Zhang-Shasha TED."""
    nodes: list[_TreeNode] = [_TreeNode(tag="__dummy__")]
    lml: list[int] = [0]

    def _walk(node: _TreeNode) -> int:
        child_lmls: list[int] = []
        for ch in node.children:
            child_lmls.append(_walk(ch))
        idx = len(nodes)
        nodes.append(node)
        my_lml = child_lmls[0] if child_lmls else idx
        lml.append(my_lml)
        return my_lml

    _walk(root)
    last_for_lml: dict[int, int] = {}
    for idx in range(1, len(nodes)):
        last_for_lml[lml[idx]] = idx
    keyroots = sorted(last_for_lml.values())
    return nodes, lml, keyroots


def _node_rename_cost(a: _TreeNode, b: _TreeNode, structure_only: bool) -> float:
    if a.tag != b.tag or a.colspan != b.colspan or a.rowspan != b.rowspan:
        return 1.0
    if structure_only or a.tag != "td":
        return 0.0
    if a.text == b.text:
        return 0.0
    max_len = max(len(a.text), len(b.text), 1)
    return _fast_edit_distance(a.text, b.text) / max_len


def _zhang_shasha_ted(root_a: _TreeNode, root_b: _TreeNode, structure_only: bool) -> tuple[float, int]:
    nodes_a, l_a, kr_a = _index_postorder(root_a)
    nodes_b, l_b, kr_b = _index_postorder(root_b)
    n = len(nodes_a) - 1
    m = len(nodes_b) - 1
    if n == 0 and m == 0:
        return 0.0, 0

    treedist = [[0.0] * (m + 1) for _ in range(n + 1)]

    for i in kr_a:
        for j in kr_b:
            li = l_a[i]
            lj = l_b[j]
            rows_f = i - li + 2
            cols_f = j - lj + 2
            fd = [[0.0] * cols_f for _ in range(rows_f)]

            for i1 in range(1, rows_f):
                fd[i1][0] = fd[i1 - 1][0] + 1.0
            for j1 in range(1, cols_f):
                fd[0][j1] = fd[0][j1 - 1] + 1.0

            for i1 in range(1, rows_f):
                node_i1 = li + i1 - 1
                for j1 in range(1, cols_f):
                    node_j1 = lj + j1 - 1
                    del_c = fd[i1 - 1][j1] + 1.0
                    ins_c = fd[i1][j1 - 1] + 1.0
                    if l_a[node_i1] == li and l_b[node_j1] == lj:
                        ren_c = fd[i1 - 1][j1 - 1] + _node_rename_cost(
                            nodes_a[node_i1], nodes_b[node_j1], structure_only
                        )
                        best = min(del_c, ins_c, ren_c)
                        fd[i1][j1] = best
                        treedist[node_i1][node_j1] = best
                    else:
                        pi = l_a[node_i1] - li
                        pj = l_b[node_j1] - lj
                        sub_c = fd[pi][pj] + treedist[node_i1][node_j1]
                        fd[i1][j1] = min(del_c, ins_c, sub_c)

    return treedist[n][m], max(n, m, 1)


def compute_teds_score(gt_tables: list[ParsedTable], pred_tables: list[ParsedTable]) -> tuple[float, float]:
    """Compute `(TEDS, TEDS-Struct)` in `[0.0, 1.0]` using Zhang-Shasha Tree Edit Distance."""
    if not gt_tables and not pred_tables:
        return 1.0, 1.0
    if not gt_tables or not pred_tables:
        return 0.0, 0.0
    tree_a = _tables_to_tree(gt_tables)
    tree_b = _tables_to_tree(pred_tables)
    ted_full, max_nodes = _zhang_shasha_ted(tree_a, tree_b, structure_only=False)
    ted_struct, _ = _zhang_shasha_ted(tree_a, tree_b, structure_only=True)
    teds = max(0.0, 1.0 - (ted_full / max_nodes))
    teds_struct = max(0.0, 1.0 - (ted_struct / max_nodes))
    return teds, teds_struct


def compute_canonical_teds_score(
    gt_tables: list[ParsedTable],
    pred_tables: list[ParsedTable],
) -> tuple[float, float]:
    """Compute cross-format normalized `(TEDS-Norm, TEDS-Norm-Struct)` on canonical 2D grids."""
    gt_can = [c for c in (canonicalize_table_grid(t) for t in gt_tables) if c.rows]
    pred_can = [c for c in (canonicalize_table_grid(t) for t in pred_tables) if c.rows]
    return compute_teds_score(gt_can, pred_can)
