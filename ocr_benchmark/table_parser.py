"""Pure-Python LaTeX/HTML/Markdown table parser, smart cell-merged flattener, and Zhang-Shasha TEDS."""

from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from ocr_benchmark.normalize import (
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
_MULTIROW_RE = re.compile(r"^\s*\\multirow(?:\s*\[[^\]]*\])?\s*\{(\d+)\}\s*\{")
_MAKECELL_START_RE = re.compile(r"\\(?:makecell|thead)(?:\s*\[[^\]]*\])?\s*\{")
_HLINE_TOKEN_RE = re.compile(r"\\(?:hline|toprule|midrule|bottomrule)\b")
_CLINE_TOKEN_RE = re.compile(r"\\(?:cline|cmidrule(?:\([^)]*\))?)\s*\{[^}]*\}")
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

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def num_cols(self) -> int:
        if not self.rows:
            return 0
        return max(sum(max(1, c.colspan) for c in row) for row in self.rows)

    @property
    def cell_count(self) -> int:
        return sum(1 for row in self.rows for cell in row if cell.text.strip())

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
    """Protect escaped `\\&` and `\\\\` nested inside braces (e.g. `\\makecell{a \\\\ b}`)."""
    # Unwrap \makecell{...} / \thead{...} first by replacing internal \\ with sentinel
    out: list[str] = []
    i = 0
    n = len(body)
    brace_depth = 0
    while i < n:
        if body[i : i + 2] == r"\&":
            out.append(_ESC_AMP_SENTINEL)
            i += 2
            continue
        if brace_depth == 0:
            m = _MAKECELL_START_RE.match(body, i)
            if m:
                res = read_balanced_braces(body, m.end() - 1)
                if res is not None:
                    inner, next_idx = res
                    inner_safe = _ROW_END_RE.sub(_INNER_NL_SENTINEL, inner)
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
        elif ch == "\\" and i + 1 < n and body[i + 1] == "\\" and brace_depth > 0:
            out.append(_INNER_NL_SENTINEL)
            i += 2
            continue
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
    for _ in range(3):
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
            rowspan = max(rowspan, int(mr_m.group(1)))
            width_res = read_balanced_braces(text, mr_m.end() - 1)
            if width_res is not None:
                _, after_width = width_res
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
        break

    text = text.replace(_ESC_AMP_SENTINEL, r"\&")
    frags = [part for part in text.split(_INNER_NL_SENTINEL)]
    return frags, rowspan, colspan


def _skip_optional_bracket_and_braces(text: str, pos: int, required_braces: int) -> int:
    n = len(text)
    cur = pos
    while cur < n and text[cur].isspace():
        cur += 1
    if cur < n and text[cur] == "[":
        close_sq = text.find("]", cur + 1)
        if close_sq != -1:
            cur = close_sq + 1
    for _ in range(required_braces):
        while cur < n and text[cur].isspace():
            cur += 1
        res = read_balanced_braces(text, cur)
        if res is None:
            break
        cur = res[1]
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


def parse_latex_tabular(raw_block: str, join_mode: str = "smart_thai") -> ParsedTable:
    """Parse a LaTeX tabular/longtable/array environment into a merged 2D ParsedTable."""
    notes: list[str] = []
    m = _LATEX_TABULAR_BEGIN_RE.search(raw_block)
    if not m:
        return ParsedTable(rows=[], source_format="latex", is_valid=False, validation_notes=["missing_begin_tabular"])

    env_name = m.group(1)
    required_braces = 2 if env_name.lower() in {"tabular*", "tabularx"} else 1
    body_start = _skip_optional_bracket_and_braces(raw_block, m.end(), required_braces)
    end_match = _find_matching_latex_end(raw_block, body_start, env_name)
    is_closed = end_match is not None
    if end_match is not None:
        body = raw_block[body_start : end_match[0]]
    else:
        body = raw_block[body_start:]
        notes.append("unclosed_latex_environment")

    safe_body = _protect_inner_latex_cell_commands(body)
    raw_segments = _ROW_END_RE.split(safe_body)

    phys_rows: list[_PhysicalLaTeXRow] = []
    pending_rule = False
    for seg in raw_segments:
        had_rule = pending_rule or bool(_HLINE_TOKEN_RE.search(seg))
        pending_rule = False
        cleaned_seg = _HLINE_TOKEN_RE.sub("", seg)
        cleaned_seg = _CLINE_TOKEN_RE.sub("", cleaned_seg)
        cleaned_seg = _LATEX_TABLE_ENV_WRAPPER_RE.sub("", cleaned_seg).strip()
        if not cleaned_seg:
            if had_rule and phys_rows:
                pending_rule = True
            continue
        raw_cells = _split_top_level_ampersands(cleaned_seg)
        parsed_cells = [_parse_latex_cell_meta(rc) for rc in raw_cells]
        # Skip rows where every cell is completely empty after cleanup
        has_any_text = any(
            join_thai_multiline_fragments(frags, join_mode=join_mode)
            for frags, _, _ in parsed_cells
        )
        if not has_any_text:
            if had_rule:
                pending_rule = True
            continue
        phys_rows.append(_PhysicalLaTeXRow(cells=parsed_cells, had_rule_before=had_rule))

    if not phys_rows:
        return ParsedTable(rows=[], source_format="latex", is_valid=False, validation_notes=notes + ["empty_table"])

    # Group physical rows into logical rows (merging wrapped multi-line sub-rows)
    logical_groups: list[list[_PhysicalLaTeXRow]] = []
    for prow in phys_rows:
        if not logical_groups:
            logical_groups.append([prow])
            continue
        prev_group = logical_groups[-1]
        prev_width = sum(cs for _, _, cs in prev_group[0].cells)
        curr_width = sum(cs for _, _, cs in prow.cells)
        curr_texts = [join_thai_multiline_fragments(frags, join_mode=join_mode) for frags, _, _ in prow.cells]
        curr_raw_clean = [normalize_thai_chars(clean_latex_inline_markup(" ".join(frags))) for frags, _, _ in prow.cells]
        sub_depth = len(prev_group)
        covered_cols = {c_idx for c_idx, (_, rs, _) in enumerate(prev_group[0].cells) if rs > sub_depth}
        unspanned_indices = [i for i in range(len(curr_texts)) if i not in covered_cols]
        unspanned_raw_empty = sum(1 for i in unspanned_indices if not curr_raw_clean[i])
        col0_not_covered_and_empty = (0 not in covered_cols) and len(curr_raw_clean) > 0 and not curr_raw_clean[0]
        starts_new_item = bool(curr_texts and re.match(r"^\s*(?:\d+[.)]|\(\d+\))", curr_texts[0]))

        should_merge = False
        if not prow.had_rule_before and curr_width == prev_width:
            if col0_not_covered_and_empty:
                should_merge = True
            elif (
                not starts_new_item
                and unspanned_raw_empty > 0
                and len(unspanned_indices) >= 2
                and unspanned_raw_empty >= max(1, len(unspanned_indices) // 2)
            ):
                should_merge = True
        if should_merge:
            prev_group.append(prow)
        else:
            logical_groups.append([prow])

    # Build final TableCell rows
    final_rows: list[list[TableCell]] = []
    row_widths: list[int] = []
    for grp in logical_groups:
        num_c = len(grp[0].cells)
        col_frags: list[list[str]] = [[] for _ in range(num_c)]
        col_rowspans = [1] * num_c
        col_colspans = [1] * num_c
        for sub_idx, sub in enumerate(grp):
            for c_idx, (frags, rs, cs) in enumerate(sub.cells[:num_c]):
                if sub_idx == 0:
                    col_rowspans[c_idx] = rs
                    col_colspans[c_idx] = cs
                col_frags[c_idx].extend(frags)

        row_cells: list[TableCell] = []
        width = 0
        for c_idx in range(num_c):
            merged_txt = join_thai_multiline_fragments(col_frags[c_idx], join_mode=join_mode)
            rs = col_rowspans[c_idx]
            cs = col_colspans[c_idx]
            row_cells.append(TableCell(text=merged_txt, rowspan=rs, colspan=cs, is_header=(len(final_rows) == 0)))
            width += max(1, cs)
        final_rows.append(row_cells)
        row_widths.append(width)

    # In LaTeX, \multirow rows still include empty `&` cell placeholders, so row widths equal sum(colspan).
    # Also note: for TEDS HTML tree consistency, strip empty placeholder cells shadowed by an active rowspan!
    active_rowspans: dict[int, int] = {}
    cleaned_rows: list[list[TableCell]] = []
    for row in final_rows:
        kept_cells: list[TableCell] = []
        c_cursor = 0
        for cell in row:
            cs = max(1, cell.colspan)
            rs = max(1, cell.rowspan)
            is_shadow = active_rowspans.get(c_cursor, 0) > 0 and not cell.text.strip()
            if rs > 1:
                for dc in range(cs):
                    active_rowspans[c_cursor + dc] = max(active_rowspans.get(c_cursor + dc, 0), rs)
            if not is_shadow:
                kept_cells.append(cell)
            c_cursor += cs
        cleaned_rows.append(kept_cells if kept_cells else row)
        for k in list(active_rowspans.keys()):
            active_rowspans[k] -= 1
            if active_rowspans[k] <= 0:
                del active_rowspans[k]

    consistent = len(set(row_widths)) <= 1
    if not consistent:
        notes.append(f"inconsistent_col_counts:{row_widths}")
    is_valid = is_closed and consistent and len(cleaned_rows) > 0
    return ParsedTable(rows=cleaned_rows, source_format="latex", is_valid=is_valid, validation_notes=notes)


class _HTMLTableParser(HTMLParser):
    def __init__(self, join_mode: str = "smart_thai") -> None:
        super().__init__(convert_charrefs=True)
        self.join_mode = join_mode
        self.rows: list[list[TableCell]] = []
        self._in_row = False
        self._in_cell = False
        self._cur_row: list[TableCell] = []
        self._cur_cell_parts: list[str] = []
        self._cur_frag: list[str] = []
        self._cur_rowspan = 1
        self._cur_colspan = 1
        self._cur_is_header = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "tr":
            self._in_row = True
            self._cur_row = []
        elif t in {"td", "th"} and self._in_row:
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
        if t in {"td", "th"} and self._in_cell:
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
        elif t == "tr" and self._in_row:
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._in_row = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_frag.append(data)


def parse_html_table(raw_html: str, join_mode: str = "smart_thai") -> ParsedTable:
    """Parse an HTML `<table>...</table>` block into a ParsedTable."""
    parser = _HTMLTableParser(join_mode=join_mode)
    parser.feed(raw_html)
    parser.close()
    is_valid = len(parser.rows) > 0 and "<table" in raw_html.lower() and "</table>" in raw_html.lower()
    notes = [] if is_valid else ["invalid_or_empty_html_table"]
    return ParsedTable(rows=parser.rows, source_format="html", is_valid=is_valid, validation_notes=notes)


def _split_md_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    parts = re.split(r"(?<!\\)\|", stripped)
    return [p.replace(r"\|", "|").strip() for p in parts]


def parse_markdown_table(raw_md: str, join_mode: str = "smart_thai") -> ParsedTable:
    """Parse a Markdown pipe table into a ParsedTable."""
    lines = [ln for ln in raw_md.splitlines() if ln.strip()]
    if len(lines) < 2 or not _MD_SEP_LINE_RE.match(lines[1]):
        return ParsedTable(rows=[], source_format="markdown", is_valid=False, validation_notes=["invalid_md_table"])
    rows: list[list[TableCell]] = []
    widths: list[int] = []
    for idx, ln in enumerate(lines):
        if idx == 1:
            continue
        cells_raw = _split_md_pipe_row(ln)
        row_cells = [
            TableCell(
                text=join_thai_multiline_fragments([c], join_mode=join_mode),
                is_header=(idx == 0),
            )
            for c in cells_raw
        ]
        rows.append(row_cells)
        widths.append(len(row_cells))
    consistent = len(set(widths)) <= 1
    return ParsedTable(
        rows=rows,
        source_format="markdown",
        is_valid=bool(rows) and consistent,
        validation_notes=[] if consistent else [f"inconsistent_md_cols:{widths}"],
    )


def _find_md_table_spans(text: str) -> list[tuple[int, int]]:
    """Find character `(start, end)` spans of Markdown pipe tables in `text`."""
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
            j = i + 2
            while j < n and "|" in lines[j] and lines[j].strip():
                j += 1
            start_off = offsets[i]
            end_off = offsets[j - 1] + len(lines[j - 1])
            spans.append((start_off, end_off))
            i = j
        else:
            i += 1
    return spans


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

    raw_spans: list[tuple[int, int, str]] = []

    # 1. LaTeX tabular environments (including unclosed EOF tables)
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

    # 2. HTML <table>...</table> blocks not overlapping LaTeX spans
    for m in _HTML_TABLE_BLOCK_RE.finditer(cleaned):
        if not any(s <= m.start() < e or s < m.end() <= e for s, e, _ in raw_spans):
            raw_spans.append((m.start(), m.end(), "html"))

    # 3. Markdown pipe tables not overlapping LaTeX/HTML spans
    for s_off, e_off in _find_md_table_spans(cleaned):
        if not any(s <= s_off < e or s < e_off <= e for s, e, _ in raw_spans):
            raw_spans.append((s_off, e_off, "markdown"))

    raw_spans.sort(key=lambda item: item[0])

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


def flatten_tables_in_text(raw_text: str, mode: str = "row_major", join_mode: str = "smart_thai") -> str:
    """Replace all structured tables in `raw_text` with serialized flat text."""
    segments, tables = extract_tables_and_segments(raw_text, join_mode=join_mode)
    if not tables:
        return raw_text
    parts: list[str] = []
    for kind, payload in segments:
        if kind == "table" and isinstance(payload, ParsedTable):
            s = payload.serialize(mode=mode)
            if s:
                parts.append(s)
        elif kind == "text" and isinstance(payload, str):
            s = _clean_plain_segment(payload)
            if s:
                parts.append(s)
    return normalize_thai_chars(" ".join(parts))


def _fast_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    try:
        from rapidfuzz.distance import Levenshtein  # type: ignore

        return int(Levenshtein.distance(a, b))
    except ImportError:
        pass
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) * len(b) > 2_000_000:
        import difflib

        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        return int((1.0 - sm.ratio()) * max(len(a), len(b)))
    row = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        prev = row
        row = [i]
        for j, ch_b in enumerate(b, 1):
            cost = 0 if ch_a == ch_b else 1
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
    return row[-1]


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

    segments_space, tables_space = extract_tables_and_segments(pred_raw, join_mode="space")
    candidates: list[tuple[str, str]] = []

    for join_mode, segs in (("smart_thai", segments_smart), ("space", segments_space)):
        for trav_mode in ("row_major", "col_major", "header_col_major"):
            if join_mode == "space" and trav_mode != "row_major":
                continue
            parts: list[str] = []
            for kind, payload in segs:
                if kind == "table" and isinstance(payload, ParsedTable):
                    s = payload.serialize(mode=trav_mode)
                    if s:
                        parts.append(s)
                elif kind == "text" and isinstance(payload, str):
                    s = _clean_plain_segment(payload)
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
