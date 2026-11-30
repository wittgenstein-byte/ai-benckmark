"""Two-Track Accuracy (Track 1: CER/WER/F1/Opcodes; Track 2: TEDS & Table Validity) and p95 Speed metrics."""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass, fields
from typing import Any

from ocr_benchmark.normalize import normalize_thai_ocr_text
from ocr_benchmark.table_parser import (
    compute_teds_score,
    extract_tables_and_segments,
    flatten_document_for_eval,
)

Opcode = tuple[str, int, int, int, int]

_TOKEN_FALLBACK_RE = re.compile(r"[\u0e00-\u0e7f]+|[A-Za-z0-9]+|[^\s]")
_THAI_SYLLABLE_SPLIT_RE = re.compile(r"(?=[\u0e40-\u0e44])")


def percentile_95(values: list[float]) -> float:
    """Compute interpolated 95th percentile for a list of numeric values."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = 0.95 * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return s[lo]
    frac = rank - lo
    return s[lo] + frac * (s[hi] - s[lo])


def _dp_levenshtein_distance_only(left: str | list[str], right: str | list[str]) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        prev = row
        row = [i]
        for j, b in enumerate(right, 1):
            cost = 0 if a == b else 1
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
    return row[-1]


def _dp_levenshtein_opcodes(gt: str, pred: str) -> list[Opcode]:
    """Exact character-level Levenshtein opcodes in pure Python."""
    n, m = len(gt), len(pred)
    if n == 0 and m == 0:
        return []
    if n == 0:
        return [("insert", 0, 0, 0, m)]
    if m == 0:
        return [("delete", 0, n, 0, 0)]

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ch_a = gt[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ch_a == pred[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    raw_ops: list[tuple[str, int, int, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                tag = "equal" if cost == 0 else "replace"
                raw_ops.append((tag, i - 1, i, j - 1, j))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            raw_ops.append(("delete", i - 1, i, j, j))
            i -= 1
        else:
            raw_ops.append(("insert", i, i, j - 1, j))
            j -= 1

    raw_ops.reverse()
    merged: list[Opcode] = []
    for tag, i1, i2, j1, j2 in raw_ops:
        if merged and merged[-1][0] == tag and merged[-1][2] == i1 and merged[-1][4] == j1:
            prev_tag, pi1, _, pj1, _ = merged[-1]
            merged[-1] = (prev_tag, pi1, i2, pj1, j2)
        else:
            merged.append((tag, i1, i2, j1, j2))
    return merged


def _opcodes_to_counts(opcodes: list[Opcode]) -> tuple[int, int, int, int]:
    deletions = 0
    insertions = 0
    substitutions = 0
    for tag, i1, i2, j1, j2 in opcodes:
        len_gt = i2 - i1
        len_pred = j2 - j1
        if tag == "delete":
            deletions += len_gt
        elif tag == "insert":
            insertions += len_pred
        elif tag == "replace":
            subs = min(len_gt, len_pred)
            substitutions += subs
            if len_gt > len_pred:
                deletions += len_gt - len_pred
            elif len_pred > len_gt:
                insertions += len_pred - len_gt
    edits = deletions + insertions + substitutions
    return edits, deletions, insertions, substitutions


def char_edit_distance_and_opcodes(gt: str, pred: str) -> tuple[int, int, int, int, list[Opcode]]:
    """Compute exact character edit distance, error breakdown, and alignment opcodes."""
    try:
        from rapidfuzz.distance import Levenshtein  # type: ignore

        raw_opcodes = Levenshtein.opcodes(gt, pred)
        opcodes: list[Opcode] = [
            (str(op.tag), int(op.src_start), int(op.src_end), int(op.dest_start), int(op.dest_end))
            for op in raw_opcodes
        ]
        edits, deletions, insertions, substitutions = _opcodes_to_counts(opcodes)
        return edits, deletions, insertions, substitutions, opcodes
    except ImportError:
        pass

    if len(gt) * len(pred) <= 4_000_000:
        opcodes = _dp_levenshtein_opcodes(gt, pred)
        edits, deletions, insertions, substitutions = _opcodes_to_counts(opcodes)
        return edits, deletions, insertions, substitutions, opcodes

    # Fallback for huge strings when rapidfuzz is not installed:
    # anchor exact matching blocks with SequenceMatcher and refine replace spans via DP.
    matcher = difflib.SequenceMatcher(None, gt, pred, autojunk=False)
    refined: list[Opcode] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace" and (i2 - i1) * (j2 - j1) <= 1_000_000:
            sub_ops = _dp_levenshtein_opcodes(gt[i1:i2], pred[j1:j2])
            for stag, si1, si2, sj1, sj2 in sub_ops:
                refined.append((stag, i1 + si1, i1 + si2, j1 + sj1, j1 + sj2))
        else:
            refined.append((tag, i1, i2, j1, j2))
    edits, deletions, insertions, substitutions = _opcodes_to_counts(refined)
    return edits, deletions, insertions, substitutions, refined


def tokenize_thai_words(text: str) -> list[str]:
    """Tokenize Thai and mixed-script text into words using PyThaiNLP when available."""
    if not text.strip():
        return []
    try:
        from pythainlp.tokenize import word_tokenize  # type: ignore

        tokens = word_tokenize(text, engine="newmm", keep_whitespace=False)
        return [tok for tok in tokens if tok.strip()]
    except ImportError:
        tokens: list[str] = []
        for match in _TOKEN_FALLBACK_RE.findall(text):
            if "\u0e00" <= match[0] <= "\u0e7f":
                parts = [p for p in _THAI_SYLLABLE_SPLIT_RE.split(match) if p]
                tokens.extend(parts)
            else:
                tokens.append(match)
        return tokens


def token_edit_distance(gt_tokens: list[str], pred_tokens: list[str]) -> int:
    """Compute word-level Levenshtein distance between token sequences."""
    try:
        from rapidfuzz.distance import Levenshtein  # type: ignore

        return int(Levenshtein.distance(gt_tokens, pred_tokens))
    except ImportError:
        return _dp_levenshtein_distance_only(gt_tokens, pred_tokens)


def multiset_f1_scores(gt_items: list[str], pred_items: list[str]) -> tuple[float, float, float]:
    """Compute order-invariant multiset `(precision, recall, f1)` via token Counter intersection."""
    if not gt_items and not pred_items:
        return 1.0, 1.0, 1.0
    if not gt_items or not pred_items:
        return 0.0, 0.0, 0.0
    gt_cnt = Counter(gt_items)
    pred_cnt = Counter(pred_items)
    tp = sum((gt_cnt & pred_cnt).values())
    if tp == 0:
        return 0.0, 0.0, 0.0
    prec = tp / len(pred_items)
    rec = tp / len(gt_items)
    f1 = (2.0 * prec * rec) / (prec + rec)
    return prec, rec, f1


def _nonspace_len(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def classify_relocated_opcodes(
    gt_norm: str,
    pred_norm: str,
    opcodes: list[Opcode],
    min_nonspace_chars: int = 4,
) -> tuple[list[dict[str, str]], int]:
    """Match deleted GT blocks against inserted Pred blocks to distinguish relocation from true omission."""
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

    # Iteratively match longest common non-trivial substrings using a 4-gram prefilter
    gram_len = max(2, min_nonspace_chars)
    for _ in range(24):
        best_len = 0
        best_pair: tuple[int, int, int, int, int] | None = None
        del_indices = [idx for idx, sp in enumerate(spans) if sp["op"] == "delete" and _nonspace_len(sp["gt"]) >= min_nonspace_chars]
        ins_indices = [idx for idx, sp in enumerate(spans) if sp["op"] == "insert" and _nonspace_len(sp["pred"]) >= min_nonspace_chars]
        if not del_indices or not ins_indices:
            break

        # Cap to top-40 longest spans to prevent quadratic blowup on noisy pages
        if len(del_indices) > 40:
            del_indices = sorted(del_indices, key=lambda idx: len(spans[idx]["gt"]), reverse=True)[:40]
        if len(ins_indices) > 40:
            ins_indices = sorted(ins_indices, key=lambda idx: len(spans[idx]["pred"]), reverse=True)[:40]

        gram_to_ins: dict[str, list[int]] = {}
        for ii in ins_indices:
            i_txt = spans[ii]["pred"]
            seen_g: set[str] = set()
            for pos in range(0, len(i_txt) - gram_len + 1):
                g = i_txt[pos : pos + gram_len]
                if g not in seen_g and g.strip():
                    seen_g.add(g)
                    gram_to_ins.setdefault(g, []).append(ii)

        for di in del_indices:
            d_txt = spans[di]["gt"]
            if len(d_txt) <= best_len:
                continue
            cand_ins: set[int] = set()
            for pos in range(0, len(d_txt) - gram_len + 1):
                hits = gram_to_ins.get(d_txt[pos : pos + gram_len])
                if hits:
                    cand_ins.update(hits)
            for ii in cand_ins:
                i_txt = spans[ii]["pred"]
                if len(i_txt) <= best_len:
                    continue
                sm = difflib.SequenceMatcher(None, d_txt, i_txt, autojunk=True)
                match = sm.find_longest_match(0, len(d_txt), 0, len(i_txt))
                if match.size == 0 or match.size <= best_len:
                    continue
                sub = d_txt[match.a : match.a + match.size]
                l_trim = len(sub) - len(sub.lstrip())
                r_trim = len(sub) - len(sub.rstrip())
                core_len = match.size - l_trim - r_trim
                if core_len <= best_len:
                    continue
                core = d_txt[match.a + l_trim : match.a + match.size - r_trim]
                if _nonspace_len(core) >= min_nonspace_chars and len(core) > best_len:
                    best_len = len(core)
                    best_pair = (di, match.a + l_trim, ii, match.b + l_trim, len(core))

        if best_pair is None:
            break

        di, d_start, ii, i_start, m_len = best_pair
        d_sp = spans[di]
        i_sp = spans[ii]
        d_txt = d_sp["gt"]
        i_txt = i_sp["pred"]

        d_rep: list[dict[str, str]] = []
        if d_start > 0:
            d_rep.append({"op": "delete", "gt": d_txt[:d_start], "pred": ""})
        d_rep.append({"op": "relocated_del", "gt": d_txt[d_start : d_start + m_len], "pred": ""})
        if d_start + m_len < len(d_txt):
            d_rep.append({"op": "delete", "gt": d_txt[d_start + m_len :], "pred": ""})

        i_rep: list[dict[str, str]] = []
        if i_start > 0:
            i_rep.append({"op": "insert", "gt": "", "pred": i_txt[:i_start]})
        i_rep.append({"op": "relocated_ins", "gt": "", "pred": i_txt[i_start : i_start + m_len]})
        if i_start + m_len < len(i_txt):
            i_rep.append({"op": "insert", "gt": "", "pred": i_txt[i_start + m_len :]})

        # Replace higher index first so lower index remains valid
        if ii > di:
            spans[ii : ii + 1] = i_rep
            spans[di : di + 1] = d_rep
        else:
            spans[di : di + 1] = d_rep
            spans[ii : ii + 1] = i_rep

    has_reloc = any(sp["op"] == "relocated_del" for sp in spans)
    relocated_chars = sum(len(sp["gt"]) for sp in spans if sp["op"] == "relocated_del")
    if has_reloc:
        # Whitespace-only delete residues next to relocated blocks are boundary spaces, not true deletions
        relocated_chars += sum(len(sp["gt"]) for sp in spans if sp["op"] == "delete" and not sp["gt"].strip())
    return spans, relocated_chars


@dataclass
class PageEvalMetrics:
    """Per-page Two-Track OCR accuracy and inference latency telemetry."""

    doc_id: str
    config_name: str
    gt_chars: int
    pred_chars: int
    char_edits: int
    deletions: int
    insertions: int
    substitutions: int
    cer: float
    raw_cer: float
    char_accuracy_pct: float
    thai_wer: float
    word_edits: int
    gt_words: int
    completeness_ratio: float
    recall_warning: bool
    latency_ms: float
    ttft_ms: float | None = None
    decode_tps: float | None = None
    output_tokens: int = 0
    success: bool = True
    error: str | None = None
    # Track 1 extensions (order-invariant F1 & relocation-aware deletion breakdown)
    char_precision: float = 1.0
    char_recall: float = 1.0
    char_f1: float = 1.0
    word_precision: float = 1.0
    word_recall: float = 1.0
    word_f1: float = 1.0
    pred_words: int = 0
    true_deletions: int = 0
    relocated_chars: int = 0
    table_order_mode: str = "none"
    # Track 2 extensions (table structure TEDS & validity)
    has_gt_table: bool = False
    pred_table_count: int = 0
    pred_table_valid: bool | None = None
    pred_table_cells: int = 0
    teds: float | None = None
    teds_struct: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageEvalMetrics":
        """Safely construct PageEvalMetrics from legacy or current checkpoint dicts."""
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if "true_deletions" not in filtered and "deletions" in filtered:
            filtered["true_deletions"] = int(filtered["deletions"])
        return cls(**filtered)


@dataclass
class ModelAggregateMetrics:
    """Aggregate Two-Track accuracy, p95-only latency, throughput, and ephemeral disk metrics."""

    evaluated_pages: int
    succeeded_pages: int
    failed_pages: int
    micro_cer: float
    macro_cer: float
    raw_micro_cer: float
    char_accuracy_pct: float
    micro_thai_wer: float
    total_gt_chars: int
    total_pred_chars: int
    total_deletions: int
    total_insertions: int
    total_substitutions: int
    avg_completeness_ratio: float
    recall_warning_pages: int
    # Speed metrics: per-page latency reports ONLY p95 as requested
    latency_p95_ms: float
    latency_p95_s: float
    ttft_p95_ms: float | None
    avg_decode_tps: float | None
    total_inference_s: float
    pull_time_s: float
    load_ready_time_s: float
    pages_per_sec: float
    pages_per_min: float
    pages_per_hour: float
    pages_per_day: float
    chars_per_sec: float
    # Ephemeral disk lifecycle
    model_disk_gb: float
    purged_freed_gb: float
    weights_purged: bool
    # Two-Track aggregate extensions
    micro_char_f1: float = 0.0
    micro_word_f1: float = 0.0
    total_true_deletions: int = 0
    total_relocated_chars: int = 0
    gt_table_pages: int = 0
    avg_teds: float | None = None
    avg_teds_struct: float | None = None
    pages_with_pred_tables: int = 0
    table_parse_validity_pct: float | None = None


def evaluate_page(
    doc_id: str,
    config_name: str,
    gt_raw: str,
    pred_raw: str,
    latency_ms: float,
    ttft_ms: float | None = None,
    decode_tps: float | None = None,
    output_tokens: int = 0,
    success: bool = True,
    error: str | None = None,
    gt_table_raw: str = "",
) -> tuple[PageEvalMetrics, str, str, list[Opcode]]:
    """Evaluate a single page across Track 1 (Text) and Track 2 (Table TEDS) and return metrics + opcodes."""
    gt_norm = normalize_thai_ocr_text(gt_raw, strip_markup=True)
    if success:
        pred_norm, table_order_mode = flatten_document_for_eval(pred_raw, gt_norm=gt_norm)
    else:
        pred_norm, table_order_mode = "", "none"

    edits, dels, ins, subs, opcodes = char_edit_distance_and_opcodes(gt_norm, pred_norm)
    _, relocated_chars = classify_relocated_opcodes(gt_norm, pred_norm, opcodes)
    relocated_chars = min(dels, relocated_chars)
    true_deletions = max(0, dels - relocated_chars)

    gt_raw_clean = normalize_thai_ocr_text(gt_raw, strip_markup=False)
    pred_raw_clean = normalize_thai_ocr_text(pred_raw, strip_markup=False) if success else ""
    try:
        from rapidfuzz.distance import Levenshtein  # type: ignore

        raw_edits = int(Levenshtein.distance(gt_raw_clean, pred_raw_clean))
    except ImportError:
        raw_edits = (
            _dp_levenshtein_distance_only(gt_raw_clean, pred_raw_clean)
            if len(gt_raw_clean) * len(pred_raw_clean) <= 2_500_000
            else edits
        )

    gt_len = len(gt_norm)
    pred_len = len(pred_norm)
    cer = edits / max(gt_len, 1)
    raw_cer = raw_edits / max(len(gt_raw_clean), 1)
    char_acc = max(0.0, (1.0 - (edits / max(gt_len, pred_len, 1))) * 100.0)

    gt_nonspace = [c for c in gt_norm if not c.isspace()]
    pred_nonspace = [c for c in pred_norm if not c.isspace()]
    c_prec, c_rec, c_f1 = multiset_f1_scores(gt_nonspace, pred_nonspace)

    gt_tokens = tokenize_thai_words(gt_norm)
    pred_tokens = tokenize_thai_words(pred_norm)
    w_edits = token_edit_distance(gt_tokens, pred_tokens)
    thai_wer = w_edits / max(len(gt_tokens), 1)
    w_prec, w_rec, w_f1 = multiset_f1_scores(gt_tokens, pred_tokens)

    completeness = (pred_len / gt_len) if gt_len > 0 else 1.0
    recall_warning = (not success) or (gt_len >= 20 and completeness < 0.85)

    # Track 2: Table Structure Extraction & Conditional TEDS
    _, pred_tables = extract_tables_and_segments(pred_raw) if success else ([], [])
    _, gt_tables = extract_tables_and_segments(gt_table_raw or gt_raw)
    has_gt_table = len(gt_tables) > 0
    pred_table_count = len(pred_tables)
    pred_table_cells = sum(t.cell_count for t in pred_tables)
    pred_table_valid = all(t.is_valid for t in pred_tables) if pred_tables else None
    if has_gt_table:
        teds_val, teds_struct_val = compute_teds_score(gt_tables, pred_tables)
    else:
        teds_val, teds_struct_val = None, None

    metrics = PageEvalMetrics(
        doc_id=doc_id,
        config_name=config_name,
        gt_chars=gt_len,
        pred_chars=pred_len,
        char_edits=edits,
        deletions=dels,
        insertions=ins,
        substitutions=subs,
        cer=cer,
        raw_cer=raw_cer,
        char_accuracy_pct=char_acc,
        thai_wer=thai_wer,
        word_edits=w_edits,
        gt_words=len(gt_tokens),
        completeness_ratio=completeness,
        recall_warning=recall_warning,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        decode_tps=decode_tps,
        output_tokens=output_tokens,
        success=success,
        error=error,
        char_precision=c_prec,
        char_recall=c_rec,
        char_f1=c_f1,
        word_precision=w_prec,
        word_recall=w_rec,
        word_f1=w_f1,
        pred_words=len(pred_tokens),
        true_deletions=true_deletions,
        relocated_chars=relocated_chars,
        table_order_mode=table_order_mode,
        has_gt_table=has_gt_table,
        pred_table_count=pred_table_count,
        pred_table_valid=pred_table_valid,
        pred_table_cells=pred_table_cells,
        teds=teds_val,
        teds_struct=teds_struct_val,
    )
    return metrics, gt_norm, pred_norm, opcodes


def aggregate_model_metrics(
    pages: list[PageEvalMetrics],
    total_inference_s: float,
    pull_time_s: float = 0.0,
    load_ready_time_s: float = 0.0,
    model_disk_gb: float = 0.0,
    purged_freed_gb: float = 0.0,
    weights_purged: bool = False,
) -> ModelAggregateMetrics:
    """Aggregate per-page Two-Track evaluations into leaderboard-ready accuracy and p95-only speed metrics."""
    n = len(pages)
    succeeded = [p for p in pages if p.success]
    failed_count = n - len(succeeded)

    total_gt_chars = sum(p.gt_chars for p in pages)
    total_pred_chars = sum(p.pred_chars for p in pages)
    total_edits = sum(p.char_edits for p in pages)
    total_dels = sum(p.deletions for p in pages)
    total_ins = sum(p.insertions for p in pages)
    total_subs = sum(p.substitutions for p in pages)
    total_word_edits = sum(p.word_edits for p in pages)
    total_gt_words = sum(p.gt_words for p in pages)
    total_true_dels = sum(p.true_deletions for p in pages)
    total_reloc = sum(p.relocated_chars for p in pages)

    micro_cer = total_edits / max(total_gt_chars, 1)
    macro_cer = (sum(p.cer for p in pages) / n) if n else 0.0
    raw_micro_cer = (
        sum(p.raw_cer * max(p.gt_chars, 1) for p in pages) / max(total_gt_chars, 1)
        if n
        else 0.0
    )
    char_accuracy_pct = max(0.0, (1.0 - (total_edits / max(total_gt_chars, total_pred_chars, 1))) * 100.0)
    micro_thai_wer = total_word_edits / max(total_gt_words, 1)
    avg_completeness = (sum(p.completeness_ratio for p in pages) / n) if n else 0.0
    recall_warning_pages = sum(1 for p in pages if p.recall_warning)

    # Corpus-level micro F1 for characters and Thai words
    char_tp = sum(p.char_recall * p.gt_chars for p in pages)
    char_rec = char_tp / max(total_gt_chars, 1)
    char_prec = sum(p.char_precision * p.pred_chars for p in pages) / max(total_pred_chars, 1)
    micro_char_f1 = (2.0 * char_prec * char_rec / (char_prec + char_rec)) if (char_prec + char_rec) > 0 else 0.0

    total_pred_words = sum(p.pred_words for p in pages)
    word_tp = sum(p.word_recall * p.gt_words for p in pages)
    if total_gt_words > 0 and total_pred_words > 0:
        w_rec = word_tp / total_gt_words
        w_prec = sum(p.word_precision * p.pred_words for p in pages) / total_pred_words
        micro_word_f1 = (2.0 * w_prec * w_rec / (w_prec + w_rec)) if (w_prec + w_rec) > 0 else 0.0
    elif n > 0:
        micro_word_f1 = sum(p.word_f1 for p in pages) / n
    else:
        micro_word_f1 = 0.0

    # Track 2: Conditional TEDS & Table Parse Validity
    teds_pages = [p for p in pages if p.teds is not None]
    gt_table_pages = len(teds_pages)
    avg_teds = (sum(float(p.teds) for p in teds_pages) / gt_table_pages) if gt_table_pages else None
    teds_s_vals = [float(p.teds_struct) for p in teds_pages if p.teds_struct is not None]
    avg_teds_struct = (sum(teds_s_vals) / len(teds_s_vals)) if teds_s_vals else None

    pred_tbl_pages = [p for p in pages if p.pred_table_count > 0]
    pages_with_pred_tables = len(pred_tbl_pages)
    table_parse_validity_pct = (
        (100.0 * sum(1 for p in pred_tbl_pages if p.pred_table_valid is True) / pages_with_pred_tables)
        if pages_with_pred_tables > 0
        else None
    )

    latencies_ms = [p.latency_ms for p in succeeded] if succeeded else [p.latency_ms for p in pages]
    latency_p95_ms = percentile_95(latencies_ms)
    latency_p95_s = latency_p95_ms / 1000.0

    ttfts = [p.ttft_ms for p in succeeded if p.ttft_ms is not None]
    ttft_p95_ms = percentile_95(ttfts) if ttfts else None

    tps_vals = [p.decode_tps for p in succeeded if p.decode_tps is not None and p.decode_tps > 0]
    avg_decode_tps = (sum(tps_vals) / len(tps_vals)) if tps_vals else None

    wall_s = max(total_inference_s, 1e-6)
    pages_per_sec = len(succeeded) / wall_s if succeeded else 0.0
    pages_per_min = pages_per_sec * 60.0
    pages_per_hour = pages_per_sec * 3600.0
    pages_per_day = pages_per_sec * 86400.0
    chars_per_sec = total_pred_chars / wall_s

    return ModelAggregateMetrics(
        evaluated_pages=n,
        succeeded_pages=len(succeeded),
        failed_pages=failed_count,
        micro_cer=micro_cer,
        macro_cer=macro_cer,
        raw_micro_cer=raw_micro_cer,
        char_accuracy_pct=char_accuracy_pct,
        micro_thai_wer=micro_thai_wer,
        total_gt_chars=total_gt_chars,
        total_pred_chars=total_pred_chars,
        total_deletions=total_dels,
        total_insertions=total_ins,
        total_substitutions=total_subs,
        avg_completeness_ratio=avg_completeness,
        recall_warning_pages=recall_warning_pages,
        latency_p95_ms=latency_p95_ms,
        latency_p95_s=latency_p95_s,
        ttft_p95_ms=ttft_p95_ms,
        avg_decode_tps=avg_decode_tps,
        total_inference_s=total_inference_s,
        pull_time_s=pull_time_s,
        load_ready_time_s=load_ready_time_s,
        pages_per_sec=pages_per_sec,
        pages_per_min=pages_per_min,
        pages_per_hour=pages_per_hour,
        pages_per_day=pages_per_day,
        chars_per_sec=chars_per_sec,
        model_disk_gb=model_disk_gb,
        purged_freed_gb=purged_freed_gb,
        weights_purged=weights_purged,
        micro_char_f1=micro_char_f1,
        micro_word_f1=micro_word_f1,
        total_true_deletions=total_true_dels,
        total_relocated_chars=total_reloc,
        gt_table_pages=gt_table_pages,
        avg_teds=avg_teds,
        avg_teds_struct=avg_teds_struct,
        pages_with_pred_tables=pages_with_pred_tables,
        table_parse_validity_pct=table_parse_validity_pct,
    )
