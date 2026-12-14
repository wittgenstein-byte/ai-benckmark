"""Two-Track Accuracy (Track 1: CER/WER/F1/Opcodes; Track 2: TEDS & Table Validity) and p95 Speed metrics."""

from __future__ import annotations

import difflib
import math
import random
from collections import Counter
from dataclasses import dataclass, fields
from typing import Any

from ocr_benchmark._editdist import levenshtein_distance, levenshtein_opcodes

from ocr_benchmark.normalize import normalize_thai_ocr_text
from ocr_benchmark.table_parser import (
    compute_canonical_teds_score,
    compute_teds_score,
    extract_tables_and_segments,
    flatten_document_for_eval,
)

Opcode = tuple[str, int, int, int, int]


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
    opcodes: list[Opcode] = levenshtein_opcodes(gt, pred)
    edits, deletions, insertions, substitutions = _opcodes_to_counts(opcodes)
    return edits, deletions, insertions, substitutions, opcodes


def tokenize_thai_words(text: str) -> list[str]:
    """Tokenize Thai and mixed-script text using PyThaiNLP's newmm engine."""
    if not text.strip():
        return []

    from pythainlp.tokenize import word_tokenize

    tokens = word_tokenize(text, engine="newmm", keep_whitespace=False)
    return [tok for tok in tokens if tok.strip()]


def token_edit_distance(gt_tokens: list[str], pred_tokens: list[str]) -> int:
    """Compute word-level Levenshtein distance between token sequences."""
    return levenshtein_distance(gt_tokens, pred_tokens)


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
    # Track 2 extensions (table structure TEDS & multi-level grid validity)
    has_gt_table: bool = False
    pred_table_count: int = 0
    pred_table_valid: bool | None = None
    pred_table_cells: int = 0
    teds: float | None = None
    teds_struct: float | None = None
    pred_table_parse_rate: float | None = None
    pred_table_render_rate: float | None = None
    pred_table_grid_strict_rate: float | None = None
    pred_table_row_consistency: float | None = None
    pred_table_overflow_count: int = 0
    # Decoupled fairness extensions (CER-NoSpace, Canonical Cross-Format TEDS, Plain-OCR exclusion)
    gt_chars_nospace: int = 0
    char_edits_nospace: int = 0
    cer_nospace: float = 0.0
    teds_canonical: float | None = None
    teds_canonical_struct: float | None = None
    table_capable: bool = True
    completion_issue: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageEvalMetrics":
        """Safely construct PageEvalMetrics from legacy or current checkpoint dicts."""
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if "true_deletions" not in filtered and "deletions" in filtered:
            filtered["true_deletions"] = int(filtered["deletions"])
        if "gt_chars_nospace" not in filtered and "gt_chars" in filtered:
            filtered["gt_chars_nospace"] = int(filtered["gt_chars"])
        if "char_edits_nospace" not in filtered and "char_edits" in filtered:
            filtered["char_edits_nospace"] = int(filtered["char_edits"])
        if "cer_nospace" not in filtered and "cer" in filtered:
            filtered["cer_nospace"] = float(filtered["cer"])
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
    latency_p95_ms: float | None
    latency_p95_s: float | None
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
    total_pred_tables: int = 0
    table_parse_pct: float | None = None
    table_render_pct: float | None = None
    table_grid_strict_pct: float | None = None
    table_row_consistency_pct: float | None = None
    table_overflow_count: int = 0
    micro_cer_nospace: float = 0.0
    macro_cer_nospace: float = 0.0
    total_gt_chars_nospace: int = 0
    total_char_edits_nospace: int = 0
    avg_teds_canonical: float | None = None
    avg_teds_canonical_struct: float | None = None
    table_capable: bool = True
    # Speed benchmark protocol metadata (Single-Page Latency c=1 vs Separate System Throughput)
    speed_mode: str = "configured"
    effective_concurrency: int = 1
    throughput_concurrency: int | None = None
    throughput_pages: int | None = None
    throughput_wall_s: float | None = None
    throughput_pages_per_sec: float | None = None
    throughput_pages_per_min: float | None = None
    throughput_pages_per_day: float | None = None
    throughput_latency_p95_ms: float | None = None
    latency_sample_pages: int = 0
    stream_interrupted_pages: int = 0
    max_tokens_pages: int = 0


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
    table_capable: bool = True,
    completion_issue: str | None = None,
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
    raw_edits = levenshtein_distance(gt_raw_clean, pred_raw_clean)

    gt_len = len(gt_norm)
    pred_len = len(pred_norm)
    cer = edits / max(gt_len, 1)
    raw_cer = raw_edits / max(len(gt_raw_clean), 1)
    char_acc = max(0.0, (1.0 - (edits / max(gt_len, pred_len, 1))) * 100.0)

    gt_nonspace = [c for c in gt_norm if not c.isspace()]
    pred_nonspace = [c for c in pred_norm if not c.isspace()]
    c_prec, c_rec, c_f1 = multiset_f1_scores(gt_nonspace, pred_nonspace)
    gt_ns_str = "".join(gt_nonspace)
    pred_ns_str = "".join(pred_nonspace)
    edits_ns = levenshtein_distance(gt_ns_str, pred_ns_str)
    gt_ns_len = len(gt_ns_str)
    cer_ns = edits_ns / max(gt_ns_len, 1)

    gt_tokens = tokenize_thai_words(gt_norm)
    pred_tokens = tokenize_thai_words(pred_norm)
    w_edits = token_edit_distance(gt_tokens, pred_tokens)
    thai_wer = w_edits / max(len(gt_tokens), 1)
    w_prec, w_rec, w_f1 = multiset_f1_scores(gt_tokens, pred_tokens)

    completeness = (pred_len / gt_len) if gt_len > 0 else 1.0
    recall_warning = (not success) or (gt_len >= 20 and completeness < 0.85)

    # Track 2: Table Structure Extraction, Conditional TEDS & Unified Multi-Level Grid Validity
    _, pred_tables = extract_tables_and_segments(pred_raw) if success else ([], [])
    _, gt_tables_all = extract_tables_and_segments(gt_table_raw or gt_raw)
    gt_tables = [t for t in gt_tables_all if t.rows]
    non_empty_pred_tables = [t for t in pred_tables if t.rows]

    has_gt_table = len(gt_tables) > 0
    pred_table_count = len(pred_tables)
    pred_table_cells = sum(t.cell_count for t in pred_tables)
    if pred_tables:
        k_tbl = float(len(pred_tables))
        pred_table_parse_rate = sum(1.0 for t in pred_tables if t.parse_valid) / k_tbl
        pred_table_render_rate = sum(1.0 for t in pred_tables if t.render_valid) / k_tbl
        pred_table_grid_strict_rate = sum(1.0 for t in pred_tables if t.grid_strict_valid) / k_tbl
        pred_table_row_consistency = sum(t.row_consistency for t in pred_tables) / k_tbl
        pred_table_overflow_count = sum(1 for t in pred_tables if t.has_row_overflow)
        pred_table_valid = all(t.grid_strict_valid for t in pred_tables)
    else:
        pred_table_parse_rate = None
        pred_table_render_rate = None
        pred_table_grid_strict_rate = None
        pred_table_row_consistency = None
        pred_table_overflow_count = 0
        pred_table_valid = None

    if has_gt_table and table_capable:
        teds_val, teds_struct_val = compute_teds_score(gt_tables, non_empty_pred_tables)
        teds_can_val, teds_can_struct_val = compute_canonical_teds_score(gt_tables, non_empty_pred_tables)
    else:
        teds_val, teds_struct_val = None, None
        teds_can_val, teds_can_struct_val = None, None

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
        pred_table_parse_rate=pred_table_parse_rate,
        pred_table_render_rate=pred_table_render_rate,
        pred_table_grid_strict_rate=pred_table_grid_strict_rate,
        pred_table_row_consistency=pred_table_row_consistency,
        pred_table_overflow_count=pred_table_overflow_count,
        gt_chars_nospace=gt_ns_len,
        char_edits_nospace=edits_ns,
        cer_nospace=cer_ns,
        teds_canonical=teds_can_val,
        teds_canonical_struct=teds_can_struct_val,
        table_capable=bool(table_capable),
        completion_issue=completion_issue,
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
    speed_mode: str = "configured",
    effective_concurrency: int = 1,
    throughput_stats: dict[str, Any] | None = None,
    table_capable: bool = True,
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

    # Corpus-level space-stripped CER
    total_gt_ns = sum(p.gt_chars_nospace for p in pages)
    total_edits_ns = sum(p.char_edits_nospace for p in pages)
    micro_cer_ns = total_edits_ns / max(total_gt_ns, 1)
    macro_cer_ns = (sum(p.cer_nospace for p in pages) / n) if n else 0.0

    # Track 2: TEDS over GT table pages and grid validity over predicted tables.
    eff_table_capable = bool(table_capable) and (all(getattr(p, "table_capable", True) for p in pages) if pages else True)
    gt_table_pages = sum(1 for p in pages if p.has_gt_table or p.teds is not None)
    if eff_table_capable:
        teds_pages = [p for p in pages if p.teds is not None]
        avg_teds = (sum(float(p.teds) for p in teds_pages) / len(teds_pages)) if teds_pages else None
        teds_s_vals = [float(p.teds_struct) for p in teds_pages if p.teds_struct is not None]
        avg_teds_struct = (sum(teds_s_vals) / len(teds_s_vals)) if teds_s_vals else None
        teds_c_vals = [float(p.teds_canonical) for p in pages if p.teds_canonical is not None]
        avg_teds_canonical = (sum(teds_c_vals) / len(teds_c_vals)) if teds_c_vals else None
        teds_cs_vals = [float(p.teds_canonical_struct) for p in pages if p.teds_canonical_struct is not None]
        avg_teds_canonical_struct = (sum(teds_cs_vals) / len(teds_cs_vals)) if teds_cs_vals else None
    else:
        avg_teds = None
        avg_teds_struct = None
        avg_teds_canonical = None
        avg_teds_canonical_struct = None

    pred_tbl_pages = [p for p in pages if p.pred_table_count > 0]
    pages_with_pred_tables = len(pred_tbl_pages)
    total_pred_tables = sum(p.pred_table_count for p in pred_tbl_pages)
    table_overflow_count = sum(int(p.pred_table_overflow_count) for p in pred_tbl_pages)

    if total_pred_tables > 0:
        def _weighted_pct(attr: str) -> float | None:
            total = 0.0
            for p in pred_tbl_pages:
                rate = getattr(p, attr)
                if rate is None:
                    return None  # A legacy checkpoint may lack this measurement.
                total += float(rate) * p.pred_table_count
            return 100.0 * total / total_pred_tables

        table_parse_pct: float | None = _weighted_pct("pred_table_parse_rate")
        table_render_pct: float | None = _weighted_pct("pred_table_render_rate")
        table_grid_strict_pct: float | None = _weighted_pct("pred_table_grid_strict_rate")
        table_row_consistency_pct: float | None = _weighted_pct("pred_table_row_consistency")
        table_parse_validity_pct = table_parse_pct  # Legacy JSON field.
    else:
        table_parse_pct = None
        table_render_pct = None
        table_grid_strict_pct = None
        table_row_consistency_pct = None
        table_parse_validity_pct = None

    stream_interrupted_pages = sum(p.completion_issue == "stream_interrupted" for p in pages)
    max_tokens_pages = sum(p.completion_issue == "max_tokens" for p in pages)
    timed_pages = [p for p in succeeded if p.completion_issue is None]
    latency_pages = timed_pages
    if not succeeded and not (stream_interrupted_pages or max_tokens_pages):
        latency_pages = pages  # Preserve the existing all-failed fallback for unclassified errors.
    latency_p95_ms = percentile_95([p.latency_ms for p in latency_pages]) if latency_pages else None
    latency_p95_s = latency_p95_ms / 1000.0 if latency_p95_ms is not None else None

    ttfts = [p.ttft_ms for p in timed_pages if p.ttft_ms is not None]
    ttft_p95_ms = percentile_95(ttfts) if ttfts else None

    tps_vals = [p.decode_tps for p in timed_pages if p.decode_tps is not None and p.decode_tps > 0]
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
        total_pred_tables=total_pred_tables,
        table_parse_pct=table_parse_pct,
        table_render_pct=table_render_pct,
        table_grid_strict_pct=table_grid_strict_pct,
        table_row_consistency_pct=table_row_consistency_pct,
        table_overflow_count=table_overflow_count,
        micro_cer_nospace=micro_cer_ns,
        macro_cer_nospace=macro_cer_ns,
        total_gt_chars_nospace=total_gt_ns,
        total_char_edits_nospace=total_edits_ns,
        avg_teds_canonical=avg_teds_canonical,
        avg_teds_canonical_struct=avg_teds_canonical_struct,
        table_capable=eff_table_capable,
        speed_mode=speed_mode,
        effective_concurrency=effective_concurrency,
        throughput_concurrency=(throughput_stats or {}).get("concurrency"),
        throughput_pages=(throughput_stats or {}).get("pages"),
        throughput_wall_s=(throughput_stats or {}).get("wall_s"),
        throughput_pages_per_sec=(throughput_stats or {}).get("pages_per_sec"),
        throughput_pages_per_min=(throughput_stats or {}).get("pages_per_min"),
        throughput_pages_per_day=(throughput_stats or {}).get("pages_per_day"),
        throughput_latency_p95_ms=(throughput_stats or {}).get("latency_p95_ms"),
        latency_sample_pages=len(latency_pages),
        stream_interrupted_pages=stream_interrupted_pages,
        max_tokens_pages=max_tokens_pages,
    )


def _quantile_sorted(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _extract_page_stat_map(records: list[Any]) -> dict[str, dict[str, Any]]:
    by_doc: dict[str, dict[str, Any]] = {}
    for rec in records:
        if isinstance(rec, PageEvalMetrics):
            doc_id = rec.doc_id
            edits = int(rec.char_edits)
            gt_chars = int(rec.gt_chars)
            teds = rec.teds
        elif isinstance(rec, dict):
            m = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else rec
            doc_id = str(rec.get("doc_id") or m.get("doc_id") or "")
            edits = int(m.get("char_edits", 0))
            gt_chars = int(m.get("gt_chars", 0))
            teds = m.get("teds")
        else:
            continue
        if not doc_id:
            continue
        by_doc[doc_id] = {
            "char_edits": edits,
            "gt_chars": gt_chars,
            "teds": float(teds) if teds is not None else None,
        }
    return by_doc


def _two_sided_bootstrap_p(diffs: list[float]) -> float:
    if not diffs:
        return 1.0
    n = len(diffs)
    p_le = sum(1 for d in diffs if d <= 0.0) / n
    p_ge = sum(1 for d in diffs if d >= 0.0) / n
    return min(1.0, 2.0 * min(p_le, p_ge))


def compute_paired_bootstrap_ci(
    records_by_model: dict[str, list[Any]],
    baseline_model: str | None = None,
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute single-model and paired bootstrap confidence intervals for Micro CER and Mean TEDS."""
    alpha_lo = (1.0 - ci_level) / 2.0
    alpha_hi = 1.0 - alpha_lo
    rng = random.Random(seed)

    page_maps: dict[str, dict[str, dict[str, Any]]] = {
        name: _extract_page_stat_map(recs)
        for name, recs in records_by_model.items()
        if recs
    }
    if not page_maps:
        return {
            "method": "paired_bootstrap",
            "n_resamples": n_resamples,
            "ci_level": ci_level,
            "seed": seed,
            "baseline_model": None,
            "models": {},
        }

    per_model_stats: dict[str, dict[str, Any]] = {}
    for name, doc_map in page_maps.items():
        docs = sorted(doc_map.keys())
        n_docs = len(docs)
        edits_arr = [doc_map[d]["char_edits"] for d in docs]
        gt_arr = [doc_map[d]["gt_chars"] for d in docs]
        obs_cer = sum(edits_arr) / max(sum(gt_arr), 1)

        cer_boot: list[float] = []
        for _ in range(n_resamples):
            idxs = [rng.randrange(n_docs) for _ in range(n_docs)]
            s_ed = sum(edits_arr[i] for i in idxs)
            s_gt = sum(gt_arr[i] for i in idxs)
            cer_boot.append(s_ed / max(s_gt, 1))
        cer_boot.sort()

        teds_vals = [float(doc_map[d]["teds"]) for d in docs if doc_map[d]["teds"] is not None]
        teds_ci: dict[str, Any] | None = None
        if teds_vals:
            m_tbl = len(teds_vals)
            obs_teds = sum(teds_vals) / m_tbl
            teds_boot: list[float] = []
            for _ in range(n_resamples):
                idxs = [rng.randrange(m_tbl) for _ in range(m_tbl)]
                teds_boot.append(sum(teds_vals[i] for i in idxs) / m_tbl)
            teds_boot.sort()
            teds_ci = {
                "n_table_pages": m_tbl,
                "mean": round(obs_teds, 6),
                "ci_low": round(_quantile_sorted(teds_boot, alpha_lo), 6),
                "ci_high": round(_quantile_sorted(teds_boot, alpha_hi), 6),
            }

        per_model_stats[name] = {
            "n_pages": n_docs,
            "cer": {
                "estimate": round(obs_cer, 6),
                "ci_low": round(_quantile_sorted(cer_boot, alpha_lo), 6),
                "ci_high": round(_quantile_sorted(cer_boot, alpha_hi), 6),
            },
            "teds": teds_ci,
            "paired_vs_baseline": None,
        }

    chosen_baseline = baseline_model if baseline_model in page_maps else min(
        page_maps.keys(),
        key=lambda m: per_model_stats[m]["cer"]["estimate"],
    )
    base_map = page_maps[chosen_baseline]

    for name, doc_map in page_maps.items():
        if name == chosen_baseline:
            continue
        common_docs = sorted(set(base_map.keys()) & set(doc_map.keys()))
        if not common_docs:
            continue
        n_common = len(common_docs)
        b_edits = [base_map[d]["char_edits"] for d in common_docs]
        b_gt = [base_map[d]["gt_chars"] for d in common_docs]
        o_edits = [doc_map[d]["char_edits"] for d in common_docs]
        o_gt = [doc_map[d]["gt_chars"] for d in common_docs]

        obs_delta_cer = (sum(o_edits) / max(sum(o_gt), 1)) - (sum(b_edits) / max(sum(b_gt), 1))
        cer_diffs: list[float] = []
        for _ in range(n_resamples):
            idxs = [rng.randrange(n_common) for _ in range(n_common)]
            c_o = sum(o_edits[i] for i in idxs) / max(sum(o_gt[i] for i in idxs), 1)
            c_b = sum(b_edits[i] for i in idxs) / max(sum(b_gt[i] for i in idxs), 1)
            cer_diffs.append(c_o - c_b)
        cer_diffs.sort()
        cer_lo = _quantile_sorted(cer_diffs, alpha_lo)
        cer_hi = _quantile_sorted(cer_diffs, alpha_hi)

        common_tbl_docs = [
            d for d in common_docs if base_map[d]["teds"] is not None and doc_map[d]["teds"] is not None
        ]
        paired_teds: dict[str, Any] | None = None
        if common_tbl_docs:
            m_common = len(common_tbl_docs)
            b_teds = [float(base_map[d]["teds"]) for d in common_tbl_docs]
            o_teds = [float(doc_map[d]["teds"]) for d in common_tbl_docs]
            obs_delta_teds = (sum(o_teds) / m_common) - (sum(b_teds) / m_common)
            teds_diffs: list[float] = []
            for _ in range(n_resamples):
                idxs = [rng.randrange(m_common) for _ in range(m_common)]
                t_o = sum(o_teds[i] for i in idxs) / m_common
                t_b = sum(b_teds[i] for i in idxs) / m_common
                teds_diffs.append(t_o - t_b)
            teds_diffs.sort()
            teds_lo = _quantile_sorted(teds_diffs, alpha_lo)
            teds_hi = _quantile_sorted(teds_diffs, alpha_hi)
            paired_teds = {
                "n_paired_table_pages": m_common,
                "delta": round(obs_delta_teds, 6),
                "ci_low": round(teds_lo, 6),
                "ci_high": round(teds_hi, 6),
                "p_value": round(_two_sided_bootstrap_p(teds_diffs), 6),
                "significant": not (teds_lo <= 0.0 <= teds_hi),
            }

        per_model_stats[name]["paired_vs_baseline"] = {
            "baseline_model": chosen_baseline,
            "n_paired_pages": n_common,
            "cer": {
                "delta": round(obs_delta_cer, 6),
                "ci_low": round(cer_lo, 6),
                "ci_high": round(cer_hi, 6),
                "p_value": round(_two_sided_bootstrap_p(cer_diffs), 6),
                "significant": not (cer_lo <= 0.0 <= cer_hi),
            },
            "teds": paired_teds,
        }

    return {
        "method": "paired_bootstrap",
        "n_resamples": n_resamples,
        "ci_level": ci_level,
        "seed": seed,
        "baseline_model": chosen_baseline,
        "models": per_model_stats,
    }
