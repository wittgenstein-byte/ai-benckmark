"""Accuracy (CER, Char Accuracy, Thai WER, Edit Opcodes) and Speed (p95-only latency) metrics."""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass

from ocr_benchmark.normalize import normalize_thai_ocr_text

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


@dataclass
class PageEvalMetrics:
    """Per-page OCR accuracy and inference latency telemetry."""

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


@dataclass
class ModelAggregateMetrics:
    """Aggregate accuracy, p95-only latency, throughput, and ephemeral disk metrics."""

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
) -> tuple[PageEvalMetrics, str, str, list[Opcode]]:
    """Evaluate a single page and return metrics + normalized texts + alignment opcodes."""
    gt_norm = normalize_thai_ocr_text(gt_raw, strip_markup=True)
    pred_norm = normalize_thai_ocr_text(pred_raw, strip_markup=True) if success else ""

    edits, dels, ins, subs, opcodes = char_edit_distance_and_opcodes(gt_norm, pred_norm)

    gt_raw_clean = normalize_thai_ocr_text(gt_raw, strip_markup=False)
    pred_raw_clean = normalize_thai_ocr_text(pred_raw, strip_markup=False) if success else ""
    try:
        from rapidfuzz.distance import Levenshtein  # type: ignore

        raw_edits = int(Levenshtein.distance(gt_raw_clean, pred_raw_clean))
    except ImportError:
        raw_edits = _dp_levenshtein_distance_only(gt_raw_clean, pred_raw_clean) if len(gt_raw_clean) * len(pred_raw_clean) <= 2_500_000 else edits

    gt_len = len(gt_norm)
    pred_len = len(pred_norm)
    cer = edits / max(gt_len, 1)
    raw_cer = raw_edits / max(len(gt_raw_clean), 1)
    char_acc = max(0.0, (1.0 - (edits / max(gt_len, pred_len, 1))) * 100.0)

    gt_tokens = tokenize_thai_words(gt_norm)
    pred_tokens = tokenize_thai_words(pred_norm)
    w_edits = token_edit_distance(gt_tokens, pred_tokens)
    thai_wer = w_edits / max(len(gt_tokens), 1)

    completeness = (pred_len / gt_len) if gt_len > 0 else 1.0
    recall_warning = (not success) or (gt_len >= 20 and completeness < 0.85)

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
    """Aggregate per-page evaluations into leaderboard-ready accuracy and p95-only speed metrics."""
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
    )
