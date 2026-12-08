"""Levenshtein distance/opcodes with C++ rapidfuzz fast path and pure-stdlib fallback."""

from __future__ import annotations

import difflib
from importlib.metadata import version as _pkg_version
from typing import Any, Sequence

try:
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein  # type: ignore
except ImportError:  # pragma: no cover - pure-stdlib fallback when rapidfuzz is absent
    _RFLevenshtein = None

Opcode = tuple[str, int, int, int, int]
_DP_CELL_LIMIT = 250_000


def safe_package_version(pkg_name: str) -> str:
    """Return installed package version or `'stdlib-fallback'` when missing."""
    try:
        return _pkg_version(pkg_name)
    except Exception:
        return "stdlib-fallback"


def _dp_levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Two-row O(min(len(a), len(b))) exact Levenshtein distance in pure Python."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ch_a in enumerate(a, 1):
        curr = [i]
        for j, ch_b in enumerate(b, 1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _dp_opcodes(s1: str, s2: str, off1: int = 0, off2: int = 0) -> list[Opcode]:
    """Exact Wagner-Fischer Levenshtein opcodes with offset translation."""
    n, m = len(s1), len(s2)
    if n == 0 and m == 0:
        return []
    if n == 0:
        return [("insert", off1, off1, off2, off2 + m)]
    if m == 0:
        return [("delete", off1, off1 + n, off2, off2)]

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        c1 = s1[i - 1]
        row = dp[i]
        prow = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if c1 == s2[j - 1] else 1
            row[j] = min(prow[j] + 1, row[j - 1] + 1, prow[j - 1] + cost)

    raw_ops: list[tuple[str, int, int, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        cur = dp[i][j]
        if i > 0 and j > 0:
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            if cur == dp[i - 1][j - 1] + cost:
                tag = "equal" if cost == 0 else "replace"
                raw_ops.append((tag, off1 + i - 1, off1 + i, off2 + j - 1, off2 + j))
                i -= 1
                j -= 1
                continue
        if i > 0 and cur == dp[i - 1][j] + 1:
            raw_ops.append(("delete", off1 + i - 1, off1 + i, off2 + j, off2 + j))
            i -= 1
        else:
            raw_ops.append(("insert", off1 + i, off1 + i, off2 + j - 1, off2 + j))
            j -= 1

    raw_ops.reverse()
    merged: list[Opcode] = []
    for tag, a1, a2, b1, b2 in raw_ops:
        if merged and merged[-1][0] == tag and merged[-1][2] == a1 and merged[-1][4] == b1:
            pt, pa1, _, pb1, _ = merged[-1]
            merged[-1] = (pt, pa1, a2, pb1, b2)
        else:
            merged.append((tag, a1, a2, b1, b2))
    return merged


def levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Compute exact Levenshtein distance between strings or token sequences."""
    if _RFLevenshtein is not None:
        return int(_RFLevenshtein.distance(a, b))
    return _dp_levenshtein_distance(a, b)


def levenshtein_opcodes(gt: str, pred: str) -> list[Opcode]:
    """Compute alignment opcodes `(tag, i1, i2, j1, j2)` between two strings."""
    if _RFLevenshtein is not None:
        return [
            (op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end)
            for op in _RFLevenshtein.opcodes(gt, pred)
        ]
    if len(gt) * len(pred) <= _DP_CELL_LIMIT:
        return _dp_opcodes(gt, pred)
    sm = difflib.SequenceMatcher(None, gt, pred, autojunk=False)
    out: list[Opcode] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and (i2 - i1) * (j2 - j1) <= _DP_CELL_LIMIT:
            out.extend(_dp_opcodes(gt[i1:i2], pred[j1:j2], i1, j1))
        else:
            out.append((tag, i1, i2, j1, j2))
    return out
