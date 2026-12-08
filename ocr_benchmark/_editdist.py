"""Shared RapidFuzz edit distance and alignment for benchmark metrics."""

from __future__ import annotations

from typing import Any, Sequence

from rapidfuzz.distance import Levenshtein

Opcode = tuple[str, int, int, int, int]


def levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    return Levenshtein.distance(a, b)


def levenshtein_opcodes(gt: str, pred: str) -> list[Opcode]:
    return [
        (op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end)
        for op in Levenshtein.opcodes(gt, pred)
    ]
