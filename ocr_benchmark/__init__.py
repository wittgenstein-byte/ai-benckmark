"""Thai Government Document OCR Accuracy & Speed Benchmark Suite."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "1.0.0"

_EXPORTS: dict[str, tuple[str, str]] = {
    "ModelAggregateMetrics": ("ocr_benchmark.metrics", "ModelAggregateMetrics"),
    "OCRBenchmarkConfig": ("ocr_benchmark.config", "OCRBenchmarkConfig"),
    "OCRModelSpec": ("ocr_benchmark.config", "OCRModelSpec"),
    "OCRSample": ("ocr_benchmark.dataset", "OCRSample"),
    "PageEvalMetrics": ("ocr_benchmark.metrics", "PageEvalMetrics"),
    "evaluate_page": ("ocr_benchmark.metrics", "evaluate_page"),
    "load_ocr_config": ("ocr_benchmark.config", "load_ocr_config"),
    "normalize_thai_ocr_text": ("ocr_benchmark.normalize", "normalize_thai_ocr_text"),
    "prepare_benchmark_dataset": ("ocr_benchmark.dataset", "prepare_benchmark_dataset"),
    "run_ocr_suite": ("ocr_benchmark.runner", "run_ocr_suite"),
    "stratified_sample_records": ("ocr_benchmark.dataset", "stratified_sample_records"),
}

__all__ = ["__version__", *_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module 'ocr_benchmark' has no attribute '{name}'")
