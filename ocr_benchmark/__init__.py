"""Thai Government Document OCR Accuracy & Speed Benchmark Suite."""

from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec, load_ocr_config
from ocr_benchmark.dataset import OCRSample, prepare_benchmark_dataset, stratified_sample_records
from ocr_benchmark.metrics import ModelAggregateMetrics, PageEvalMetrics, evaluate_page
from ocr_benchmark.normalize import normalize_thai_ocr_text
from ocr_benchmark.runner import run_ocr_suite

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ModelAggregateMetrics",
    "OCRBenchmarkConfig",
    "OCRModelSpec",
    "OCRSample",
    "PageEvalMetrics",
    "evaluate_page",
    "load_ocr_config",
    "normalize_thai_ocr_text",
    "prepare_benchmark_dataset",
    "run_ocr_suite",
    "stratified_sample_records",
]
