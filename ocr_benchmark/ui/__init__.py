"""Web UI control plane and visual diff inspector for Thai OCR Benchmark."""

from ocr_benchmark.ui.server import (
    BenchmarkUIController,
    create_fastapi_app,
    create_stdlib_http_server,
    serve_ui,
)

__all__ = [
    "BenchmarkUIController",
    "create_fastapi_app",
    "create_stdlib_http_server",
    "serve_ui",
]
