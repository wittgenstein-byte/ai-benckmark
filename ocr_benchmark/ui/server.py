"""Web UI Controller + FastAPI app + stdlib ThreadingHTTPServer fallback on port 8080."""

from __future__ import annotations

import asyncio
import hmac
import json
import mimetypes
import os
import shutil
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from llm_benchmark.monitor import SystemMonitor
from ocr_benchmark.bbox_overlay import build_annotated_boxes, save_annotated_document_png
from ocr_benchmark.checkpoint import load_commits_index
from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec
from ocr_benchmark.metrics import char_edit_distance_and_opcodes
from ocr_benchmark.normalize import normalize_thai_ocr_text
from ocr_benchmark.preflight import run_preflight_checks
from ocr_benchmark.runner import (
    _resolve_portable_image_path,
    generate_run_id,
    re_evaluate_run,
    run_ocr_suite,
    update_page_ground_truth,
)
from ocr_benchmark.table_parser import flatten_document_for_eval
from ocr_benchmark.visualizer import build_diff_spans, sanitize_slug

try:
    from fastapi import Body, FastAPI, HTTPException, Request  # type: ignore
    from fastapi.responses import FileResponse, HTMLResponse  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback when FastAPI is not installed
    Body = FastAPI = HTTPException = Request = FileResponse = HTMLResponse = Any  # type: ignore

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class BenchmarkUIController:
    """Thread-safe state manager and query layer for the OCR Benchmark Web UI."""

    def __init__(
        self,
        bench_config: OCRBenchmarkConfig,
        models: dict[str, OCRModelSpec],
        default_backend: str | None = None,
        use_docker: bool = True,
        hf_token: str | None = None,
        initial_run_id: str | None = None,
        ui_token: str | None = None,
    ) -> None:
        self.bench_config = bench_config
        self.models = models
        self.default_backend = default_backend
        self.use_docker = use_docker
        self.hf_token = hf_token
        self.ui_token = ui_token if ui_token is not None else (os.environ.get("OCR_UI_TOKEN") or None)

        self._lock = threading.Lock()
        self._pause_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._is_running = False
        self._active_run_id = initial_run_id or self._latest_run_id()
        self._last_error: str | None = None
        self._sys_monitor = SystemMonitor(interval_s=1.0)

        self._model_states: dict[str, dict[str, Any]] = {
            name: {
                "name": name,
                "display_name": spec.display_name,
                "hf_repo_id": spec.hf_repo_id,
                "container_group": spec.container_group,
                "stage": "pending",
                "completed_pages": 0,
                "total_pages": bench_config.sample_size,
            }
            for name, spec in models.items()
        }

    def verify_token(self, provided: str | None) -> bool:
        """Verify X-UI-Token / Bearer token using constant-time comparison."""
        if not self.ui_token:
            return True
        if not provided:
            return False
        return hmac.compare_digest(provided.strip(), self.ui_token)

    def _output_root(self) -> Path:
        root = Path(self.bench_config.output_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _data_root(self) -> Path:
        root = Path(self.bench_config.data_dir)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _latest_run_id(self) -> str | None:
        runs = self.list_runs()
        return runs[0]["run_id"] if runs else None

    def list_runs(self) -> list[dict[str, Any]]:
        root = self._output_root()
        items: list[dict[str, Any]] = []
        for entry in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
            if not entry.is_dir():
                continue
            lb_path = entry / "leaderboard.json"
            models_count = 0
            sample_size = self.bench_config.sample_size
            if lb_path.exists():
                try:
                    lb = json.loads(lb_path.read_text(encoding="utf-8"))
                    models_count = len(lb.get("models", []))
                    sample_size = int(lb.get("sample_size", sample_size))
                except Exception:
                    pass
            items.append(
                {
                    "run_id": entry.name,
                    "models_completed": models_count,
                    "sample_size": sample_size,
                }
            )
        return items

    def _resolve_run_dir(self, run_id: str | None) -> Path | None:
        target = run_id or self._active_run_id or self._latest_run_id()
        if not target:
            return None
        safe_id = Path(target).name
        candidate = self._output_root() / safe_id
        return candidate if candidate.exists() and candidate.is_dir() else None

    def _on_progress(self, event: dict[str, Any]) -> None:
        with self._lock:
            m_name = event.get("model_name")
            if m_name and m_name in self._model_states:
                st = self._model_states[m_name]
                stage = event.get("stage", st["stage"])
                st["stage"] = stage
                if "completed_pages" in event:
                    st["completed_pages"] = int(event["completed_pages"])
                if "total_pages" in event:
                    st["total_pages"] = int(event["total_pages"])
                if "metrics" in event:
                    st["metrics"] = event["metrics"]
                if "error" in event:
                    st["error"] = str(event["error"])
                elif stage in {"queued", "pulling", "loading_container", "running"}:
                    st["error"] = None

    def _host_telemetry(self) -> dict[str, Any]:
        sample = self._sys_monitor._collect_once()
        disk = shutil.disk_usage(str(self._data_root()))
        gpus = [
            {
                "index": g.index,
                "name": g.name,
                "gpu_util_pct": g.gpu_util_pct,
                "vram_used_mb": g.vram_used_mb,
                "vram_total_mb": g.vram_total_mb,
                "temp_c": g.temp_c,
                "power_w": g.power_w,
            }
            for g in sample.gpus
        ]
        return {
            "cpu_pct": round(sample.cpu_pct, 1),
            "ram_used_gb": round(sample.ram_used_gb, 2),
            "ram_total_gb": round(sample.ram_total_gb, 2),
            "ram_pct": round(sample.ram_pct, 1),
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "disk_total_gb": round(disk.total / (1024**3), 2),
            "gpus": gpus,
        }

    def _available_model_names_for_run(self, run_dir: Path | None) -> list[str]:
        names = list(self.models.keys())
        seen = set(names)
        if run_dir and run_dir.exists():
            lb_path = run_dir / "leaderboard.json"
            if lb_path.exists():
                try:
                    lb = json.loads(lb_path.read_text(encoding="utf-8"))
                    for item in lb.get("models", []):
                        m_name = str(item.get("model", {}).get("name", ""))
                        if m_name and m_name not in seen:
                            seen.add(m_name)
                            names.append(m_name)
                except Exception:
                    pass
        return names

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            run_dir = self._resolve_run_dir(None)
            return {
                "is_running": self._is_running,
                "paused": self._pause_event.is_set(),
                "active_run_id": self._active_run_id,
                "last_error": self._last_error,
                "sample_size": self.bench_config.sample_size,
                "models": list(self._model_states.values()),
                "run_models": self._available_model_names_for_run(run_dir),
                "system": self._host_telemetry(),
            }

    def get_leaderboard(self, run_id: str | None = None) -> dict[str, Any]:
        run_dir = self._resolve_run_dir(run_id)
        if not run_dir:
            return {"run_id": None, "models": [], "sample_size": self.bench_config.sample_size}
        lb_path = run_dir / "leaderboard.json"
        if not lb_path.exists():
            return {"run_id": run_dir.name, "models": [], "sample_size": self.bench_config.sample_size}
        return json.loads(lb_path.read_text(encoding="utf-8"))

    def get_commits(self, run_id: str | None = None) -> dict[str, Any]:
        run_dir = self._resolve_run_dir(run_id)
        if not run_dir:
            return {"run_id": None, "commits": [], "checkpoints": {}}
        commits = load_commits_index(run_dir)
        checkpoints: dict[str, list[dict[str, Any]]] = {}
        models_dir = run_dir / "models"
        if models_dir.exists():
            for mdir in sorted(models_dir.iterdir()):
                cp_file = mdir / "checkpoints.json"
                if cp_file.exists():
                    try:
                        data = json.loads(cp_file.read_text(encoding="utf-8"))
                        checkpoints[data.get("model_name", mdir.name)] = data.get("checkpoints", [])
                    except Exception:
                        continue
        return {"run_id": run_dir.name, "commits": commits, "checkpoints": checkpoints}

    def _to_media_url(self, file_path: str | Path) -> str:
        out_root = self._output_root().resolve()
        data_root = self._data_root().resolve()
        p = Path(file_path).resolve()
        for base_tag, root in (("out", out_root), ("data", data_root)):
            try:
                rel = p.relative_to(root)
                return f"/api/media/{base_tag}/{urllib.parse.quote(rel.as_posix())}"
            except ValueError:
                continue

        # Rebase foreign-machine / container paths onto local output_dir or data_dir
        norm = str(file_path).replace("\\", "/")
        if "ocr_benchmark_outputs/" in norm:
            suffix = norm.split("ocr_benchmark_outputs/", 1)[1].lstrip("/")
            cand = (out_root / suffix).resolve()
            try:
                rel = cand.relative_to(out_root)
                if cand.exists():
                    return f"/api/media/out/{urllib.parse.quote(rel.as_posix())}"
            except ValueError:
                pass
        if "diff_images/" in norm:
            run_dir = self._resolve_run_dir(None)
            if run_dir is not None:
                suffix = norm.split("diff_images/", 1)[1].lstrip("/")
                cand = (run_dir / "diff_images" / suffix).resolve()
                try:
                    rel = cand.relative_to(out_root)
                    if cand.exists():
                        return f"/api/media/out/{urllib.parse.quote(rel.as_posix())}"
                except ValueError:
                    pass
        if "ocr_benchmark_data/" in norm:
            suffix = norm.split("ocr_benchmark_data/", 1)[1].lstrip("/")
            cand = (data_root / suffix).resolve()
            try:
                rel = cand.relative_to(data_root)
                if cand.exists():
                    return f"/api/media/data/{urllib.parse.quote(rel.as_posix())}"
            except ValueError:
                pass
        return ""

    def resolve_media_path(self, media_subpath: str) -> Path | None:
        clean = urllib.parse.unquote(media_subpath).lstrip("/")
        parts = Path(clean).parts
        if len(parts) < 2:
            return None
        base_tag = parts[0]
        rel = Path(*parts[1:])
        root = self._output_root().resolve() if base_tag == "out" else (
            self._data_root().resolve() if base_tag == "data" else None
        )
        if root is None:
            return None
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate if candidate.exists() and candidate.is_file() else None

    def get_pages(self, run_id: str | None = None, model_name: str | None = None, page_filter: str = "all") -> dict[str, Any]:
        run_dir = self._resolve_run_dir(run_id)
        if not run_dir:
            return {"run_id": None, "model_name": model_name, "pages": []}
        target_model = model_name or next(iter(self.models.keys()), "")
        pred_file = run_dir / "models" / sanitize_slug(target_model) / "predictions.jsonl"
        if not pred_file.exists():
            return {"run_id": run_dir.name, "model_name": target_model, "pages": []}

        pages: list[dict[str, Any]] = []
        for line in pred_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = rec.get("metrics", {})
            pages.append(
                {
                    "sample_index": rec.get("sample_index", 0),
                    "doc_id": rec.get("doc_id", ""),
                    "config_name": rec.get("config_name", ""),
                    "cer": m.get("cer", 0.0),
                    "char_accuracy_pct": m.get("char_accuracy_pct", 0.0),
                    "word_f1": m.get("word_f1", 1.0),
                    "thai_wer": m.get("thai_wer", 0.0),
                    "deletions": m.get("deletions", 0),
                    "true_deletions": m.get("true_deletions", m.get("deletions", 0)),
                    "relocated_chars": m.get("relocated_chars", 0),
                    "substitutions": m.get("substitutions", 0),
                    "insertions": m.get("insertions", 0),
                    "teds": m.get("teds"),
                    "gt_edited": bool(rec.get("gt_edited", False)),
                    "latency_ms": m.get("latency_ms", 0.0),
                    "diff_image_url": self._to_media_url(rec.get("diff_image_path", "")) if rec.get("diff_image_path") else "",
                    "annotated_image_url": self._to_media_url(rec.get("annotated_image_path", "")) if rec.get("annotated_image_path") else "",
                    "source_image_url": self._to_media_url(rec.get("image_path", "")) if rec.get("image_path") else "",
                }
            )

        if page_filter == "worst_10":
            pages = sorted(pages, key=lambda p: (p["cer"], p["true_deletions"] + p["substitutions"]), reverse=True)[:10]
        else:
            pages.sort(key=lambda p: p["sample_index"])

        return {"run_id": run_dir.name, "model_name": target_model, "pages": pages}

    def get_page_diff(self, doc_id: str, run_id: str | None = None, model_name: str | None = None) -> dict[str, Any] | None:
        run_dir = self._resolve_run_dir(run_id)
        if not run_dir:
            return None
        target_model = model_name or next(iter(self.models.keys()), "")
        safe_model = sanitize_slug(target_model)
        pred_file = run_dir / "models" / safe_model / "predictions.jsonl"
        if not pred_file.exists():
            return None
        for line in pred_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("doc_id") == doc_id:
                gt_norm = normalize_thai_ocr_text(rec.get("ground_truth", ""), strip_markup=True)
                if rec.get("table_order_mode"):
                    pred_norm = rec.get("pred_norm") or flatten_document_for_eval(rec.get("prediction", ""), gt_norm=gt_norm)[0]
                else:
                    pred_norm, _ = flatten_document_for_eval(rec.get("prediction", ""), gt_norm=gt_norm)
                _, _, _, _, opcodes = char_edit_distance_and_opcodes(gt_norm, pred_norm)
                spans = build_diff_spans(gt_norm, pred_norm, opcodes)

                annotated_path_str = rec.get("annotated_image_path", "")
                src_img = _resolve_portable_image_path(str(rec.get("image_path", "")), self.bench_config) if rec.get("image_path") else None
                if (not annotated_path_str or not Path(annotated_path_str).exists()) and src_img is not None:
                    if src_img.exists():
                        stem = f"{int(rec.get('sample_index', 0)):03d}__{sanitize_slug(rec.get('config_name', ''))}__{sanitize_slug(doc_id)}"
                        gen_path = run_dir / "diff_images" / safe_model / "annotated_pages" / f"{stem}.png"
                        ann_boxes = build_annotated_boxes(
                            source_image_path=src_img,
                            gt_norm=gt_norm,
                            pred_norm=pred_norm,
                            spans=spans,
                            pred_boxes=rec.get("pred_boxes"),
                            true_deletions=int(rec.get("metrics", {}).get("true_deletions", rec.get("metrics", {}).get("deletions", 0))),
                        )
                        save_annotated_document_png(gen_path, src_img, ann_boxes)
                        annotated_path_str = str(gen_path)

                return {
                    "run_id": run_dir.name,
                    "model_name": target_model,
                    "doc_id": doc_id,
                    "config_name": rec.get("config_name", ""),
                    "metrics": rec.get("metrics", {}),
                    "ground_truth": rec.get("ground_truth", ""),
                    "ground_truth_original": rec.get("ground_truth_original", ""),
                    "ground_truth_table": rec.get("ground_truth_table", ""),
                    "gt_edited": bool(rec.get("gt_edited", False)),
                    "prediction": rec.get("prediction", ""),
                    "gt_norm": gt_norm,
                    "pred_norm": pred_norm,
                    "spans": spans,
                    "diff_image_url": self._to_media_url(rec.get("diff_image_path", "")) if rec.get("diff_image_path") else "",
                    "annotated_image_url": self._to_media_url(annotated_path_str) if annotated_path_str else "",
                    "source_image_url": self._to_media_url(src_img) if src_img is not None else "",
                }
        return None

    def start_run(self, body: dict[str, Any] | None = None) -> dict[str, Any]:
        req = body or {}
        with self._lock:
            if self._is_running:
                return {"started": False, "reason": "Benchmark is already running", "run_id": self._active_run_id}

            selected_names = req.get("models") or list(self.models.keys())
            selected_specs = [self.models[n] for n in selected_names if n in self.models]
            if not selected_specs:
                return {"started": False, "reason": "No valid models selected"}

            sample_size = req.get("sample_size")
            limit = int(sample_size) if sample_size else None
            backend_override = req.get("backend_override", self.default_backend)
            resume_run_id = req.get("resume_run_id") or None
            speed_mode = str(req.get("speed_mode") or "latency")
            throughput_pages = int(req["throughput_pages"]) if req.get("throughput_pages") else None
            run_id = resume_run_id or generate_run_id()

            cfg_copy = OCRBenchmarkConfig(**vars(self.bench_config))
            if "auto_git_commit" in req:
                cfg_copy.auto_git_commit = bool(req["auto_git_commit"])

            self._pause_event.clear()
            self._is_running = True
            self._last_error = None
            self._active_run_id = run_id
            for name, spec in self.models.items():
                self._model_states[name]["stage"] = "queued" if name in selected_names else "skipped"
                self._model_states[name]["completed_pages"] = 0
                self._model_states[name]["total_pages"] = limit or cfg_copy.sample_size

        def _bg() -> None:
            try:
                asyncio.run(
                    run_ocr_suite(
                        bench_config=cfg_copy,
                        models=selected_specs,
                        run_id=run_id,
                        backend_override=backend_override,
                        use_docker=self.use_docker,
                        limit=limit,
                        hf_token=self.hf_token,
                        pause_event=self._pause_event,
                        on_progress=self._on_progress,
                        isolate_local_models=(backend_override != "mock"),
                        speed_mode=speed_mode,
                        throughput_pages=throughput_pages,
                    )
                )
            except Exception as exc:
                import traceback

                traceback.print_exc()
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    for st in self._model_states.values():
                        if st.get("stage") in {"pulling", "loading_container", "warmup", "running", "rendering_diffs", "committing"}:
                            st["stage"] = "failed"
            finally:
                with self._lock:
                    self._is_running = False

        self._worker_thread = threading.Thread(target=_bg, name="ocr-bench-runner", daemon=True)
        self._worker_thread.start()
        return {"started": True, "run_id": run_id}

    def pause_run(self) -> dict[str, Any]:
        self._pause_event.set()
        return {"paused_requested": True, "active_run_id": self._active_run_id}

    def resume_run(self, body: dict[str, Any] | None = None) -> dict[str, Any]:
        req = dict(body or {})
        req.setdefault("resume_run_id", self._active_run_id or self._latest_run_id())
        return self.start_run(req)

    def re_evaluate(self, body: dict[str, Any] | None = None) -> dict[str, Any]:
        req = body or {}
        target_run_id = req.get("run_id") or self._active_run_id or self._latest_run_id()
        with self._lock:
            if self._is_running:
                return {"started": False, "reason": "Benchmark or re-evaluation is already running", "run_id": self._active_run_id}
            if not target_run_id:
                return {"started": False, "reason": "No run_id available to re-evaluate"}
            self._is_running = True
            self._last_error = None
            self._active_run_id = str(target_run_id)
            model_names = req.get("models")

        def _bg_reeval() -> None:
            try:
                re_evaluate_run(
                    bench_config=self.bench_config,
                    run_id=str(target_run_id),
                    model_names=model_names,
                    configured_models=self.models,
                    save_diffs=self.bench_config.save_diff_images,
                    on_progress=self._on_progress,
                )
            except Exception as exc:
                import traceback

                traceback.print_exc()
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
            finally:
                with self._lock:
                    self._is_running = False

        self._worker_thread = threading.Thread(target=_bg_reeval, name="ocr-bench-reeval", daemon=True)
        self._worker_thread.start()
        return {"started": True, "run_id": str(target_run_id)}

    def update_ground_truth(self, doc_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        req = body or {}
        resolved_doc_id = str(doc_id or req.get("doc_id") or "").strip()
        if not resolved_doc_id:
            raise ValueError("Missing doc_id")
        with self._lock:
            if self._is_running:
                raise RuntimeError("Cannot edit ground truth while a benchmark run is active; pause or wait first.")
            target_run_id = str(req.get("run_id") or self._active_run_id or self._latest_run_id() or "")
        if not target_run_id:
            raise FileNotFoundError("No benchmark run available.")
        new_gt = str(req.get("ground_truth", ""))
        new_gt_tbl = req.get("ground_truth_table")
        summary = update_page_ground_truth(
            bench_config=self.bench_config,
            doc_id=resolved_doc_id,
            new_ground_truth=new_gt,
            run_id=target_run_id,
            new_ground_truth_table=(str(new_gt_tbl) if new_gt_tbl is not None else None),
            configured_models=self.models,
            save_diffs=self.bench_config.save_diff_images,
            apply_all_runs=bool(req.get("apply_all_runs", True)),
        )
        model_name = req.get("model")
        updated_diff = self.get_page_diff(doc_id=resolved_doc_id, run_id=target_run_id, model_name=model_name)
        return {"ok": True, **summary, "diff": updated_diff}

    def get_preflight(self) -> dict[str, Any]:
        return run_preflight_checks(
            bench_config=self.bench_config,
            models=list(self.models.values()),
            use_docker=self.use_docker,
            hf_token=self.hf_token,
        )


def _index_html_bytes() -> bytes:
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists():
        return b"<h1>OCR Benchmark UI missing static/index.html</h1>"
    return index_path.read_bytes()


def _extract_token(headers: Any, query_token: str | None = None) -> str | None:
    if headers is not None:
        tok = headers.get("X-UI-Token") or headers.get("x-ui-token")
        if tok:
            return str(tok)
        auth = headers.get("Authorization") or headers.get("authorization") or ""
        if str(auth).lower().startswith("bearer "):
            return str(auth)[7:].strip()
    return query_token


def create_fastapi_app(controller: BenchmarkUIController) -> Any:
    """Create FastAPI application when `fastapi` is available."""
    if FastAPI is Any:
        raise RuntimeError("FastAPI is not installed; install fastapi and uvicorn or use stdlib HTTP server.")

    app = FastAPI(title="Thai OCR Benchmark Dashboard")

    def _require_auth(request: Request, token: str | None = None) -> None:
        provided = _extract_token(request.headers, query_token=token)
        if not controller.verify_token(provided):
            raise HTTPException(status_code=401, detail="Invalid or missing OCR_UI_TOKEN")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_index_html_bytes().decode("utf-8"))

    @app.get("/api/auth-check")
    def auth_check() -> dict[str, Any]:
        return {"auth_required": bool(controller.ui_token)}

    @app.get("/api/status")
    def status(request: Request) -> dict[str, Any]:
        _require_auth(request)
        return controller.get_status()

    @app.get("/api/preflight")
    def preflight(request: Request) -> dict[str, Any]:
        _require_auth(request)
        return controller.get_preflight()

    @app.get("/api/runs")
    def runs(request: Request) -> dict[str, Any]:
        _require_auth(request)
        return {"runs": controller.list_runs()}

    @app.get("/api/leaderboard")
    def leaderboard(request: Request, run_id: str | None = None) -> dict[str, Any]:
        _require_auth(request)
        return controller.get_leaderboard(run_id=run_id)

    @app.get("/api/commits")
    def commits(request: Request, run_id: str | None = None) -> dict[str, Any]:
        _require_auth(request)
        return controller.get_commits(run_id=run_id)

    @app.get("/api/pages")
    def pages(request: Request, run_id: str | None = None, model: str | None = None, filter: str = "all") -> dict[str, Any]:
        _require_auth(request)
        return controller.get_pages(run_id=run_id, model_name=model, page_filter=filter)

    @app.get("/api/page-diff")
    def page_diff_query(request: Request, doc_id: str, run_id: str | None = None, model: str | None = None) -> dict[str, Any]:
        _require_auth(request)
        data = controller.get_page_diff(doc_id=doc_id, run_id=run_id, model_name=model)
        if data is None:
            raise HTTPException(status_code=404, detail="Page diff not found")
        return data

    @app.get("/api/pages/{doc_id:path}/diff")
    def page_diff(request: Request, doc_id: str, run_id: str | None = None, model: str | None = None) -> dict[str, Any]:
        _require_auth(request)
        data = controller.get_page_diff(doc_id=doc_id, run_id=run_id, model_name=model)
        if data is None:
            raise HTTPException(status_code=404, detail="Page diff not found")
        return data

    @app.get("/api/media/{media_path:path}")
    def media(request: Request, media_path: str, token: str | None = None) -> FileResponse:
        _require_auth(request, token=token)
        resolved = controller.resolve_media_path(media_path)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Media file not found")
        return FileResponse(resolved)

    @app.post("/api/control/start")
    def control_start(request: Request, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        _require_auth(request)
        return controller.start_run(payload)

    @app.post("/api/control/pause")
    def control_pause(request: Request) -> dict[str, Any]:
        _require_auth(request)
        return controller.pause_run()

    @app.post("/api/control/resume")
    def control_resume(request: Request, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        _require_auth(request)
        return controller.resume_run(payload)

    @app.post("/api/control/re-evaluate")
    def control_re_evaluate(request: Request, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        _require_auth(request)
        return controller.re_evaluate(payload)

    def _handle_gt_update(doc_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return controller.update_ground_truth(doc_id=doc_id, body=payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/api/ground-truth")
    async def update_gt_body(request: Request) -> dict[str, Any]:
        _require_auth(request)
        raw = await request.body()
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
        return _handle_gt_update(str(payload.get("doc_id", "")), payload)

    @app.post("/api/pages/{doc_id:path}/ground-truth")
    async def update_page_gt(request: Request, doc_id: str) -> dict[str, Any]:
        _require_auth(request)
        raw = await request.body()
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
        return _handle_gt_update(doc_id, payload)

    return app


def create_stdlib_http_server(
    controller: BenchmarkUIController,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a pure-Python ThreadingHTTPServer fallback serving all Web UI endpoints."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def _send_json(self, payload: Any, code: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _require_auth(self, query_token: str | None = None) -> bool:
            provided = _extract_token(self.headers, query_token=query_token)
            if controller.verify_token(provided):
                return True
            self._send_json({"detail": "Invalid or missing OCR_UI_TOKEN"}, HTTPStatus.UNAUTHORIZED)
            return False

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            path = parsed.path

            if path == "/":
                body = _index_html_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/auth-check":
                self._send_json({"auth_required": bool(controller.ui_token)})
                return

            query_tok = (qs.get("token") or [None])[0]
            if not self._require_auth(query_token=query_tok if path.startswith("/api/media/") else None):
                return

            run_id = (qs.get("run_id") or [None])[0]
            model = (qs.get("model") or [None])[0]

            if path == "/api/status":
                self._send_json(controller.get_status())
                return
            if path == "/api/preflight":
                self._send_json(controller.get_preflight())
                return
            if path == "/api/runs":
                self._send_json({"runs": controller.list_runs()})
                return
            if path == "/api/leaderboard":
                self._send_json(controller.get_leaderboard(run_id=run_id))
                return
            if path == "/api/commits":
                self._send_json(controller.get_commits(run_id=run_id))
                return
            if path == "/api/pages":
                page_filter = (qs.get("filter") or ["all"])[0]
                self._send_json(controller.get_pages(run_id=run_id, model_name=model, page_filter=page_filter))
                return
            if path == "/api/page-diff":
                doc_id = urllib.parse.unquote((qs.get("doc_id") or [""])[0])
                data = controller.get_page_diff(doc_id=doc_id, run_id=run_id, model_name=model)
                if data is None:
                    self._send_json({"detail": "Page diff not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
                return
            if path.startswith("/api/pages/") and path.endswith("/diff"):
                doc_id = urllib.parse.unquote(path[len("/api/pages/") : -len("/diff")])
                data = controller.get_page_diff(doc_id=doc_id, run_id=run_id, model_name=model)
                if data is None:
                    self._send_json({"detail": "Page diff not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
                return
            if path.startswith("/api/media/"):
                media_sub = path[len("/api/media/") :]
                resolved = controller.resolve_media_path(media_sub)
                if resolved is None:
                    self._send_json({"detail": "Media file not found"}, HTTPStatus.NOT_FOUND)
                    return
                mime, _ = mimetypes.guess_type(str(resolved))
                data = resolved.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json({"detail": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not self._require_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError:
                body = {}

            if parsed.path == "/api/control/start":
                self._send_json(controller.start_run(body))
                return
            if parsed.path == "/api/control/pause":
                self._send_json(controller.pause_run())
                return
            if parsed.path == "/api/control/resume":
                self._send_json(controller.resume_run(body))
                return
            if parsed.path == "/api/control/re-evaluate":
                self._send_json(controller.re_evaluate(body))
                return
            if parsed.path == "/api/ground-truth":
                try:
                    self._send_json(controller.update_ground_truth(doc_id=str(body.get("doc_id", "")), body=body))
                except ValueError as exc:
                    self._send_json({"detail": str(exc)}, HTTPStatus.BAD_REQUEST)
                except FileNotFoundError as exc:
                    self._send_json({"detail": str(exc)}, HTTPStatus.NOT_FOUND)
                except RuntimeError as exc:
                    self._send_json({"detail": str(exc)}, HTTPStatus.CONFLICT)
                except Exception as exc:
                    self._send_json({"detail": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            if parsed.path.startswith("/api/pages/") and parsed.path.endswith("/ground-truth"):
                doc_id = urllib.parse.unquote(parsed.path[len("/api/pages/") : -len("/ground-truth")])
                try:
                    self._send_json(controller.update_ground_truth(doc_id=doc_id, body=body))
                except ValueError as exc:
                    self._send_json({"detail": str(exc)}, HTTPStatus.BAD_REQUEST)
                except FileNotFoundError as exc:
                    self._send_json({"detail": str(exc)}, HTTPStatus.NOT_FOUND)
                except RuntimeError as exc:
                    self._send_json({"detail": str(exc)}, HTTPStatus.CONFLICT)
                except Exception as exc:
                    self._send_json({"detail": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json({"detail": "Not found"}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), _Handler)


def serve_ui(
    controller: BenchmarkUIController,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    """Start the Web UI server using uvicorn/FastAPI if installed, else ThreadingHTTPServer."""
    try:
        import uvicorn  # type: ignore

        app = create_fastapi_app(controller)
        print(f"[Web UI] Serving FastAPI dashboard at http://{host}:{port}")
        uvicorn.run(app, host=host, port=port, log_level="warning")
        return
    except ImportError:
        pass

    server = create_stdlib_http_server(controller, host=host, port=port)
    print(f"[Web UI] Serving stdlib HTTP dashboard at http://{host}:{port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()
