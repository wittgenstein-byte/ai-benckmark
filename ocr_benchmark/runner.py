"""End-to-end Ephemeral OCR Benchmark Runner (Pull -> Warmup -> Run -> Diff PNGs -> Commit -> Purge)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from llm_benchmark.monitor import BottleneckDiagnosis, SystemMonitor, SystemSummary, diagnose_bottleneck, summarize_system_samples
from ocr_benchmark.checkpoint import CheckpointManager, record_model_commit
from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec, normalize_instance_tag
from ocr_benchmark.dataset import (
    OCRSample,
    compute_manifest_fingerprint,
    extract_ground_truth_table,
    load_gt_overrides,
    prepare_benchmark_dataset,
    save_gt_override,
)
from ocr_benchmark.engines import _extract_typhoon_text_and_boxes, create_ocr_engine
from ocr_benchmark.hardware import HardwareInfo, detect_hardware_info
from ocr_benchmark.lifecycle import DockerModelOrchestrator, pull_model_weights, purge_model_weights
from ocr_benchmark.metrics import ModelAggregateMetrics, PageEvalMetrics, aggregate_model_metrics, evaluate_page, percentile_95
from ocr_benchmark.postprocessors import is_model_table_capable, reprocess_saved_record
from ocr_benchmark.report import build_model_result_payload, save_leaderboard_and_report
from ocr_benchmark.visualizer import populate_worst_k_images, render_page_diff_artifacts, sanitize_slug

ProgressCallback = Callable[[dict[str, Any]], None]


def generate_run_id() -> str:
    return datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")


async def run_single_model(
    spec: OCRModelSpec,
    samples: list[OCRSample],
    bench_config: OCRBenchmarkConfig,
    run_dir: Path,
    run_id: str,
    backend_override: str | None = None,
    use_docker: bool = True,
    hf_token: str | None = None,
    pause_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
    hw_info: HardwareInfo | None = None,
    ignore_mem_guard: bool = False,
    speed_mode: str = "configured",
    throughput_pages: int | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Execute one model's full lifecycle; returns (result_payload, paused_early)."""

    def _emit(stage: str, **extra: Any) -> None:
        if on_progress is not None:
            on_progress({"model_name": spec.name, "stage": stage, "run_id": run_id, **extra})

    hw = hw_info or detect_hardware_info()
    cp_mgr = CheckpointManager(run_dir, spec)
    existing_by_doc = cp_mgr.load_completed_records()
    if not existing_by_doc and cp_mgr.predictions_path.exists():
        cp_mgr.predictions_path.unlink()
    total_pages = len(samples)

    if backend_override != "mock" and not ignore_mem_guard:
        min_bf16 = spec.engine_options.get("min_free_mem_gb_for_bf16")
        if min_bf16 is not None and hw.gpu_detected and hw.gpu_mem_total_gb > 0:
            try:
                threshold_gb = float(min_bf16)
            except (TypeError, ValueError):
                threshold_gb = 0.0
            if threshold_gb > 0 and hw.gpu_mem_free_gb < threshold_gb:
                raise RuntimeError(
                    f"Insufficient free memory for '{spec.name}': {hw.gpu_mem_free_gb:.1f}GB < {threshold_gb:.1f}GB "
                    f"required ({hw.memory_mode} mode on {hw.gpu_name or 'GPU'}). "
                    "Free memory before running or pass --ignore-mem-guard."
                )

    # 1. Pull weights into ephemeral cache
    _emit("pulling", completed_pages=len(existing_by_doc), total_pages=total_pages)
    pull_res = pull_model_weights(
        spec=spec,
        data_dir=Path(bench_config.data_dir),
        hf_token=hf_token,
        backend_override=backend_override,
    )

    orchestrator = DockerModelOrchestrator(hf_token=hf_token)
    load_ready_time_s = 0.0
    monitor = SystemMonitor(interval_s=bench_config.monitor_interval_s)
    engine = create_ocr_engine(
        spec=spec,
        backend_override=backend_override,
        env_overrides=pull_res.env_overrides,
    )

    paused_early = False
    records_by_doc: dict[str, dict[str, Any]] = dict(existing_by_doc)

    try:
        # 2. Start vLLM container if needed
        if (
            use_docker
            and backend_override != "mock"
            and spec.container_group == "vllm-spark"
            and spec.engine_type in {"vllm_vision", "openthai_md"}
        ):
            _emit("loading_container", completed_pages=len(records_by_doc), total_pages=total_pages)
            load_ready_time_s = await asyncio.to_thread(
                orchestrator.start_vllm_for_model,
                spec,
                pull_res.cache_dir,
            )

        # 3. Warmup (excluded from metrics & timing)
        effective_timeout_s = (
            float(spec.request_timeout_s)
            if spec.request_timeout_s is not None
            else float(bench_config.request_timeout_s)
        )
        pending_samples = [s for s in samples if s.doc_id not in records_by_doc]
        if bench_config.warmup_pages > 0 and pending_samples:
            _emit("warmup", completed_pages=len(records_by_doc), total_pages=total_pages)
            for ws in samples[: bench_config.warmup_pages]:
                await engine.predict_page(
                    Path(ws.image_path),
                    spec,
                    timeout_s=effective_timeout_s,
                    ground_truth_hint=ws.ground_truth,
                )

        # 4. Run evaluation pages with SystemMonitor & Checkpoint every N pages
        _emit("running", completed_pages=len(records_by_doc), total_pages=total_pages)
        if backend_override != "mock":
            monitor.start()
        inf_start_t = time.perf_counter()
        eval_concurrency = 1 if speed_mode in {"latency", "both"} else max(1, spec.concurrency)
        semaphore = asyncio.Semaphore(eval_concurrency)
        write_lock = asyncio.Lock()
        new_completed_since_cp = 0

        async def _process_one(sample: OCRSample) -> None:
            nonlocal new_completed_since_cp
            if pause_event is not None and pause_event.is_set():
                return
            async with semaphore:
                if pause_event is not None and pause_event.is_set():
                    return
                pred = await engine.predict_page(
                    Path(sample.image_path),
                    spec,
                    timeout_s=effective_timeout_s,
                    ground_truth_hint=sample.ground_truth,
                )
                page_m, gt_norm, pred_norm, _ = evaluate_page(
                    doc_id=sample.doc_id,
                    config_name=sample.config_name,
                    gt_raw=sample.ground_truth,
                    pred_raw=pred.text,
                    latency_ms=pred.latency_ms,
                    ttft_ms=pred.ttft_ms,
                    decode_tps=pred.decode_tps,
                    output_tokens=pred.output_tokens,
                    success=pred.success,
                    error=pred.error,
                    gt_table_raw=sample.ground_truth_table,
                    table_capable=is_model_table_capable(spec),
                    completion_issue=pred.completion_issue,
                )
                record = {
                    "sample_index": sample.sample_index,
                    "doc_id": sample.doc_id,
                    "config_name": sample.config_name,
                    "image_path": sample.image_path,
                    "ground_truth": sample.ground_truth,
                    "ground_truth_table": sample.ground_truth_table,
                    "prediction": pred.text,
                    "pred_boxes": pred.boxes,
                    "gt_norm": gt_norm,
                    "pred_norm": pred_norm,
                    "table_order_mode": page_m.table_order_mode,
                    "metrics": asdict(page_m),
                    "diff_image_path": "",
                    "diff_html_path": "",
                    "annotated_image_path": "",
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                if pred.raw_text is not None:
                    record.update(
                        prediction_raw=pred.raw_text,
                        finish_reason=pred.finish_reason,
                        token_usage=pred.token_usage,
                    )
                async with write_lock:
                    cp_mgr.append_page_record(record)
                    records_by_doc[sample.doc_id] = record
                    new_completed_since_cp += 1
                    completed_now = len(records_by_doc)
                    if new_completed_since_cp >= bench_config.checkpoint_every_n:
                        new_completed_since_cp = 0
                        cp_mgr.save_checkpoint(
                            list(records_by_doc.values()),
                            total_pages=total_pages,
                            elapsed_s=time.perf_counter() - inf_start_t,
                            status="checkpoint",
                        )
                    _emit("running", completed_pages=completed_now, total_pages=total_pages)

        tasks = [asyncio.create_task(_process_one(s)) for s in pending_samples]
        if tasks:
            await asyncio.gather(*tasks)

        total_inference_s = time.perf_counter() - inf_start_t
        if not pending_samples and records_by_doc:
            total_inference_s = max(
                total_inference_s,
                sum(float(r["metrics"]["latency_ms"]) for r in records_by_doc.values()) / 1000.0,
            )
        sys_samples = monitor.stop()
        sys_summary = summarize_system_samples(sys_samples)
        bottleneck = diagnose_bottleneck(sys_summary)

        if pause_event is not None and pause_event.is_set() and len(records_by_doc) < total_pages:
            paused_early = True
            cp_mgr.save_checkpoint(
                list(records_by_doc.values()),
                total_pages=total_pages,
                elapsed_s=total_inference_s,
                status="paused",
            )
            _emit("paused", completed_pages=len(records_by_doc), total_pages=total_pages)
            return None, True

        ordered_records = [records_by_doc[s.doc_id] for s in samples if s.doc_id in records_by_doc]
        page_metrics_list = [PageEvalMetrics.from_dict(r["metrics"]) for r in ordered_records]

        # Compute pre-purge aggregate so we know exact model_p95_ms for diff card headers
        pre_agg = aggregate_model_metrics(
            pages=page_metrics_list,
            total_inference_s=total_inference_s,
            pull_time_s=pull_res.pull_time_s,
            load_ready_time_s=load_ready_time_s,
            model_disk_gb=pull_res.disk_gb,
            purged_freed_gb=0.0,
            weights_purged=False,
            table_capable=is_model_table_capable(spec),
        )

        # 5. Render character-highlighted PNG, annotated document overlay & HTML diffs
        safe_model = sanitize_slug(spec.name)
        all_pages_dir = run_dir / "diff_images" / safe_model / "all_pages"
        worst_dir = run_dir / "diff_images" / safe_model / "worst_10"
        if bench_config.save_diff_images:
            _emit("rendering_diffs", completed_pages=len(ordered_records), total_pages=total_pages)
            for rec in ordered_records:
                pm = PageEvalMetrics.from_dict(rec["metrics"])
                art = render_page_diff_artifacts(
                    run_dir=run_dir,
                    model_name=spec.name,
                    sample_index=int(rec["sample_index"]),
                    source_image_path=Path(rec["image_path"]),
                    page_metrics=pm,
                    gt_raw=rec["ground_truth"],
                    pred_raw=rec["prediction"],
                    gt_norm=rec.get("gt_norm"),
                    pred_norm=rec.get("pred_norm"),
                    model_p95_ms=pre_agg.latency_p95_ms,
                    pred_boxes=rec.get("pred_boxes"),
                )
                rec["diff_image_path"] = str(art["png_path"])
                rec["diff_html_path"] = str(art["html_path"])
                rec["annotated_image_path"] = str(art["annotated_path"])
            # Rewrite predictions.jsonl with populated diff paths
            cp_mgr.predictions_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_records) + "\n",
                encoding="utf-8",
            )
            populate_worst_k_images(
                run_dir=run_dir,
                model_name=spec.name,
                records=ordered_records,
                k=bench_config.worst_k_images,
            )

        # Final checkpoint for this model
        cp_mgr.save_checkpoint(
            ordered_records,
            total_pages=total_pages,
            elapsed_s=total_inference_s,
            status="completed",
        )

        # Optional separate System Throughput phase (reuses loaded model/container before purge)
        throughput_stats: dict[str, Any] | None = None
        if speed_mode == "both":
            tp_conc = max(1, spec.concurrency)
            tp_limit = throughput_pages if throughput_pages is not None else min(len(samples), 20)
            tp_samples = samples[: max(1, min(len(samples), tp_limit))]
            _emit("throughput_bench", completed_pages=0, total_pages=len(tp_samples))
            tp_sem = asyncio.Semaphore(tp_conc)
            tp_latencies: list[float] = []
            tp_ok_count = 0
            tp_lock = asyncio.Lock()

            async def _tp_one(sample: OCRSample) -> None:
                nonlocal tp_ok_count
                if pause_event is not None and pause_event.is_set():
                    return
                async with tp_sem:
                    pred = await engine.predict_page(
                        Path(sample.image_path),
                        spec,
                        timeout_s=effective_timeout_s,
                        ground_truth_hint=sample.ground_truth,
                    )
                    async with tp_lock:
                        if pred.success:
                            tp_ok_count += 1
                            if pred.completion_issue is None:
                                tp_latencies.append(pred.latency_ms)

            tp_start_t = time.perf_counter()
            await asyncio.gather(*[asyncio.create_task(_tp_one(s)) for s in tp_samples])
            tp_wall_s = max(time.perf_counter() - tp_start_t, 1e-6)
            tp_pps = tp_ok_count / tp_wall_s
            throughput_stats = {
                "concurrency": tp_conc,
                "pages": tp_ok_count,
                "wall_s": round(tp_wall_s, 3),
                "pages_per_sec": round(tp_pps, 4),
                "pages_per_min": round(tp_pps * 60.0, 2),
                "pages_per_day": round(tp_pps * 86400.0, 1),
                "latency_p95_ms": round(percentile_95(tp_latencies), 2) if tp_latencies else None,
            }
        elif speed_mode == "throughput":
            succ_cnt = sum(1 for pm in page_metrics_list if pm.success)
            tp_latencies = [pm.latency_ms for pm in page_metrics_list if pm.success and pm.completion_issue is None]
            wall_s = max(total_inference_s, 1e-6)
            pps = succ_cnt / wall_s
            throughput_stats = {
                "concurrency": eval_concurrency,
                "pages": succ_cnt,
                "wall_s": round(wall_s, 3),
                "pages_per_sec": round(pps, 4),
                "pages_per_min": round(pps * 60.0, 2),
                "pages_per_day": round(pps * 86400.0, 1),
                "latency_p95_ms": round(percentile_95(tp_latencies), 2) if tp_latencies else None,
            }

        cp_mgr.telemetry_path.write_text(
            json.dumps(
                {
                    "hardware": asdict(hw),
                    "speed_mode": speed_mode,
                    "effective_concurrency": eval_concurrency,
                    "throughput_benchmark": throughput_stats,
                    "system": asdict(sys_summary),
                    "bottleneck": asdict(bottleneck),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    finally:
        await engine.close()
        monitor.stop()
        if (
            use_docker
            and backend_override != "mock"
            and spec.container_group == "vllm-spark"
            and spec.engine_type in {"vllm_vision", "openthai_md"}
        ):
            orchestrator.stop_container()

    # 6. Purge ephemeral weights to reclaim disk space
    freed_gb = 0.0
    purged_ok = False
    if bench_config.purge_weights_after_model and spec.purge_after_run:
        freed_gb, purged_ok = purge_model_weights(pull_res.cache_dir)

    final_agg = aggregate_model_metrics(
        pages=page_metrics_list,
        total_inference_s=total_inference_s,
        pull_time_s=pull_res.pull_time_s,
        load_ready_time_s=load_ready_time_s,
        model_disk_gb=pull_res.disk_gb,
        purged_freed_gb=freed_gb,
        weights_purged=purged_ok,
        speed_mode=speed_mode,
        effective_concurrency=eval_concurrency,
        throughput_stats=throughput_stats,
        table_capable=is_model_table_capable(spec),
    )

    _emit("committing", completed_pages=len(ordered_records), total_pages=total_pages)
    commit_entry = record_model_commit(
        run_dir=run_dir,
        run_id=run_id,
        spec=spec,
        agg=final_agg,
        auto_git_commit=bench_config.auto_git_commit,
    )

    payload = build_model_result_payload(
        spec=spec,
        agg=final_agg,
        sys_summary=sys_summary,
        bottleneck=bottleneck,
        commit_entry=commit_entry,
        diff_images_dir=all_pages_dir,
        worst_10_dir=worst_dir,
        hardware=asdict(hw),
    )
    _emit(
        "purged" if purged_ok else "completed",
        completed_pages=len(ordered_records),
        total_pages=total_pages,
        metrics=asdict(final_agg),
        commit=commit_entry,
    )
    return payload, paused_early


def _run_single_model_in_subprocess(
    spec: OCRModelSpec,
    samples: list[OCRSample],
    bench_config: OCRBenchmarkConfig,
    run_id: str,
    backend_override: str | None,
    use_docker: bool,
    hf_token: str | None,
    ignore_mem_guard: bool,
    on_progress: ProgressCallback | None,
    speed_mode: str = "configured",
    throughput_pages: int | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Execute one local-pipeline model in an isolated child process so 100% RAM/VRAM is freed on exit."""
    entry_script = Path(__file__).resolve().parent.parent / "run_ocr_benchmark.py"
    with tempfile.TemporaryDirectory() as tmp:
        job_path = Path(tmp) / "worker_job.json"
        job_payload = {
            "bench_config": asdict(bench_config),
            "spec": asdict(spec),
            "run_id": run_id,
            "limit": len(samples),
            "backend_override": backend_override,
            "use_docker": use_docker,
            "ignore_mem_guard": ignore_mem_guard,
            "speed_mode": speed_mode,
            "throughput_pages": throughput_pages,
        }
        job_path.write_text(json.dumps(job_payload, ensure_ascii=False), encoding="utf-8")
        child_env = dict(os.environ)
        if hf_token:
            child_env["HF_TOKEN"] = hf_token

        proc = subprocess.Popen(
            [sys.executable, str(entry_script), "--_worker-single-model", str(job_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
        )
        result_tuple: tuple[dict[str, Any] | None, bool] = (None, False)
        tail_lines: list[str] = []
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line.startswith("__OCR_PROGRESS__:"):
                if on_progress is not None:
                    try:
                        on_progress(json.loads(line[len("__OCR_PROGRESS__:") :]))
                    except Exception:
                        pass
            elif line.startswith("__OCR_RESULT__:"):
                parsed = json.loads(line[len("__OCR_RESULT__:") :])
                result_tuple = (parsed.get("payload"), bool(parsed.get("paused", False)))
            else:
                print(line)
                tail_lines.append(line)
                if len(tail_lines) > 30:
                    tail_lines.pop(0)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"Isolated worker for '{spec.name}' exited with code {rc}: " + " | ".join(tail_lines[-5:])
            )
        return result_tuple


async def run_ocr_suite(
    bench_config: OCRBenchmarkConfig,
    models: list[OCRModelSpec],
    run_id: str | None = None,
    backend_override: str | None = None,
    use_docker: bool = True,
    limit: int | None = None,
    hf_token: str | None = None,
    pause_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
    isolate_local_models: bool = False,
    ignore_mem_guard: bool = False,
    speed_mode: str = "configured",
    throughput_pages: int | None = None,
) -> dict[str, Any]:
    """Run selected OCR/VLM models sequentially with ephemeral pull/run/commit/purge."""
    active_run_id = run_id or generate_run_id()
    run_dir = Path(bench_config.output_dir) / active_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    token = hf_token or os.environ.get("HF_TOKEN") or None
    synthetic = backend_override == "mock"
    samples, manifest = prepare_benchmark_dataset(
        config=bench_config,
        hf_token=token,
        synthetic_fallback=synthetic,
        limit=limit,
    )
    manifest = {**manifest, "sample_size": len(samples), "samples": [asdict(sample) for sample in samples]}
    manifest_path = run_dir / "sample_manifest_100.json"
    leaderboard_path = run_dir / "leaderboard.json"
    settings_path = run_dir / "run_settings.json"
    existing_results_by_name: dict[str, dict[str, Any]] = {}
    if leaderboard_path.exists():
        saved = json.loads(leaderboard_path.read_text(encoding="utf-8"))
        existing_results_by_name = {item["model"]["name"]: item for item in saved.get("models", [])}

    settings = {"speed_mode": speed_mode, "backend": backend_override or "real"}
    if speed_mode == "both":
        limit_pages = throughput_pages if throughput_pages is not None else 20
        settings["throughput_pages"] = max(1, min(len(samples), limit_pages))

    prediction_paths = list(run_dir.glob("models/*/predictions.jsonl"))
    if manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if compute_manifest_fingerprint(old_manifest) != compute_manifest_fingerprint(manifest):
            raise ValueError(f"Run '{active_run_id}' uses a different sample manifest. Use a new --run-id.")
    elif prediction_paths or existing_results_by_name:
        raise ValueError(f"Run '{active_run_id}' has predictions without a sample manifest. Use a new --run-id.")

    if settings_path.exists():
        old_settings = json.loads(settings_path.read_text(encoding="utf-8"))
        if old_settings != settings:
            raise ValueError(f"Run '{active_run_id}' uses different benchmark settings. Use a new --run-id.")
    else:
        if existing_results_by_name and any(
            item["metrics"].get("speed_mode", "configured") != speed_mode
            for item in existing_results_by_name.values()
        ):
            raise ValueError(f"Run '{active_run_id}' uses a different speed mode. Use a new --run-id.")
        if prediction_paths:
            completed_slugs = {sanitize_slug(name) for name in existing_results_by_name}
            if any(path.parent.name not in completed_slugs for path in prediction_paths):
                raise ValueError(f"Run '{active_run_id}' has checkpoints with unknown benchmark settings. Use a new --run-id.")
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    failed_models: dict[str, str] = {}
    for spec in models:
        if pause_event is not None and pause_event.is_set():
            break
        prev = existing_results_by_name.get(spec.name)
        if prev and int(prev.get("metrics", {}).get("succeeded_pages", 0)) == len(samples):
            if on_progress is not None:
                on_progress(
                    {
                        "model_name": spec.name,
                        "stage": "purged" if prev["metrics"].get("weights_purged") else "completed",
                        "run_id": active_run_id,
                        "completed_pages": len(samples),
                        "total_pages": len(samples),
                        "metrics": prev["metrics"],
                    }
                )
            continue

        try:
            if isolate_local_models and backend_override != "mock" and spec.container_group != "vllm-spark":
                result_payload, paused = await asyncio.to_thread(
                    _run_single_model_in_subprocess,
                    spec,
                    samples,
                    bench_config,
                    active_run_id,
                    backend_override,
                    use_docker,
                    token,
                    ignore_mem_guard,
                    on_progress,
                    speed_mode,
                    throughput_pages,
                )
            else:
                result_payload, paused = await run_single_model(
                    spec=spec,
                    samples=samples,
                    bench_config=bench_config,
                    run_dir=run_dir,
                    run_id=active_run_id,
                    backend_override=backend_override,
                    use_docker=use_docker,
                    hf_token=token,
                    pause_event=pause_event,
                    on_progress=on_progress,
                    ignore_mem_guard=ignore_mem_guard,
                    speed_mode=speed_mode,
                    throughput_pages=throughput_pages,
                )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[ERROR] Model '{spec.name}' failed: {err_msg}", file=sys.stderr)
            traceback.print_exc()
            if bench_config.purge_weights_after_model and spec.purge_after_run:
                purge_model_weights(
                    Path(bench_config.data_dir) / "ephemeral_cache" / sanitize_slug(spec.name)
                )
            failed_models[spec.name] = err_msg
            if on_progress is not None:
                on_progress(
                    {
                        "model_name": spec.name,
                        "stage": "failed",
                        "run_id": active_run_id,
                        "error": err_msg,
                    }
                )
            continue

        if result_payload is not None:
            existing_results_by_name[spec.name] = result_payload
            save_leaderboard_and_report(
                run_dir=run_dir,
                run_id=active_run_id,
                bench_config=bench_config,
                manifest=manifest,
                model_results=list(existing_results_by_name.values()),
            )
        if paused:
            break

    final_results = list(existing_results_by_name.values())
    written = save_leaderboard_and_report(
        run_dir=run_dir,
        run_id=active_run_id,
        bench_config=bench_config,
        manifest=manifest,
        model_results=final_results,
    )
    return {
        "run_id": active_run_id,
        "run_dir": str(run_dir),
        "sample_size": len(samples),
        "models_completed": len(final_results),
        "failed_models": failed_models,
        "written": {k: str(v) for k, v in written.items()},
        "results": final_results,
    }


def _resolve_portable_image_path(raw_path: str, bench_config: OCRBenchmarkConfig) -> Path:
    """Resolve image path across Docker (`/workspace/...`) and host (`./...`) environments."""
    p = Path(raw_path)
    if not raw_path or p.exists():
        return p
    norm = raw_path.replace("\\", "/")
    if "ocr_benchmark_data/" in norm:
        suffix = norm.split("ocr_benchmark_data/", 1)[1]
        cand = Path(bench_config.data_dir) / suffix
        if cand.exists():
            return cand
    return p


def _resolve_latest_run_dir(output_dir: Path, run_id: str | None) -> Path:
    if run_id:
        candidate = output_dir / Path(run_id).name
        if not candidate.exists():
            raise FileNotFoundError(f"Run directory not found: {candidate}")
        return candidate
    dirs = sorted([p for p in output_dir.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)
    if not dirs:
        raise FileNotFoundError(f"No benchmark runs found under {output_dir}")
    return dirs[0]


def _normalize_saved_typhoon_record(rec: dict[str, Any], model_name: str) -> None:
    """Re-run Typhoon JSON extraction & 0..1000 bbox scaling on saved predictions."""
    if "typhoon" not in model_name.lower():
        return
    pred_raw = str(rec.get("prediction", ""))
    cleaned_pred, salvaged_boxes = _extract_typhoon_text_and_boxes(pred_raw)
    if cleaned_pred != pred_raw:
        rec.setdefault("prediction_raw", pred_raw)
        rec["prediction"] = cleaned_pred
    if salvaged_boxes:
        rec["pred_boxes"] = salvaged_boxes
        return
    boxes = rec.get("pred_boxes")
    if isinstance(boxes, list) and boxes:
        max_c = 0.0
        for b in boxes:
            if not isinstance(b, dict):
                continue
            for v in (b.get("bbox") or [])[:4]:
                try:
                    max_c = max(max_c, abs(float(v)))
                except (TypeError, ValueError):
                    pass
            for pt in (b.get("polygon") or [])[:4]:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    try:
                        max_c = max(max_c, abs(float(pt[0])), abs(float(pt[1])))
                    except (TypeError, ValueError):
                        pass
        if 1.05 < max_c <= 1005.0:
            for b in boxes:
                if isinstance(b, dict) and b.get("coord_mode", "auto") == "auto":
                    b["coord_mode"] = "norm_1000"


def _aggregate_saved_predictions(
    pages: list[PageEvalMetrics],
    previous: dict[str, Any],
    table_capable: bool = True,
) -> ModelAggregateMetrics:
    """Recompute scores while preserving the original speed measurements."""
    throughput_fields = ("concurrency", "pages", "wall_s", "pages_per_sec",
                         "pages_per_min", "pages_per_day", "latency_p95_ms")
    return aggregate_model_metrics(
        pages=pages,
        total_inference_s=float(previous.get("total_inference_s")
                                or max(1e-3, sum(page.latency_ms for page in pages) / 1000.0)),
        pull_time_s=float(previous.get("pull_time_s", 0.0)),
        load_ready_time_s=float(previous.get("load_ready_time_s", 0.0)),
        model_disk_gb=float(previous.get("model_disk_gb", 0.0)),
        purged_freed_gb=float(previous.get("purged_freed_gb", 0.0)),
        weights_purged=bool(previous.get("weights_purged", False)),
        speed_mode=previous.get("speed_mode", "configured"),
        effective_concurrency=previous.get("effective_concurrency", 1),
        throughput_stats={key: previous.get(f"throughput_{key}") for key in throughput_fields},
        table_capable=table_capable,
    )


def re_evaluate_run(
    bench_config: OCRBenchmarkConfig,
    run_id: str | None = None,
    model_names: list[str] | None = None,
    configured_models: dict[str, OCRModelSpec] | None = None,
    save_diffs: bool = True,
    on_progress: ProgressCallback | None = None,
    instance_tag: str | None = None,
) -> dict[str, Any]:
    """Re-evaluate saved `predictions.jsonl` using Two-Track metrics and re-render annotated diffs."""
    output_root = Path(bench_config.output_dir)
    run_dir = _resolve_latest_run_dir(output_root, run_id)
    active_run_id = run_dir.name

    gt_overrides = load_gt_overrides(bench_config.data_dir)

    manifest_path = run_dir / "sample_manifest_100.json"
    manifest: dict[str, Any] = {}
    manifest_changed = False
    gt_table_by_doc: dict[str, str] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for s in manifest.get("samples", []):
            d_id = str(s.get("doc_id", ""))
            if d_id and d_id in gt_overrides:
                ov = gt_overrides[d_id]
                if isinstance(ov.get("ground_truth"), str) and ov["ground_truth"].strip():
                    meta = dict(s.get("metadata") or {})
                    meta.setdefault("ground_truth_original", str(s.get("ground_truth", "")))
                    meta["gt_edited"] = True
                    s["metadata"] = meta
                    s["ground_truth"] = ov["ground_truth"]
                    s["ground_truth_table"] = str(ov.get("ground_truth_table") or "")
                    manifest_changed = True
            if s.get("doc_id") and s.get("ground_truth_table"):
                gt_table_by_doc[str(s["doc_id"])] = str(s["ground_truth_table"])

    lb_path = run_dir / "leaderboard.json"
    existing_by_name: dict[str, dict[str, Any]] = {}
    if lb_path.exists():
        try:
            old_lb = json.loads(lb_path.read_text(encoding="utf-8"))
            for item in old_lb.get("models", []):
                m_name = str(item.get("model", {}).get("name", ""))
                if m_name:
                    existing_by_name[m_name] = item
        except Exception:
            pass

    models_root = run_dir / "models"
    if not models_root.exists():
        raise FileNotFoundError(f"No models directory found in {run_dir}")

    target_names = set(model_names or ())
    target_tag = normalize_instance_tag(instance_tag) if instance_tag else None
    if instance_tag and not target_tag:
        raise ValueError(f"Invalid instance tag: {instance_tag!r}")
    updated_models: list[str] = []

    for model_dir in sorted(models_root.iterdir(), key=lambda p: p.name):
        if not model_dir.is_dir():
            continue
        pred_file = model_dir / "predictions.jsonl"
        if not pred_file.exists():
            continue

        # Deduplicate records by doc_id while preserving sample order
        by_doc: dict[str, dict[str, Any]] = {}
        for line in pred_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc_id = str(rec.get("doc_id", ""))
            if doc_id:
                by_doc[doc_id] = rec
        if not by_doc:
            continue

        ordered_records = sorted(by_doc.values(), key=lambda r: int(r.get("sample_index", 0)))

        # Resolve model name & OCRModelSpec
        model_name = model_dir.name
        old_payload = existing_by_name.get(model_name)
        if old_payload is None:
            for k, v in existing_by_name.items():
                if sanitize_slug(k) == model_dir.name:
                    model_name = k
                    old_payload = v
                    break
        if configured_models and model_name not in configured_models:
            for k in configured_models:
                if sanitize_slug(k) == model_dir.name:
                    model_name = k
                    break

        if old_payload and isinstance(old_payload.get("model"), dict):
            spec = OCRModelSpec.from_dict(old_payload["model"])
            if configured_models and model_name in configured_models:
                cfg_opts = configured_models[model_name].engine_options
                for opt_k in ("postprocess_profile", "table_capable"):
                    if opt_k in cfg_opts and opt_k not in spec.engine_options:
                        spec.engine_options[opt_k] = cfg_opts[opt_k]
        elif configured_models and model_name in configured_models:
            spec = configured_models[model_name]
        else:
            spec = OCRModelSpec(name=model_name, display_name=model_name, engine_type="unknown")

        if target_tag and target_tag != spec.instance_tag:
            continue
        if target_names and target_names.isdisjoint({spec.name, spec.base_model_name}):
            continue

        model_table_capable = is_model_table_capable(spec)
        total_pages = len(ordered_records)
        print(f"[Re-eval] Processing {spec.name} ({total_pages} pages)...", flush=True)
        if on_progress is not None:
            on_progress({"model_name": spec.name, "stage": "re_evaluating", "run_id": active_run_id, "completed_pages": 0, "total_pages": total_pages})

        re_eval_pages: list[PageEvalMetrics] = []
        opcodes_by_doc: dict[str, list[Any]] = {}
        for idx, rec in enumerate(ordered_records, 1):
            old_pm = PageEvalMetrics.from_dict(rec.get("metrics", {}))
            d_id = str(rec.get("doc_id", ""))
            if d_id in gt_overrides:
                ov = gt_overrides[d_id]
                if isinstance(ov.get("ground_truth"), str) and ov["ground_truth"].strip():
                    rec.setdefault("ground_truth_original", str(rec.get("ground_truth", "")))
                    rec["gt_edited"] = True
                    rec["ground_truth"] = ov["ground_truth"]
                    rec["ground_truth_table"] = str(ov.get("ground_truth_table") or "")
            if old_pm.success:
                reprocess_saved_record(rec, spec)
            gt_raw = str(rec.get("ground_truth", ""))
            pred_raw = str(rec.get("prediction", ""))
            gt_tbl = str(rec.get("ground_truth_table") or gt_table_by_doc.get(d_id, ""))
            pm, gt_norm, pred_norm, opcodes = evaluate_page(
                doc_id=str(rec.get("doc_id", "")),
                config_name=str(rec.get("config_name", "")),
                gt_raw=gt_raw,
                pred_raw=pred_raw,
                latency_ms=old_pm.latency_ms,
                ttft_ms=old_pm.ttft_ms,
                decode_tps=old_pm.decode_tps,
                output_tokens=old_pm.output_tokens,
                success=old_pm.success,
                error=old_pm.error,
                completion_issue=old_pm.completion_issue,
                gt_table_raw=gt_tbl,
                table_capable=model_table_capable,
            )
            rec["gt_norm"] = gt_norm
            rec["pred_norm"] = pred_norm
            rec["table_order_mode"] = pm.table_order_mode
            if gt_tbl:
                rec["ground_truth_table"] = gt_tbl
            rec["metrics"] = asdict(pm)
            re_eval_pages.append(pm)
            opcodes_by_doc[pm.doc_id] = opcodes
            if idx % 20 == 0 or idx == total_pages:
                print(f"[Re-eval]   {spec.name}: evaluated {idx}/{total_pages} pages", flush=True)

        agg = _aggregate_saved_predictions(
            re_eval_pages,
            (old_payload or {}).get("metrics", {}),
            table_capable=model_table_capable,
        )

        safe_model = sanitize_slug(spec.name)
        all_pages_dir = run_dir / "diff_images" / safe_model / "all_pages"
        worst_dir = run_dir / "diff_images" / safe_model / "worst_10"
        if save_diffs:
            for idx, rec in enumerate(ordered_records, 1):
                pm = PageEvalMetrics.from_dict(rec["metrics"])
                art = render_page_diff_artifacts(
                    run_dir=run_dir,
                    model_name=spec.name,
                    sample_index=int(rec.get("sample_index", idx - 1)),
                    source_image_path=_resolve_portable_image_path(str(rec.get("image_path", "")), bench_config),
                    page_metrics=pm,
                    gt_raw=str(rec.get("ground_truth", "")),
                    pred_raw=str(rec.get("prediction", "")),
                    gt_norm=rec.get("gt_norm"),
                    pred_norm=rec.get("pred_norm"),
                    opcodes=opcodes_by_doc.get(pm.doc_id),
                    model_p95_ms=agg.latency_p95_ms,
                    pred_boxes=rec.get("pred_boxes"),
                )
                rec["diff_image_path"] = str(art["png_path"])
                rec["diff_html_path"] = str(art["html_path"])
                rec["annotated_image_path"] = str(art["annotated_path"])
                if idx % 20 == 0 or idx == total_pages:
                    print(f"[Re-eval]   {spec.name}: rendered {idx}/{total_pages} diff/overlay images", flush=True)
                if on_progress is not None and (idx % 10 == 0 or idx == total_pages):
                    on_progress({"model_name": spec.name, "stage": "rendering_diffs", "run_id": active_run_id, "completed_pages": idx, "total_pages": total_pages})
            populate_worst_k_images(
                run_dir=run_dir,
                model_name=spec.name,
                records=ordered_records,
                k=bench_config.worst_k_images,
            )

        pred_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_records) + "\n",
            encoding="utf-8",
        )

        # Preserve or synthesize system/bottleneck/commit metadata
        sys_dict = (old_payload or {}).get("system") or {}
        if sys_dict:
            sys_summary = SystemSummary(**{k: v for k, v in sys_dict.items() if k in SystemSummary.__dataclass_fields__})
        else:
            sys_summary = summarize_system_samples([])
        b_dict = (old_payload or {}).get("bottleneck") or {}
        if b_dict:
            bottleneck = BottleneckDiagnosis(**{k: v for k, v in b_dict.items() if k in BottleneckDiagnosis.__dataclass_fields__})
        else:
            bottleneck = diagnose_bottleneck(sys_summary)

        commit_entry = dict((old_payload or {}).get("commit") or {})
        if not commit_entry:
            commit_entry = record_model_commit(run_dir=run_dir, run_id=active_run_id, spec=spec, agg=agg, auto_git_commit=False)
        else:
            commit_entry.update(
                {
                    "micro_cer": round(agg.micro_cer, 6),
                    "char_accuracy_pct": round(agg.char_accuracy_pct, 2),
                    "micro_word_f1": round(agg.micro_word_f1, 6),
                    "micro_thai_wer": round(agg.micro_thai_wer, 6),
                    "avg_teds": round(agg.avg_teds, 6) if agg.avg_teds is not None else None,
                }
            )

        existing_by_name[spec.name] = build_model_result_payload(
            spec=spec,
            agg=agg,
            sys_summary=sys_summary,
            bottleneck=bottleneck,
            commit_entry=commit_entry,
            diff_images_dir=all_pages_dir,
            worst_10_dir=worst_dir,
            hardware=(old_payload or {}).get("hardware"),
        )
        updated_models.append(spec.name)
        if on_progress is not None:
            on_progress(
                {
                    "model_name": spec.name,
                    "stage": "purged" if agg.weights_purged else "completed",
                    "run_id": active_run_id,
                    "completed_pages": total_pages,
                    "total_pages": total_pages,
                    "metrics": asdict(agg),
                }
            )

    if not updated_models:
        requested = ", ".join(sorted(target_names)) if target_names else "any model"
        suffix = f" with instance tag {target_tag!r}" if target_tag else ""
        raise ValueError(f"Run '{active_run_id}' has no saved predictions for {requested}{suffix}.")
    if manifest_changed:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if not manifest:
        sample_count = max((int(m["metrics"]["evaluated_pages"]) for m in existing_by_name.values()), default=0)
        manifest = {
            "dataset_id": bench_config.dataset_id,
            "total_human_verified_found": sample_count,
            "sample_size": sample_count,
        }

    final_results = list(existing_by_name.values())
    written = save_leaderboard_and_report(
        run_dir=run_dir,
        run_id=active_run_id,
        bench_config=bench_config,
        manifest=manifest,
        model_results=final_results,
    )
    return {
        "run_id": active_run_id,
        "run_dir": str(run_dir),
        "sample_size": int(manifest.get("sample_size", 0)),
        "models_re_evaluated": updated_models,
        "models_completed": len(final_results),
        "written": {k: str(v) for k, v in written.items()},
        "results": final_results,
    }


def _patch_manifest_gt(manifest_path: Path, doc_id: str, new_gt: str, new_gt_tbl: str) -> tuple[dict[str, Any], str | None]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    orig_gt: str | None = None
    changed = False
    for sample in manifest.get("samples", []):
        if str(sample.get("doc_id", "")) == doc_id:
            meta = dict(sample.get("metadata") or {})
            meta.setdefault("ground_truth_original", str(sample.get("ground_truth", "")))
            meta["gt_edited"] = True
            orig_gt = str(meta["ground_truth_original"])
            sample["metadata"] = meta
            sample["ground_truth"] = new_gt
            sample["ground_truth_table"] = new_gt_tbl
            changed = True
    if changed:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest, orig_gt


def _update_gt_in_single_run_dir(
    run_dir: Path,
    bench_config: OCRBenchmarkConfig,
    doc_id: str,
    new_ground_truth: str,
    gt_tbl: str,
    configured_models: dict[str, OCRModelSpec] | None,
    save_diffs: bool,
) -> tuple[list[str], str | None]:
    """Update one `doc_id` across all models in a single `run_dir`, regenerating diffs & reports."""
    active_run_id = run_dir.name
    manifest_path = run_dir / "sample_manifest_100.json"
    manifest: dict[str, Any] = {}
    original_gt: str | None = None
    if manifest_path.exists():
        manifest, m_orig = _patch_manifest_gt(manifest_path, doc_id, new_ground_truth, gt_tbl)
        if m_orig is not None:
            original_gt = m_orig

    lb_path = run_dir / "leaderboard.json"
    existing_by_name: dict[str, dict[str, Any]] = {}
    if lb_path.exists():
        try:
            old_lb = json.loads(lb_path.read_text(encoding="utf-8"))
            for item in old_lb.get("models", []):
                m_name = str(item.get("model", {}).get("name", ""))
                if m_name:
                    existing_by_name[m_name] = item
        except Exception:
            pass

    models_root = run_dir / "models"
    updated_models: list[str] = []
    if models_root.exists():
        for model_dir in sorted(models_root.iterdir(), key=lambda p: p.name):
            if not model_dir.is_dir():
                continue
            pred_file = model_dir / "predictions.jsonl"
            if not pred_file.exists():
                continue

            by_doc: dict[str, dict[str, Any]] = {}
            for line in pred_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                d_id = str(rec.get("doc_id", ""))
                if d_id:
                    by_doc[d_id] = rec
            if doc_id not in by_doc:
                continue

            ordered_records = sorted(by_doc.values(), key=lambda r: int(r.get("sample_index", 0)))
            target_rec = by_doc[doc_id]

            orig_gt_rec = str(target_rec.get("ground_truth_original") or target_rec.get("ground_truth", ""))
            if original_gt is None:
                original_gt = orig_gt_rec
            target_rec["ground_truth_original"] = orig_gt_rec
            target_rec["gt_edited"] = True
            target_rec["ground_truth"] = new_ground_truth
            target_rec["ground_truth_table"] = gt_tbl

            model_name = model_dir.name
            old_payload = existing_by_name.get(model_name)
            if old_payload is None:
                for k, v in existing_by_name.items():
                    if sanitize_slug(k) == model_dir.name:
                        model_name = k
                        old_payload = v
                        break
            if configured_models and model_name not in configured_models:
                for k in configured_models:
                    if sanitize_slug(k) == model_dir.name:
                        model_name = k
                        break

            if configured_models and model_name in configured_models:
                spec = configured_models[model_name]
            elif old_payload and isinstance(old_payload.get("model"), dict):
                spec = OCRModelSpec.from_dict(old_payload["model"])
            else:
                spec = OCRModelSpec(name=model_name, display_name=model_name, engine_type="unknown")

            model_table_capable = is_model_table_capable(spec)
            old_pm = PageEvalMetrics.from_dict(target_rec.get("metrics", {}))
            if old_pm.success:
                reprocess_saved_record(target_rec, spec)
            pm, gt_norm, pred_norm, opcodes = evaluate_page(
                doc_id=doc_id,
                config_name=str(target_rec.get("config_name", "")),
                gt_raw=new_ground_truth,
                pred_raw=str(target_rec.get("prediction", "")),
                latency_ms=old_pm.latency_ms,
                ttft_ms=old_pm.ttft_ms,
                decode_tps=old_pm.decode_tps,
                output_tokens=old_pm.output_tokens,
                success=old_pm.success,
                error=old_pm.error,
                completion_issue=old_pm.completion_issue,
                gt_table_raw=gt_tbl,
                table_capable=model_table_capable,
            )
            target_rec["gt_norm"] = gt_norm
            target_rec["pred_norm"] = pred_norm
            target_rec["table_order_mode"] = pm.table_order_mode
            target_rec["metrics"] = asdict(pm)

            all_pages_pm = [PageEvalMetrics.from_dict(r.get("metrics", {})) for r in ordered_records]
            agg = _aggregate_saved_predictions(
                all_pages_pm,
                (old_payload or {}).get("metrics", {}),
                table_capable=model_table_capable,
            )

            safe_model = sanitize_slug(spec.name)
            all_pages_dir = run_dir / "diff_images" / safe_model / "all_pages"
            worst_dir = run_dir / "diff_images" / safe_model / "worst_10"
            if save_diffs:
                src_img = _resolve_portable_image_path(str(target_rec.get("image_path", "")), bench_config)
                art = render_page_diff_artifacts(
                    run_dir=run_dir,
                    model_name=spec.name,
                    sample_index=int(target_rec.get("sample_index", 0)),
                    source_image_path=src_img,
                    page_metrics=pm,
                    gt_raw=new_ground_truth,
                    pred_raw=str(target_rec.get("prediction", "")),
                    gt_norm=gt_norm,
                    pred_norm=pred_norm,
                    opcodes=opcodes,
                    model_p95_ms=agg.latency_p95_ms,
                    pred_boxes=target_rec.get("pred_boxes"),
                )
                target_rec["diff_image_path"] = str(art["png_path"])
                target_rec["diff_html_path"] = str(art["html_path"])
                target_rec["annotated_image_path"] = str(art["annotated_path"])
                populate_worst_k_images(
                    run_dir=run_dir,
                    model_name=spec.name,
                    records=ordered_records,
                    k=bench_config.worst_k_images,
                )

            pred_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_records) + "\n",
                encoding="utf-8",
            )

            sys_dict = (old_payload or {}).get("system") or {}
            sys_summary = (
                SystemSummary(**{k: v for k, v in sys_dict.items() if k in SystemSummary.__dataclass_fields__})
                if sys_dict
                else summarize_system_samples([])
            )
            b_dict = (old_payload or {}).get("bottleneck") or {}
            bottleneck = (
                BottleneckDiagnosis(**{k: v for k, v in b_dict.items() if k in BottleneckDiagnosis.__dataclass_fields__})
                if b_dict
                else diagnose_bottleneck(sys_summary)
            )
            commit_entry = dict((old_payload or {}).get("commit") or {})
            if not commit_entry:
                commit_entry = record_model_commit(run_dir=run_dir, run_id=active_run_id, spec=spec, agg=agg, auto_git_commit=False)
            else:
                commit_entry.update(
                    {
                        "micro_cer": round(agg.micro_cer, 6),
                        "char_accuracy_pct": round(agg.char_accuracy_pct, 2),
                        "micro_word_f1": round(agg.micro_word_f1, 6),
                        "micro_thai_wer": round(agg.micro_thai_wer, 6),
                        "avg_teds": round(agg.avg_teds, 6) if agg.avg_teds is not None else None,
                    }
                )

            result = build_model_result_payload(
                spec=spec,
                agg=agg,
                sys_summary=sys_summary,
                bottleneck=bottleneck,
                commit_entry=commit_entry,
                diff_images_dir=all_pages_dir,
                worst_10_dir=worst_dir,
                hardware=(old_payload or {}).get("hardware"),
            )
            if len(all_pages_pm) > 1:
                previous_metadata = (old_payload or {}).get("evaluation_metadata", {})
                for key in ("pythainlp_version", "rapidfuzz_version"):
                    if previous_metadata.get(key) != result["evaluation_metadata"][key]:
                        result["evaluation_metadata"][key] = None
            existing_by_name[spec.name] = result
            updated_models.append(spec.name)

    if updated_models and existing_by_name:
        if not manifest:
            sample_count = max((int(m["metrics"]["evaluated_pages"]) for m in existing_by_name.values()), default=0)
            manifest = {
                "dataset_id": bench_config.dataset_id,
                "total_human_verified_found": sample_count,
                "sample_size": sample_count,
            }
        save_leaderboard_and_report(
            run_dir=run_dir,
            run_id=active_run_id,
            bench_config=bench_config,
            manifest=manifest,
            model_results=list(existing_by_name.values()),
        )

    return updated_models, original_gt


def update_page_ground_truth(
    bench_config: OCRBenchmarkConfig,
    doc_id: str,
    new_ground_truth: str,
    run_id: str | None = None,
    new_ground_truth_table: str | None = None,
    configured_models: dict[str, OCRModelSpec] | None = None,
    save_diffs: bool = True,
    apply_all_runs: bool = True,
) -> dict[str, Any]:
    """Update Ground Truth for one `doc_id`, persist override, and re-score all models (and sibling runs)."""
    if not new_ground_truth or not new_ground_truth.strip():
        raise ValueError("Ground truth text must not be empty.")

    output_root = Path(bench_config.output_dir)
    run_dir = _resolve_latest_run_dir(output_root, run_id)
    active_run_id = run_dir.name

    gt_tbl = (
        new_ground_truth_table.strip()
        if new_ground_truth_table is not None
        else extract_ground_truth_table({}, new_ground_truth)
    )

    updated_models, original_gt = _update_gt_in_single_run_dir(
        run_dir=run_dir,
        bench_config=bench_config,
        doc_id=doc_id,
        new_ground_truth=new_ground_truth,
        gt_tbl=gt_tbl,
        configured_models=configured_models,
        save_diffs=save_diffs,
    )
    if not updated_models and original_gt is None:
        raise FileNotFoundError(f"doc_id '{doc_id}' not found in run '{active_run_id}'")

    updated_runs: list[str] = [active_run_id] if updated_models else []
    if apply_all_runs and output_root.exists():
        for sibling in sorted(output_root.iterdir(), key=lambda p: p.name, reverse=True):
            if not sibling.is_dir() or sibling.resolve() == run_dir.resolve():
                continue
            try:
                sib_models, sib_orig = _update_gt_in_single_run_dir(
                    run_dir=sibling,
                    bench_config=bench_config,
                    doc_id=doc_id,
                    new_ground_truth=new_ground_truth,
                    gt_tbl=gt_tbl,
                    configured_models=configured_models,
                    save_diffs=save_diffs,
                )
                if sib_models or sib_orig is not None:
                    updated_runs.append(sibling.name)
            except Exception:
                continue

    data_root = Path(bench_config.data_dir)
    if data_root.exists():
        for cached_manifest in data_root.glob("dataset_*/sample_manifest_100.json"):
            try:
                _, c_orig = _patch_manifest_gt(cached_manifest, doc_id, new_ground_truth, gt_tbl)
                if original_gt is None and c_orig is not None:
                    original_gt = c_orig
            except Exception:
                continue

    save_gt_override(
        bench_config.data_dir,
        doc_id=doc_id,
        ground_truth=new_ground_truth,
        ground_truth_table=gt_tbl,
        original_gt=original_gt,
    )

    return {
        "run_id": active_run_id,
        "doc_id": doc_id,
        "models_updated": updated_models,
        "runs_updated": updated_runs,
        "has_gt_table": bool(gt_tbl),
    }
