"""End-to-end Ephemeral OCR Benchmark Runner (Pull -> Warmup -> Run -> Diff PNGs -> Commit -> Purge)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from llm_benchmark.monitor import SystemMonitor, diagnose_bottleneck, summarize_system_samples
from ocr_benchmark.checkpoint import CheckpointManager, record_model_commit
from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec
from ocr_benchmark.dataset import OCRSample, prepare_benchmark_dataset
from ocr_benchmark.engines import create_ocr_engine
from ocr_benchmark.lifecycle import DockerModelOrchestrator, pull_model_weights, purge_model_weights
from ocr_benchmark.metrics import PageEvalMetrics, aggregate_model_metrics, evaluate_page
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
) -> tuple[dict[str, Any] | None, bool]:
    """Execute one model's full lifecycle; returns (result_payload, paused_early)."""

    def _emit(stage: str, **extra: Any) -> None:
        if on_progress is not None:
            on_progress({"model_name": spec.name, "stage": stage, "run_id": run_id, **extra})

    cp_mgr = CheckpointManager(run_dir, spec)
    existing_by_doc = cp_mgr.load_completed_records()
    total_pages = len(samples)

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
        pending_samples = [s for s in samples if s.doc_id not in records_by_doc]
        if bench_config.warmup_pages > 0 and pending_samples:
            _emit("warmup", completed_pages=len(records_by_doc), total_pages=total_pages)
            for ws in samples[: bench_config.warmup_pages]:
                await engine.predict_page(
                    Path(ws.image_path),
                    spec,
                    timeout_s=bench_config.request_timeout_s,
                    ground_truth_hint=ws.ground_truth,
                )

        # 4. Run evaluation pages with SystemMonitor & Checkpoint every N pages
        _emit("running", completed_pages=len(records_by_doc), total_pages=total_pages)
        monitor.start()
        inf_start_t = time.perf_counter()
        semaphore = asyncio.Semaphore(spec.concurrency)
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
                    timeout_s=bench_config.request_timeout_s,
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
                )
                record = {
                    "sample_index": sample.sample_index,
                    "doc_id": sample.doc_id,
                    "config_name": sample.config_name,
                    "image_path": sample.image_path,
                    "ground_truth": sample.ground_truth,
                    "prediction": pred.text,
                    "gt_norm": gt_norm,
                    "pred_norm": pred_norm,
                    "metrics": asdict(page_m),
                    "diff_image_path": "",
                    "diff_html_path": "",
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                }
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
        page_metrics_list = [PageEvalMetrics(**r["metrics"]) for r in ordered_records]

        # Compute pre-purge aggregate so we know exact model_p95_ms for diff card headers
        pre_agg = aggregate_model_metrics(
            pages=page_metrics_list,
            total_inference_s=total_inference_s,
            pull_time_s=pull_res.pull_time_s,
            load_ready_time_s=load_ready_time_s,
            model_disk_gb=pull_res.disk_gb,
            purged_freed_gb=0.0,
            weights_purged=False,
        )

        # 5. Render character-highlighted PNG & HTML diff images into mkdir diff_images/<model>/
        safe_model = sanitize_slug(spec.name)
        all_pages_dir = run_dir / "diff_images" / safe_model / "all_pages"
        worst_dir = run_dir / "diff_images" / safe_model / "worst_10"
        if bench_config.save_diff_images:
            _emit("rendering_diffs", completed_pages=len(ordered_records), total_pages=total_pages)
            for rec in ordered_records:
                pm = PageEvalMetrics(**rec["metrics"])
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
                )
                rec["diff_image_path"] = str(art["png_path"])
                rec["diff_html_path"] = str(art["html_path"])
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
        cp_mgr.telemetry_path.write_text(
            json.dumps({"system": asdict(sys_summary), "bottleneck": asdict(bottleneck)}, ensure_ascii=False, indent=2),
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
    )
    _emit(
        "purged" if purged_ok else "completed",
        completed_pages=len(ordered_records),
        total_pages=total_pages,
        metrics=asdict(final_agg),
        commit=commit_entry,
    )
    return payload, paused_early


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
    (run_dir / "sample_manifest_100.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Preserve previously completed models when resuming an existing run_id
    lb_file = run_dir / "leaderboard.json"
    existing_results_by_name: dict[str, dict[str, Any]] = {}
    if lb_file.exists():
        try:
            old_lb = json.loads(lb_file.read_text(encoding="utf-8"))
            for item in old_lb.get("models", []):
                existing_results_by_name[item["model"]["name"]] = item
        except Exception:
            pass

    failed_models: dict[str, str] = {}
    for spec in models:
        if pause_event is not None and pause_event.is_set():
            break
        prev = existing_results_by_name.get(spec.name)
        if prev and int(prev.get("metrics", {}).get("succeeded_pages", 0)) >= len(samples):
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
