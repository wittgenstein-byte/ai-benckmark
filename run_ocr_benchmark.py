"""CLI entrypoint for the 9-model Thai Government OCR Accuracy & Speed Benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec, load_ocr_config
from ocr_benchmark.dataset import prepare_benchmark_dataset
from ocr_benchmark.preflight import run_preflight_checks
from ocr_benchmark.runner import re_evaluate_run, run_ocr_suite
from ocr_benchmark.ui.server import BenchmarkUIController, serve_ui


def _configure_utf8_console() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Thai Government Document OCR Accuracy & Speed Benchmark (DGX Spark / Ephemeral Pull-Run-Purge).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ocr_models.yaml",
        help="Path to OCR models YAML/JSON config (default: configs/ocr_models.yaml).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Specific model profile name(s) from --config to run sequentially.",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run all 9 configured models sequentially.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Number of stratified human_verified pages to evaluate (default from config: 100).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Alias for --sample-size (useful for quick smoke tests, e.g. --limit 10).",
    )
    parser.add_argument(
        "--backend",
        choices=["real", "mock"],
        default="real",
        help="Use 'mock' for dry-runs without GPUs/datasets, or 'real' (default).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Existing run_id to resume from saved checkpoints.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory (default from config: ./ocr_benchmark_outputs).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override cache/dataset directory (default from config: ./ocr_benchmark_data).",
    )
    parser.add_argument(
        "--auto-git-commit",
        action="store_true",
        help="Create a git commit of summary files after each completed model.",
    )
    parser.add_argument(
        "--no-purge",
        action="store_true",
        help="Keep pulled model weights in ephemeral_cache instead of deleting after each model.",
    )
    parser.add_argument(
        "--no-docker",
        action="store_true",
        help="Do not spawn/stop vLLM Docker containers (connect directly to configured base_url).",
    )
    parser.add_argument(
        "--prepare-dataset-only",
        action="store_true",
        help="Fetch and cache the stratified human_verified sample manifest and images, then exit.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run non-destructive environment, vLLM CUDA, local OCR engine, memory, disk, and HF repo checks.",
    )
    parser.add_argument(
        "--re-evaluate",
        action="store_true",
        help="Re-evaluate saved predictions.jsonl with Two-Track metrics and re-render annotated document diffs without re-running OCR inference.",
    )
    parser.add_argument(
        "--serve-ui",
        action="store_true",
        help="Launch the Web UI dashboard on --host:--port (default 127.0.0.1:8080).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web UI bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="Web UI port (default: 8080).")
    return parser.parse_args(argv)


def _select_models(args: argparse.Namespace, models: dict[str, OCRModelSpec]) -> list[OCRModelSpec]:
    if args.models:
        selected: list[OCRModelSpec] = []
        for name in args.models:
            if name not in models:
                raise KeyError(f"Model '{name}' not found. Available: {', '.join(models.keys())}")
            selected.append(models[name])
        return selected
    if args.all_models:
        return list(models.values())
    first_key = next(iter(models))
    return [models[first_key]]


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    args = _parse_args(argv)

    bench_cfg, models = load_ocr_config(args.config)
    if args.output_dir:
        bench_cfg.output_dir = args.output_dir
    if args.data_dir:
        bench_cfg.data_dir = args.data_dir
    if args.sample_size is not None:
        bench_cfg.sample_size = max(1, args.sample_size)
    if args.auto_git_commit:
        bench_cfg.auto_git_commit = True
    if args.no_purge:
        bench_cfg.purge_weights_after_model = False

    effective_limit = args.limit if args.limit is not None else bench_cfg.sample_size
    backend_override = "mock" if args.backend == "mock" else None
    hf_token = os.environ.get("HF_TOKEN") or None

    if args.preflight:
        preflight_models = _select_models(args, models) if (args.models or args.all_models) else list(models.values())
        report = run_preflight_checks(
            bench_config=bench_cfg,
            models=preflight_models,
            use_docker=not args.no_docker,
            hf_token=hf_token,
        )
        sys_info = report["system"]
        print(
            f"[Preflight] RAM Available: {sys_info['avail_ram_gb']} GB | "
            f"Free Disk: {sys_info['free_disk_gb']} GB | Ephemeral Cache: {sys_info['ephemeral_cache_gb']} GB"
        )
        print(f"[Preflight] vLLM Docker CUDA: {'OK' if report['vllm_docker'].get('ok') else 'FAIL'} — {report['vllm_docker'].get('detail')}")
        for item in report["models"]:
            status = "PASS" if item["ok"] else "FAIL"
            notes_txt = f" ({'; '.join(item['notes'])})" if item.get("notes") else ""
            print(
                f"  - [{status}] {item['name']} ({item['container_group']}): "
                f"engine={item['engine_detail']} | repo={item['hf_repo_id'] or 'local'} [{item['repo_detail']}]{notes_txt}"
            )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 2

    if args.prepare_dataset_only:
        samples, manifest = prepare_benchmark_dataset(
            config=bench_cfg,
            hf_token=hf_token,
            synthetic_fallback=(backend_override == "mock"),
            limit=effective_limit,
        )
        print(
            f"[Dataset] Cached {len(samples)} human_verified pages "
            f"(from {manifest.get('total_human_verified_found', '?')} total) -> {bench_cfg.data_dir}"
        )
        return 0

    if args.re_evaluate:
        target_names = [m.name for m in _select_models(args, models)] if (args.models or args.all_models) else None
        summary = re_evaluate_run(
            bench_config=bench_cfg,
            run_id=args.run_id,
            model_names=target_names,
            configured_models=models,
            save_diffs=bench_cfg.save_diff_images,
        )
        print(f"\n=== OCR Two-Track Re-Evaluation Complete: {summary['run_id']} ({summary['sample_size']} pages) ===")
        for item in summary["results"]:
            m = item["metrics"]
            teds_s = f"{m['avg_teds'] * 100:5.1f}%" if m.get("avg_teds") is not None else "  N/A "
            render_pct = m.get("table_render_pct")
            render_s = f"{render_pct:.1f}%" if render_pct is not None else "-"
            print(
                f"  - {item['model']['name']:24s} | Acc: {m['char_accuracy_pct']:6.2f}% | "
                f"CER: {m['micro_cer'] * 100:5.2f}% | WordF1: {float(m.get('micro_word_f1', 0.0)) * 100:5.2f}% | "
                f"TEDS: {teds_s} | Render%: {render_s} | p95: {m['latency_p95_ms']:7.1f} ms"
            )
        print(f"Report: {summary['written'].get('report_md')}")
        return 0

    if args.serve_ui:
        controller = BenchmarkUIController(
            bench_config=bench_cfg,
            models=models,
            default_backend=backend_override,
            use_docker=not args.no_docker,
            hf_token=hf_token,
            initial_run_id=args.run_id,
        )
        if args.all_models or args.models:
            selected = _select_models(args, models)
            controller.start_run(
                {
                    "models": [m.name for m in selected],
                    "sample_size": effective_limit,
                    "backend_override": backend_override,
                    "auto_git_commit": bench_cfg.auto_git_commit,
                    "resume_run_id": args.run_id,
                }
            )
        serve_ui(controller, host=args.host, port=args.port)
        return 0

    selected = _select_models(args, models)
    summary = asyncio.run(
        run_ocr_suite(
            bench_config=bench_cfg,
            models=selected,
            run_id=args.run_id,
            backend_override=backend_override,
            use_docker=not args.no_docker,
            limit=effective_limit,
            hf_token=hf_token,
        )
    )

    print(f"\n=== OCR Benchmark Complete: {summary['run_id']} ({summary['sample_size']} pages) ===")
    for item in summary["results"]:
        m = item["metrics"]
        render_pct = m.get("table_render_pct")
        render_s = f"{render_pct:.1f}%" if render_pct is not None else "-"
        print(
            f"  - {item['model']['name']:24s} | Acc: {m['char_accuracy_pct']:6.2f}% | "
            f"CER: {m['micro_cer'] * 100:5.2f}% | Render%: {render_s} | p95: {m['latency_p95_ms']:7.1f} ms | "
            f"Pages/day: {m['pages_per_day']:9,.0f} | Purged: {m['weights_purged']}"
        )
    print(f"Report: {summary['written'].get('report_md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
