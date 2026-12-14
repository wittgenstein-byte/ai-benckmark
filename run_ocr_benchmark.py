"""CLI entrypoint for the 9-model Thai Government OCR Accuracy & Speed Benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from ocr_benchmark.config import (
    OCRBenchmarkConfig,
    OCRModelSpec,
    apply_hardware_profile,
    apply_instance_tag,
    load_ocr_config,
)
from ocr_benchmark.dataset import prepare_benchmark_dataset
from ocr_benchmark.hardware import detect_hardware_info, resolve_hardware_profile_name
from ocr_benchmark.merge import export_run_bundle, merge_runs
from ocr_benchmark.preflight import run_preflight_checks
from ocr_benchmark.runner import generate_run_id, re_evaluate_run, run_ocr_suite, run_single_model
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
    parser.add_argument(
        "--hardware-profile",
        type=str,
        default="auto",
        help="Hardware overlay profile: auto (default), none, dgx-spark, a2000-12gb, vram-24gb, vram-48gb+, cpu.",
    )
    parser.add_argument(
        "--hardware-profiles-file",
        type=str,
        default="configs/hardware_profiles.yaml",
        help="Path to hardware profile overlays YAML/JSON (default: configs/hardware_profiles.yaml).",
    )
    parser.add_argument(
        "--instance-tag",
        type=str,
        default=None,
        help="Optional tag appended as `<model>@<tag>` for comparing the same model across GPUs.",
    )
    parser.add_argument(
        "--ignore-mem-guard",
        action="store_true",
        help="Bypass the pre-pull min_free_mem_gb_for_bf16 memory guard.",
    )
    parser.add_argument(
        "--isolate-local-models",
        action="store_true",
        help="Run non-vLLM local OCR pipelines in short-lived subprocesses so memory is released after each model.",
    )
    parser.add_argument(
        "--speed-mode",
        choices=["latency", "throughput", "both", "configured"],
        default="latency",
        help="Speed benchmark rule: 'latency' (default, concurrency=1 for Single-Page p95), 'throughput' (max concurrency Pages/sec), 'both' (latency c=1 + separate throughput burst), or 'configured'.",
    )
    parser.add_argument(
        "--throughput-pages",
        type=int,
        default=None,
        help="Number of pages for the separate System Throughput burst when --speed-mode both (default: min(sample_size, 20)).",
    )
    parser.add_argument(
        "--export-run",
        type=str,
        default=None,
        help="Export a completed or newly executed run into a portable .tar.gz bundle.",
    )
    parser.add_argument(
        "--merge-runs",
        nargs="+",
        default=None,
        help="Merge two or more run directories or .tar.gz bundles into --run-id (or a new merged run_id).",
    )
    parser.add_argument(
        "--allow-partial-manifest",
        action="store_true",
        help="Allow merging runs whose sampled document manifests differ.",
    )
    parser.add_argument(
        "--_worker-single-model",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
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

    if args._worker_single_model:
        job = json.loads(Path(args._worker_single_model).read_text(encoding="utf-8"))
        w_cfg = OCRBenchmarkConfig.from_dict(job["bench_config"])
        w_spec = OCRModelSpec.from_dict(job["spec"])
        w_run_id = str(job["run_id"])
        w_run_dir = Path(w_cfg.output_dir) / w_run_id
        w_samples, _ = prepare_benchmark_dataset(
            config=w_cfg,
            hf_token=hf_token,
            synthetic_fallback=(job.get("backend_override") == "mock"),
            limit=job.get("limit"),
        )

        def _emit_line(ev: dict[str, Any]) -> None:
            print("__OCR_PROGRESS__:" + json.dumps(ev, ensure_ascii=False), flush=True)

        res_payload, w_paused = asyncio.run(
            run_single_model(
                spec=w_spec,
                samples=w_samples,
                bench_config=w_cfg,
                run_dir=w_run_dir,
                run_id=w_run_id,
                backend_override=job.get("backend_override"),
                use_docker=bool(job.get("use_docker", True)),
                hf_token=hf_token,
                on_progress=_emit_line,
                ignore_mem_guard=bool(job.get("ignore_mem_guard", False)),
                speed_mode=str(job.get("speed_mode", "configured")),
                throughput_pages=job.get("throughput_pages"),
            )
        )
        print("__OCR_RESULT__:" + json.dumps({"payload": res_payload, "paused": w_paused}, ensure_ascii=False), flush=True)
        return 0

    if args.merge_runs:
        target_run_id = args.run_id or f"merged_{generate_run_id()}"
        target_dir = Path(bench_cfg.output_dir) / Path(target_run_id).name
        merged_summary = merge_runs(
            sources=[Path(s) for s in args.merge_runs],
            target_run_dir=target_dir,
            bench_config=bench_cfg,
            allow_partial_manifest=args.allow_partial_manifest,
        )
        print(
            f"[Merge] Run '{merged_summary['run_id']}': {len(merged_summary['models_merged'])} models -> "
            f"{merged_summary['written'].get('report_md')}"
        )
        if merged_summary.get("mixed_hardware"):
            print(f"[Merge] Mixed hardware detected: {', '.join(merged_summary.get('distinct_gpus', []))}")
        return 0

    if args.export_run and args.run_id and not (args.models or args.all_models or args.serve_ui or args.preflight or args.re_evaluate):
        exp_dir = Path(bench_cfg.output_dir) / Path(args.run_id).name
        exp_info = export_run_bundle(exp_dir, Path(args.export_run))
        print(
            f"[Export] Packaged {len(exp_info['models_exported'])} models ({exp_info['size_mb']} MB) -> {exp_info['export_path']}"
        )
        return 0

    hw_info = detect_hardware_info()
    resolved_profile = resolve_hardware_profile_name(args.hardware_profile, hw_info)
    if resolved_profile:
        models = apply_hardware_profile(models, resolved_profile, args.hardware_profiles_file)
        print(
            f"[Hardware] Host={hw_info.hostname} ({hw_info.arch}) | GPU={hw_info.gpu_name or 'CPU'} "
            f"({hw_info.memory_mode}, {hw_info.gpu_mem_free_gb:.1f}/{hw_info.gpu_mem_total_gb:.1f} GB free) "
            f"| Profile={resolved_profile}"
        )

    if args.preflight:
        preflight_models = _select_models(args, models) if (args.models or args.all_models) else list(models.values())
        if args.instance_tag:
            tagged = apply_instance_tag({m.name: m for m in preflight_models}, args.instance_tag)
            preflight_models = list(tagged.values())
        report = run_preflight_checks(
            bench_config=bench_cfg,
            models=preflight_models,
            use_docker=not args.no_docker,
            hf_token=hf_token,
            hw_info=hw_info,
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
        try:
            summary = re_evaluate_run(
                bench_config=bench_cfg,
                run_id=args.run_id,
                model_names=args.models,
                instance_tag=args.instance_tag,
                configured_models=models,
                save_diffs=bench_cfg.save_diff_images,
            )
        except ValueError as exc:
            print(f"[Re-eval] {exc}", file=sys.stderr)
            return 2
        print(f"\n=== OCR Two-Track Re-Evaluation Complete: {summary['run_id']} ({summary['sample_size']} pages) ===")
        for item in summary["results"]:
            m = item["metrics"]
            teds_s = f"{m['avg_teds'] * 100:5.1f}%" if m.get("avg_teds") is not None else "  N/A "
            latency_ms = m["latency_p95_ms"]
            latency_s = f"{latency_ms:7.1f} ms" if latency_ms is not None else "N/A"
            render_pct = m.get("table_render_pct")
            render_s = f"{render_pct:.1f}%" if render_pct is not None else "-"
            print(
                f"  - {item['model']['name']:24s} | Acc: {m['char_accuracy_pct']:6.2f}% | "
                f"CER: {m['micro_cer'] * 100:5.2f}% | WordF1: {float(m.get('micro_word_f1', 0.0)) * 100:5.2f}% | "
                f"TEDS: {teds_s} | Render%: {render_s} | p95: {latency_s}"
            )
        print(f"Report: {summary['written'].get('report_md')}")
        return 0

    if args.serve_ui:
        if args.instance_tag:
            models = apply_instance_tag(models, args.instance_tag)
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
                    "speed_mode": args.speed_mode,
                    "throughput_pages": args.throughput_pages,
                }
            )
        serve_ui(controller, host=args.host, port=args.port)
        return 0

    selected = _select_models(args, models)
    if args.instance_tag:
        tagged = apply_instance_tag({m.name: m for m in selected}, args.instance_tag)
        selected = list(tagged.values())
    summary = asyncio.run(
        run_ocr_suite(
            bench_config=bench_cfg,
            models=selected,
            run_id=args.run_id,
            backend_override=backend_override,
            use_docker=not args.no_docker,
            limit=effective_limit,
            hf_token=hf_token,
            isolate_local_models=args.isolate_local_models,
            ignore_mem_guard=args.ignore_mem_guard,
            speed_mode=args.speed_mode,
            throughput_pages=args.throughput_pages,
        )
    )

    print(f"\n=== OCR Benchmark Complete: {summary['run_id']} ({summary['sample_size']} pages) ===")
    for item in summary["results"]:
        m = item["metrics"]
        latency_ms = m["latency_p95_ms"]
        latency_s = f"{latency_ms:7.1f} ms" if latency_ms is not None else "N/A"
        render_pct = m.get("table_render_pct")
        render_s = f"{render_pct:.1f}%" if render_pct is not None else "-"
        print(
            f"  - {item['model']['name']:24s} | Acc: {m['char_accuracy_pct']:6.2f}% | "
            f"CER: {m['micro_cer'] * 100:5.2f}% | Render%: {render_s} | p95: {latency_s} | "
            f"Pages/day: {m['pages_per_day']:9,.0f} | Purged: {m['weights_purged']}"
        )
    print(f"Report: {summary['written'].get('report_md')}")
    if args.export_run:
        exp_info = export_run_bundle(
            Path(summary["run_dir"]),
            Path(args.export_run),
            model_names=[m.name for m in selected],
        )
        print(
            f"[Export] Packaged {len(exp_info['models_exported'])} models ({exp_info['size_mb']} MB) -> {exp_info['export_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
