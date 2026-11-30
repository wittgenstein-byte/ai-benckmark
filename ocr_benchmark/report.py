"""Leaderboard JSON and Thai Markdown reporting (p95-only per-page latency)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_benchmark.monitor import BottleneckDiagnosis, SystemSummary
from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec
from ocr_benchmark.metrics import ModelAggregateMetrics


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_leaderboard_and_report(
    run_dir: Path,
    run_id: str,
    bench_config: OCRBenchmarkConfig,
    manifest: dict[str, Any],
    model_results: list[dict[str, Any]],
) -> dict[str, Path]:
    """Write `leaderboard.json` and `benchmark_report.md` for all completed models."""
    run_dir.mkdir(parents=True, exist_ok=True)
    sorted_results = sorted(
        model_results,
        key=lambda r: (float(r["metrics"]["micro_cer"]), float(r["metrics"]["latency_p95_ms"])),
    )

    leaderboard_payload = {
        "run_id": run_id,
        "generated_at_utc": _utc_iso(),
        "dataset_id": manifest.get("dataset_id", bench_config.dataset_id),
        "only_human_verified": bench_config.only_human_verified,
        "total_human_verified_found": manifest.get("total_human_verified_found", 771),
        "sample_size": manifest.get("sample_size", len(manifest.get("samples", []))),
        "latency_metric": "p95_only",
        "models": sorted_results,
    }
    lb_path = run_dir / "leaderboard.json"
    lb_path.write_text(json.dumps(leaderboard_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# รายงานผลทดสอบความแม่นยำและความเร็ว Thai OCR Benchmark (`{run_id}`)",
        "",
        f"- **ชุดข้อมูล**: `{leaderboard_payload['dataset_id']}` (คัดจาก `human_verified` ทั้งหมด `{leaderboard_payload['total_human_verified_found']}` หน้า → สุ่มแบบแบ่งชั้น **{leaderboard_payload['sample_size']} หน้า**)",
        f"- **เวลาสร้างรายงาน**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        "- **เกณฑ์ Latency**: แสดงเฉพาะค่า **`p95`** ต่อหน้าตามที่กำหนด",
        "",
        "## ตารางจัดอันดับเปรียบเทียบ (Accuracy vs Speed p95)",
        "",
        "| อันดับ | โมเดล | CER (%) | Char Acc (%) | Thai WER (%) | ตกหล่น (Del) | อ่านเพี้ยน (Sub) | Latency p95 (ms) | TTFT p95 (ms) | Pages/Min | Pages/Day | Peak RAM/VRAM | ลบไฟล์คืนดิสก์ |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for rank, item in enumerate(sorted_results, 1):
        m = item["metrics"]
        sys_sum = item["system"]
        ttft_str = f"{m['ttft_p95_ms']:.1f}" if m.get("ttft_p95_ms") is not None else "-"
        if sys_sum.get("gpu_detected"):
            mem_str = f"{sys_sum['vram_peak_used_mb'] / 1024.0:.1f} GB VRAM"
        else:
            mem_str = f"{sys_sum.get('ram_peak_used_gb', 0.0):.1f} GB RAM"
        purge_str = f"ลบแล้ว ({m['purged_freed_gb']:.2f} GB)" if m.get("weights_purged") else "คงไว้"

        md_lines.append(
            f"| {rank} | `{item['model']['name']}` | **{m['micro_cer'] * 100:.2f}%** | "
            f"**{m['char_accuracy_pct']:.2f}%** | {m['micro_thai_wer'] * 100:.2f}% | "
            f"{m['total_deletions']:,} | {m['total_substitutions']:,} | "
            f"**{m['latency_p95_ms']:.1f}** | {ttft_str} | {m['pages_per_min']:.1f} | "
            f"{m['pages_per_day']:,.0f} | {mem_str} | {purge_str} |"
        )

    md_lines.extend(["", "## รายละเอียดแต่ละโมเดลและโฟลเดอร์ภาพไฮไลต์จุดผิด", ""])
    for item in sorted_results:
        spec = item["model"]
        m = item["metrics"]
        sys_sum = item["system"]
        b = item["bottleneck"]
        md_lines.extend([
            f"### `{spec['name']}` ({spec['display_name']})",
            f"- **ความแม่นยำ**: CER `{m['micro_cer'] * 100:.2f}%` | Char Accuracy `{m['char_accuracy_pct']:.2f}%` | Thai WER `{m['micro_thai_wer'] * 100:.2f}%` | Completeness `{m['avg_completeness_ratio'] * 100:.1f}%` (หน้าข้อความหายผิดปกติ: `{m['recall_warning_pages']}` หน้า)",
            f"- **ความเร็วและปริมาณงาน**: Latency p95 **`{m['latency_p95_ms']:.1f} ms`** (`{m['latency_p95_s']:.2f} s`) | Throughput `{m['pages_per_min']:.1f} pages/min` (**`{m['pages_per_day']:,.0f} pages/day`**) | `{m['chars_per_sec']:.1f} chars/s`",
            f"- **วงจรโหลด/คืนพื้นที่**: Pull `{m['pull_time_s']:.1f} s` | Load/Ready `{m['load_ready_time_s']:.1f} s` | Disk `{m['model_disk_gb']:.2f} GB` | Purged `{m['purged_freed_gb']:.2f} GB` (`{m['weights_purged']}`)",
            f"- **ทรัพยากรเครื่อง**: CPU avg `{sys_sum.get('cpu_avg_pct', 0.0):.1f}%` | RAM peak `{sys_sum.get('ram_peak_used_gb', 0.0):.1f} GB` | Bottleneck: `{b['primary_bottleneck']}`",
            f"- **โฟลเดอร์รูปไฮไลต์**: `{item['diff_images_dir']}` (10 หน้าที่ผิดเยอะสุด: `{item['worst_10_dir']}`)",
            "",
        ])

    md_path = run_dir / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"leaderboard_json": lb_path, "report_md": md_path}


def build_model_result_payload(
    spec: OCRModelSpec,
    agg: ModelAggregateMetrics,
    sys_summary: SystemSummary,
    bottleneck: BottleneckDiagnosis,
    commit_entry: dict[str, Any],
    diff_images_dir: Path,
    worst_10_dir: Path,
) -> dict[str, Any]:
    """Serialize one model's complete benchmark outcome into a JSON-ready dict."""
    return {
        "model": asdict(spec),
        "metrics": asdict(agg),
        "system": asdict(sys_summary),
        "bottleneck": asdict(bottleneck),
        "commit": commit_entry,
        "diff_images_dir": str(diff_images_dir),
        "worst_10_dir": str(worst_10_dir),
    }
