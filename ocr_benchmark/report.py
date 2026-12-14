"""Leaderboard JSON and Two-Track Thai Markdown reporting (Text Recognition + Table TEDS + p95 Speed)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

from llm_benchmark.monitor import BottleneckDiagnosis, SystemSummary
from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec
from ocr_benchmark.metrics import ModelAggregateMetrics, compute_paired_bootstrap_ci
from ocr_benchmark.postprocessors import is_model_table_capable
from ocr_benchmark.visualizer import sanitize_slug


def _is_item_table_capable(item: dict[str, Any]) -> bool:
    metrics = item.get("metrics") or {}
    if "table_capable" in metrics and metrics["table_capable"] is not None:
        return bool(metrics["table_capable"])
    return is_model_table_capable(item.get("model"))


def _extract_hw_label(item: dict[str, Any]) -> tuple[str, str]:
    """Return `(gpu_name, display_label)` from hardware provenance or system summary."""
    hw = item.get("hardware") or {}
    sys_sum = item.get("system") or {}
    gpu_name = str(hw.get("gpu_name") or sys_sum.get("gpu_name") or "").strip()
    hostname = str(hw.get("hostname") or "").strip()
    mem_mode = str(hw.get("memory_mode") or "").strip()
    if gpu_name:
        short_gpu = gpu_name.replace("NVIDIA ", "")
        mode_tag = " (Unified)" if mem_mode == "unified" else ""
        host_tag = f" @{hostname}" if hostname else ""
        return gpu_name, f"{short_gpu}{mode_tag}{host_tag}"
    if sys_sum.get("gpu_detected"):
        return "GPU", f"GPU @{hostname}" if hostname else "GPU"
    return "CPU", f"CPU @{hostname}" if hostname else "CPU"


def save_leaderboard_and_report(
    run_dir: Path,
    run_id: str,
    bench_config: OCRBenchmarkConfig,
    manifest: dict[str, Any],
    model_results: list[dict[str, Any]],
) -> dict[str, Path]:
    """Write `leaderboard.json` and Two-Track `benchmark_report.md` for all completed models."""
    run_dir.mkdir(parents=True, exist_ok=True)
    sorted_results = sorted(
        model_results,
        key=lambda r: (
            float(r["metrics"]["micro_cer"]),
            r["metrics"]["latency_p95_ms"] if r["metrics"]["latency_p95_ms"] is not None else float("inf"),
        ),
    )

    records_by_model: dict[str, list[dict[str, Any]]] = {}
    for item in sorted_results:
        m_name = str(item.get("model", {}).get("name", ""))
        if not m_name:
            continue
        pred_file = run_dir / "models" / sanitize_slug(m_name) / "predictions.jsonl"
        if not pred_file.exists():
            continue
        item_table_capable = _is_item_table_capable(item)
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
                if not item_table_capable and isinstance(rec.get("metrics"), dict):
                    rec_copy = dict(rec)
                    rec_copy["metrics"] = {**rec["metrics"], "teds": None}
                    by_doc[d_id] = rec_copy
                else:
                    by_doc[d_id] = rec
        if by_doc:
            records_by_model[m_name] = list(by_doc.values())

    bootstrap_ci: dict[str, Any] | None = None
    if records_by_model:
        baseline_name = str(sorted_results[0]["model"]["name"]) if sorted_results else None
        bootstrap_ci = compute_paired_bootstrap_ci(
            records_by_model,
            baseline_model=baseline_name,
        )
        ci_models = bootstrap_ci.get("models", {})
        for item in sorted_results:
            m_name = str(item.get("model", {}).get("name", ""))
            ci_info = ci_models.get(m_name)
            if ci_info:
                item["metrics"]["cer_ci95"] = [ci_info["cer"]["ci_low"], ci_info["cer"]["ci_high"]]
                if ci_info.get("teds"):
                    item["metrics"]["teds_ci95"] = [ci_info["teds"]["ci_low"], ci_info["teds"]["ci_high"]]
                if ci_info.get("paired_vs_baseline"):
                    item["metrics"]["paired_vs_baseline"] = ci_info["paired_vs_baseline"]

    distinct_gpus = sorted({
        gpu
        for gpu, _ in (_extract_hw_label(it) for it in sorted_results)
        if gpu and gpu not in {"unknown", "CPU"}
    })
    mixed_hardware = len(distinct_gpus) > 1

    generated_at = datetime.now(timezone.utc)
    generated_at_utc = generated_at.isoformat()
    package_versions = {}
    for key in ("pythainlp_version", "rapidfuzz_version"):
        values = {item.get("evaluation_metadata", {}).get(key) for item in sorted_results}
        package_versions[key] = values.pop() if len(values) == 1 else None

    leaderboard_payload = {
        "run_id": run_id,
        "generated_at_utc": generated_at_utc,
        "metadata": {
            "generated_at_utc": generated_at_utc,
            **package_versions,
        },
        "dataset_id": manifest.get("dataset_id", bench_config.dataset_id),
        "only_human_verified": manifest.get("only_human_verified", bench_config.only_human_verified),
        "total_human_verified_found": manifest.get("total_human_verified_found", 771),
        "sample_size": manifest.get("sample_size", len(manifest.get("samples", []))),
        "latency_metric": "p95_only",
        "evaluation_tracks": ["text_recognition_flat_f1_cer", "table_structure_teds_validity"],
        "mixed_hardware": mixed_hardware,
        "distinct_gpus": distinct_gpus,
        "bootstrap_ci": bootstrap_ci,
        "models": sorted_results,
    }
    lb_path = run_dir / "leaderboard.json"
    lb_path.write_text(json.dumps(leaderboard_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# รายงานผลทดสอบความแม่นยำ 2 แกนและความเร็ว Thai OCR Benchmark (`{run_id}`)",
        "",
        f"- **ชุดข้อมูล**: `{leaderboard_payload['dataset_id']}` (คัดจาก `human_verified` ทั้งหมด `{leaderboard_payload['total_human_verified_found']}` หน้า → สุ่มแบบแบ่งชั้น **{leaderboard_payload['sample_size']} หน้า**)",
        f"- **เวลาสร้างรายงาน**: `{generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        "- **แนวทางการประเมิน (Two-Track)**: ยุบตาราง LaTeX/HTML/Markdown (เชื่อมบรรทัดย่อยในเซลล์ + Adaptive Grid Order) ก่อนคำนวณ Diff และแยกประเมินโครงสร้างตารางด้วย TEDS และการตรวจกริด",
        "- **เกณฑ์ Latency**: แสดงเฉพาะค่า **`p95`** ต่อหน้าตามที่กำหนด",
        "- **กติกา Speed Benchmark**: **Single-Page Latency** ตั้ง `concurrency=1` ทุกโมเดลแล้ววัด `p95` ต่อหน้า; **System Throughput (`Pages/sec`)** ทดสอบเป็นช่วงแยกต่างหากเพื่อรีดประสิทธิภาพสูงสุดตามทรัพยากรที่โมเดลรับไหว",
        "",
    ]
    if mixed_hardware:
        md_lines.extend([
            f"> [!WARNING]",
            f"> รายงานนี้รวมผลจากการทดสอบข้ามฮาร์ดแวร์ ({', '.join(distinct_gpus)}) — ค่าความแม่นยำ (**CER / Word F1 / TEDS**) เทียบกันได้โดยตรง ส่วนค่าความเร็ว (**Latency p95 / Pages/Min**) ขึ้นอยู่กับ GPU ของแต่ละเครื่องที่รัน",
            "",
        ])
    md_lines.extend([
        "## แกนที่ 1: ความแม่นยำการอ่านตัวเขียนและความเร็ว (Text Recognition Accuracy vs Speed p95)",
        "",
        "| อันดับ | โมเดล | GPU / Host | Speed Mode | CER (%) | CER-NoSpace (%) | Char Acc (%) | Word F1 (%) | Thai WER (%) | ตกหล่นจริง (True Del) | สลับตำแหน่ง (Reloc) | อ่านเพี้ยน (Sub) | Latency p95 (ms) | TTFT p95 (ms) | Pages/sec | Pages/Min | Pages/Day | Peak RAM/VRAM | ลบไฟล์คืนดิสก์ |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for rank, item in enumerate(sorted_results, 1):
        m = item["metrics"]
        sys_sum = item["system"]
        latency_ms = m["latency_p95_ms"]
        latency_str = f"**{latency_ms:.1f}**" if latency_ms is not None else "N/A"
        ttft_str = f"{m['ttft_p95_ms']:.1f}" if m.get("ttft_p95_ms") is not None else "-"
        if sys_sum.get("gpu_detected"):
            vram_peak_mb = float(sys_sum.get("vram_peak_used_mb", 0.0) or 0.0)
            vram_total_mb = float(sys_sum.get("vram_total_mb", 0.0) or 0.0)
            if vram_peak_mb <= 0.0 and vram_total_mb <= 0.0:
                mem_str = f"{sys_sum.get('ram_peak_used_gb', 0.0):.1f} GB Unified"
            else:
                mem_str = f"{vram_peak_mb / 1024.0:.1f} GB VRAM"
        else:
            mem_str = f"{sys_sum.get('ram_peak_used_gb', 0.0):.1f} GB RAM"
        purge_str = f"ลบแล้ว ({m['purged_freed_gb']:.2f} GB)" if m.get("weights_purged") else "คงไว้"
        word_f1_pct = float(m.get("micro_word_f1", 0.0)) * 100.0
        true_del = int(m.get("total_true_deletions", m.get("total_deletions", 0)))
        reloc_ch = int(m.get("total_relocated_chars", 0))
        cer_ns_pct = float(m.get("micro_cer_nospace", m["micro_cer"])) * 100.0

        _, hw_label = _extract_hw_label(item)
        s_mode = str(m.get("speed_mode") or "configured")
        eff_c = int(m.get("effective_concurrency") or item.get("model", {}).get("concurrency") or 1)
        tp_pps = m.get("throughput_pages_per_sec")
        tp_ppm = m.get("throughput_pages_per_min")
        tp_ppd = m.get("throughput_pages_per_day")
        tp_c = m.get("throughput_concurrency")
        if tp_pps is not None and tp_c is not None:
            mode_str = f"c={eff_c} + c={tp_c} (max)" if s_mode == "both" else f"c={tp_c} (max throughput)"
            pps_str = f"**{float(tp_pps):.2f}**"
            ppm_val = float(tp_ppm if tp_ppm is not None else float(tp_pps) * 60.0)
            ppd_val = float(tp_ppd if tp_ppd is not None else float(tp_pps) * 86400.0)
        else:
            mode_str = f"c={eff_c} ({s_mode})"
            pps_str = f"{float(m.get('pages_per_sec', 0.0)):.2f}"
            ppm_val = float(m["pages_per_min"])
            ppd_val = float(m["pages_per_day"])

        md_lines.append(
            f"| {rank} | `{item['model']['name']}` | {hw_label} | {mode_str} | **{m['micro_cer'] * 100:.2f}%** | "
            f"{cer_ns_pct:.2f}% | **{m['char_accuracy_pct']:.2f}%** | **{word_f1_pct:.2f}%** | {m['micro_thai_wer'] * 100:.2f}% | "
            f"{true_del:,} | {reloc_ch:,} | {m['total_substitutions']:,} | "
            f"{latency_str} | {ttft_str} | {pps_str} | {ppm_val:.1f} | "
            f"{ppd_val:,.0f} | {mem_str} | {purge_str} |"
        )

    md_lines.extend([
        "",
        "## แกนที่ 2: ความแม่นยำโครงสร้างตาราง (Table Structure Accuracy — TEDS, TEDS-Norm & Unified 2D Grid Validity)",
        "",
        "| อันดับ | โมเดล | TEDS (%) | TEDS-Struct (%) | TEDS-Norm (%) | หน้าที่ GT มีตาราง | ตารางที่สร้าง (หน้า/ตาราง) | Render% | Grid-strict% | RowCons (%) | แถวล้น (Overflow) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    capable_items = sorted(
        [it for it in sorted_results if _is_item_table_capable(it)],
        key=lambda it: (
            -(float(it["metrics"]["avg_teds"]) if it["metrics"].get("avg_teds") is not None else -1.0),
            -(float(it["metrics"]["avg_teds_canonical"]) if it["metrics"].get("avg_teds_canonical") is not None else -1.0),
            float(it["metrics"]["micro_cer"]),
        ),
    )
    plain_items = [it for it in sorted_results if not _is_item_table_capable(it)]
    track2_rows: list[tuple[str, dict[str, Any], bool]] = [
        (str(idx), it, True) for idx, it in enumerate(capable_items, 1)
    ] + [("-", it, False) for it in plain_items]

    for rank_label, item, item_capable in track2_rows:
        m = item["metrics"]
        avg_teds = m.get("avg_teds")
        avg_teds_s = m.get("avg_teds_struct")
        avg_teds_norm = m.get("avg_teds_canonical")
        gt_tbl_pages = int(m.get("gt_table_pages", 0))
        pred_tbl_pages = int(m.get("pages_with_pred_tables", 0))
        total_tbls = int(m.get("total_pred_tables", pred_tbl_pages))
        render_pct = m.get("table_render_pct")
        strict_pct = m.get("table_grid_strict_pct")
        row_cons_pct = m.get("table_row_consistency_pct")
        overflow_cnt = int(m.get("table_overflow_count", 0))

        if item_capable:
            teds_str = f"**{avg_teds * 100:.2f}%**" if avg_teds is not None else "N/A"
            teds_s_str = f"{avg_teds_s * 100:.2f}%" if avg_teds_s is not None else "N/A"
            teds_norm_str = f"**{avg_teds_norm * 100:.2f}%**" if avg_teds_norm is not None else "N/A"
        else:
            teds_str = "N/A (Plain OCR)"
            teds_s_str = "N/A"
            teds_norm_str = "N/A"
        created_str = f"{pred_tbl_pages} / {total_tbls}"
        render_str = f"{render_pct:.1f}%" if render_pct is not None else "-"
        strict_str = f"**{strict_pct:.1f}%**" if strict_pct is not None else "-"
        row_cons_str = f"{row_cons_pct:.1f}%" if row_cons_pct is not None else "-"
        overflow_str = f"{overflow_cnt}" if total_tbls > 0 else "-"

        md_lines.append(
            f"| {rank_label} | `{item['model']['name']}` | {teds_str} | {teds_s_str} | {teds_norm_str} | "
            f"{gt_tbl_pages} | {created_str} | {render_str} | "
            f"{strict_str} | {row_cons_str} | {overflow_str} |"
        )

    if bootstrap_ci and bootstrap_ci.get("models"):
        b_name = bootstrap_ci.get("baseline_model") or "-"
        n_res = int(bootstrap_ci.get("n_resamples", 2000))
        md_lines.extend([
            "",
            f"## ช่วงความเชื่อมั่น Paired Bootstrap 95% CI ({n_res:,} resamples, เทียบอันดับ 1: `{b_name}`)",
            "",
            "| อันดับ | โมเดล | CER [95% CI] | ΔCER vs #1 [95% CI] (p-val) | TEDS [95% CI] | ΔTEDS vs #1 [95% CI] (p-val) |",
            "|---:|---|---|---|---|---|",
        ])
        ci_models = bootstrap_ci["models"]
        for rank, item in enumerate(sorted_results, 1):
            m_name = item["model"]["name"]
            ci_info = ci_models.get(m_name)
            if not ci_info:
                continue
            c = ci_info["cer"]
            cer_ci_str = f"{c['estimate'] * 100:.2f}% [{c['ci_low'] * 100:.2f}%, {c['ci_high'] * 100:.2f}%]"
            t = ci_info.get("teds")
            teds_ci_str = (
                f"{t['mean'] * 100:.2f}% [{t['ci_low'] * 100:.2f}%, {t['ci_high'] * 100:.2f}%]"
                if t
                else "N/A"
            )
            pv = ci_info.get("paired_vs_baseline")
            if not pv:
                d_cer_str = "Baseline (#1)"
                d_teds_str = "Baseline (#1)" if t else "N/A"
            else:
                pc = pv["cer"]
                sig_c = " *" if pc["significant"] else ""
                d_cer_str = (
                    f"{pc['delta'] * 100:+.2f}% [{pc['ci_low'] * 100:+.2f}%, {pc['ci_high'] * 100:+.2f}%] "
                    f"(p={pc['p_value']:.4f}){sig_c}"
                )
                pt = pv.get("teds")
                if pt:
                    sig_t = " *" if pt["significant"] else ""
                    d_teds_str = (
                        f"{pt['delta'] * 100:+.2f}% [{pt['ci_low'] * 100:+.2f}%, {pt['ci_high'] * 100:+.2f}%] "
                        f"(p={pt['p_value']:.4f}){sig_t}"
                    )
                else:
                    d_teds_str = "N/A"
            md_lines.append(
                f"| {rank} | `{m_name}` | {cer_ci_str} | {d_cer_str} | {teds_ci_str} | {d_teds_str} |"
            )

    md_lines.extend(["", "## รายละเอียดแต่ละโมเดลและโฟลเดอร์ภาพไฮไลต์จุดผิด + กรอบสีบนเอกสาร", ""])
    for item in sorted_results:
        spec = item["model"]
        m = item["metrics"]
        sys_sum = item["system"]
        b = item["bottleneck"]
        item_capable = _is_item_table_capable(item)
        if not item_capable:
            teds_desc = "N/A (Plain OCR)"
        else:
            teds_desc = f"{m['avg_teds'] * 100:.2f}%" if m.get("avg_teds") is not None else "N/A (Flat GT)"
        teds_norm_desc = (
            f" | TEDS-Norm `{m['avg_teds_canonical'] * 100:.2f}%`"
            if (item_capable and m.get("avg_teds_canonical") is not None)
            else ""
        )
        p_pct = m.get("table_parse_pct") if m.get("table_parse_pct") is not None else m.get("table_parse_validity_pct")
        r_pct = m.get("table_render_pct")
        s_pct = m.get("table_grid_strict_pct")
        rc_pct = m.get("table_row_consistency_pct")
        ov_cnt = int(m.get("table_overflow_count", 0))
        grid_desc = (
            f"Parse `{p_pct:.1f}%` | Render `{r_pct:.1f}%` | Grid-strict `{s_pct:.1f}%` | RowCons `{rc_pct:.1f}%` | Overflow `{ov_cnt}`"
            if (p_pct is not None and r_pct is not None and s_pct is not None and rc_pct is not None)
            else (f"Parse `{p_pct:.1f}%`" if p_pct is not None else "-")
        )
        _, hw_label = _extract_hw_label(item)
        latency_ms = m["latency_p95_ms"]
        latency_desc = (
            f"**`{latency_ms:.1f} ms`** (`{m['latency_p95_s']:.2f} s`)" if latency_ms is not None else "N/A"
        )
        stream_count = m.get("stream_interrupted_pages", 0)
        token_limit_count = m.get("max_tokens_pages", 0)
        exclusion_note = ""
        if stream_count or token_limit_count:
            exclusion_note = (
                f" | p95 sample: {m['latency_sample_pages']} pages"
                f" | Excluded: {stream_count} interrupted streams, {token_limit_count} token-limit responses"
            )
        tp_pps = m.get("throughput_pages_per_sec")
        if tp_pps is not None:
            tp_note = (
                f" | System Throughput (Max Resource c={m.get('throughput_concurrency')}, {m.get('throughput_pages')} pages): "
                f"**`{float(tp_pps):.2f} pages/sec`** (`{float(m.get('throughput_pages_per_min', 0.0)):.1f} pages/min`, `{float(m.get('throughput_pages_per_day', 0.0)):,.0f} pages/day`)"
            )
        else:
            tp_note = (
                f" | Effective Speed (c={m.get('effective_concurrency', 1)}): "
                f"`{float(m.get('pages_per_sec', 0.0)):.2f} pages/sec` (`{m['pages_per_min']:.1f} pages/min`, `{m['pages_per_day']:,.0f} pages/day`)"
            )
        md_lines.extend([
            f"### `{spec['name']}` ({spec['display_name']})",
            f"- **ฮาร์ดแวร์ที่รัน**: `{hw_label}` (profile: `{spec.get('hardware_profile') or 'default'}` | speed_mode: `{m.get('speed_mode', 'configured')}`)",
            (
                f"- **แกนที่ 1 (การอ่านข้อความ)**: CER `{m['micro_cer'] * 100:.2f}%` | "
                f"CER-NoSpace `{float(m.get('micro_cer_nospace', m['micro_cer'])) * 100:.2f}%` | Char Acc `{m['char_accuracy_pct']:.2f}%` | "
                f"Word F1 `{float(m.get('micro_word_f1', 0.0)) * 100:.2f}%` | Thai WER `{m['micro_thai_wer'] * 100:.2f}%` | "
                f"TrueDel `{int(m.get('total_true_deletions', m['total_deletions'])):,}` | Reloc `{int(m.get('total_relocated_chars', 0)):,}` | "
                f"Completeness `{m['avg_completeness_ratio'] * 100:.1f}%` (หน้าข้อความหายผิดปกติ: `{m['recall_warning_pages']}` หน้า)"
            ),
            f"- **แกนที่ 2 (โครงสร้างตาราง)**: TEDS `{teds_desc}`{teds_norm_desc} | พบตาราง `{m.get('pages_with_pred_tables', 0)}` หน้า (`{m.get('total_pred_tables', m.get('pages_with_pred_tables', 0))}` ตาราง) | {grid_desc}",
            f"- **ความเร็วและปริมาณงาน**: Single-Page Latency p95 {latency_desc}{exclusion_note}{tp_note} | `{m['chars_per_sec']:.1f} chars/s`",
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
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize one model's complete benchmark outcome into a JSON-ready dict."""
    return {
        "model": asdict(spec),
        "metrics": asdict(agg),
        "system": asdict(sys_summary),
        "bottleneck": asdict(bottleneck),
        "commit": commit_entry,
        "hardware": hardware or {},
        "evaluation_metadata": {
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "pythainlp_version": version("pythainlp"),
            "rapidfuzz_version": version("rapidfuzz"),
        },
        "diff_images_dir": str(diff_images_dir),
        "worst_10_dir": str(worst_10_dir),
    }
