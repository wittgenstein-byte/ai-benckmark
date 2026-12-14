"""Savepoint checkpoints (every N pages), resume support, and Benchmark/Git commit index."""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ocr_benchmark.config import OCRModelSpec
from ocr_benchmark.metrics import ModelAggregateMetrics, PageEvalMetrics, aggregate_model_metrics


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in name)


def get_git_head_sha(repo_dir: Path | None = None) -> str:
    """Return short HEAD git SHA or 'nogit' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir) if repo_dir else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "nogit"


class CheckpointManager:
    """Persist page-level predictions, periodic savepoints, and model/git commits."""

    def __init__(self, run_dir: Path, model_spec: OCRModelSpec) -> None:
        self.run_dir = run_dir
        self.spec = model_spec
        self.model_dir = run_dir / "models" / _safe_name(model_spec.name)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_path = self.model_dir / "predictions.jsonl"
        self.checkpoints_path = self.model_dir / "checkpoints.json"
        self.telemetry_path = self.model_dir / "speed_telemetry.json"

    def load_completed_records(self) -> dict[str, dict[str, Any]]:
        """Read existing `predictions.jsonl` keyed by `doc_id` for resume."""
        records: dict[str, dict[str, Any]] = {}
        if not self.predictions_path.exists():
            return records
        for line in self.predictions_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc_id = str(rec.get("doc_id", ""))
            if doc_id and rec.get("metrics", {}).get("success", True):
                records[doc_id] = rec
        return records

    def append_page_record(self, record: dict[str, Any]) -> None:
        """Append one page record and fsync for crash-safe checkpointing."""
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.predictions_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass

    def load_checkpoints(self) -> list[dict[str, Any]]:
        if not self.checkpoints_path.exists():
            return []
        try:
            payload = json.loads(self.checkpoints_path.read_text(encoding="utf-8"))
            return list(payload.get("checkpoints", []))
        except Exception:
            return []

    def save_checkpoint(
        self,
        records: list[dict[str, Any]],
        total_pages: int,
        elapsed_s: float,
        status: str = "checkpoint",
    ) -> dict[str, Any]:
        """Compute interim accuracy/p95-latency snapshot and persist to checkpoints.json."""
        page_metrics = [PageEvalMetrics.from_dict(r["metrics"]) for r in records]
        agg = aggregate_model_metrics(page_metrics, total_inference_s=max(elapsed_s, 1e-3))

        existing = self.load_checkpoints()
        cp = {
            "checkpoint_id": f"cp-{len(existing) + 1:03d}-{uuid.uuid4().hex[:6]}",
            "model_name": self.spec.name,
            "status": status,
            "completed_pages": len(records),
            "total_pages": total_pages,
            "interim_micro_cer": round(agg.micro_cer, 6),
            "interim_char_acc_pct": round(agg.char_accuracy_pct, 2),
            "interim_word_f1": round(agg.micro_word_f1, 6),
            "interim_latency_p95_ms": round(agg.latency_p95_ms, 2) if agg.latency_p95_ms is not None else None,
            "timestamp_utc": _utc_now(),
        }
        existing.append(cp)
        self.checkpoints_path.write_text(
            json.dumps({"model_name": self.spec.name, "checkpoints": existing}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return cp


def load_commits_index(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "commits_index.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data.get("commits", []))
    except Exception:
        return []


def record_model_commit(
    run_dir: Path,
    run_id: str,
    spec: OCRModelSpec,
    agg: ModelAggregateMetrics,
    auto_git_commit: bool = False,
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    """Record a benchmark commit in commits_index.json and optionally create a git commit."""
    safe = _safe_name(spec.name)
    head_sha = get_git_head_sha(repo_dir)
    entry: dict[str, Any] = {
        "commit_id": f"ocr-{uuid.uuid4().hex[:8]}",
        "run_id": run_id,
        "model_name": spec.name,
        "display_name": spec.display_name,
        "hf_repo_id": spec.hf_repo_id,
        "revision": spec.revision,
        "git_head_sha": head_sha,
        "git_commit_sha": None,
        "config_hash": spec.config_hash(),
        "evaluated_pages": agg.evaluated_pages,
        "succeeded_pages": agg.succeeded_pages,
        "micro_cer": round(agg.micro_cer, 6),
        "char_accuracy_pct": round(agg.char_accuracy_pct, 2),
        "micro_word_f1": round(agg.micro_word_f1, 6),
        "micro_thai_wer": round(agg.micro_thai_wer, 6),
        "avg_teds": round(agg.avg_teds, 6) if agg.avg_teds is not None else None,
        "latency_p95_ms": round(agg.latency_p95_ms, 2) if agg.latency_p95_ms is not None else None,
        "pages_per_day": round(agg.pages_per_day, 1),
        "model_disk_gb": round(agg.model_disk_gb, 3),
        "purged_freed_gb": round(agg.purged_freed_gb, 3),
        "weights_purged": agg.weights_purged,
        "diff_images_dir": str(run_dir / "diff_images" / safe / "all_pages"),
        "worst_10_dir": str(run_dir / "diff_images" / safe / "worst_10"),
        "timestamp_utc": _utc_now(),
    }

    commits = load_commits_index(run_dir)
    commits.append(entry)
    index_path = run_dir / "commits_index.json"
    index_path.write_text(
        json.dumps({"run_id": run_id, "commits": commits}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if auto_git_commit:
        cwd = str(repo_dir or Path.cwd())
        summary_files = [
            str(run_dir / "leaderboard.json"),
            str(run_dir / "benchmark_report.md"),
            str(run_dir / "commits_index.json"),
            str(run_dir / "sample_manifest_100.json"),
        ]
        existing_files = [f for f in summary_files if Path(f).exists()]
        if existing_files:
            subprocess.run(["git", "add", "-f", *existing_files], cwd=cwd, capture_output=True, check=False)
            latency_label = f"{agg.latency_p95_ms:.0f}ms" if agg.latency_p95_ms is not None else "N/A"
            msg = (
                f"bench(ocr): {spec.name} Acc={agg.char_accuracy_pct:.1f}% "
                f"CER={agg.micro_cer * 100:.2f}% p95={latency_label} [{run_id}]"
            )
            commit_proc = subprocess.run(
                ["git", "commit", "-m", msg],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
            )
            if commit_proc.returncode == 0:
                entry["git_commit_sha"] = get_git_head_sha(repo_dir)
                commits[-1] = entry
                index_path.write_text(
                    json.dumps({"run_id": run_id, "commits": commits}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    return entry
