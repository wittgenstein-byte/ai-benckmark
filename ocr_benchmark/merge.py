"""Portable run bundle export and cross-machine Leaderboard/Diff merge utilities."""

from __future__ import annotations

import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from ocr_benchmark.checkpoint import load_commits_index
from ocr_benchmark.config import OCRBenchmarkConfig
from ocr_benchmark.dataset import compute_manifest_fingerprint
from ocr_benchmark.report import save_leaderboard_and_report
from ocr_benchmark.visualizer import sanitize_slug


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> Path:
    """Extract `.tar.gz` safely preventing path traversal, returning root bundle directory."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (dest_resolved / member.name).resolve()
            try:
                member_path.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Unsafe tar member path rejected: {member.name}") from exc
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest_resolved, filter="data")
        else:
            tf.extractall(dest_resolved)
    bundle_sub = dest_resolved / "bundle"
    return bundle_sub if bundle_sub.is_dir() else dest_resolved


def _rebase_rel_diff_path(raw_path: str, artifact_dir: Path) -> str:
    if not raw_path:
        return ""
    filename = raw_path.replace("\\", "/").rsplit("/", 1)[-1]
    candidate = artifact_dir / filename
    return str(candidate) if candidate.is_file() else ""


def export_run_bundle(
    run_dir: Path,
    export_path: Path,
    model_names: list[str] | None = None,
) -> dict[str, Any]:
    """Package a run directory (or subset of models) into a portable `.tar.gz` bundle."""
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    models_root = run_dir / "models"
    if model_names:
        slug_filter = {sanitize_slug(m) for m in model_names}
        name_filter = set(model_names)
    else:
        slug_filter = {p.name for p in models_root.iterdir() if p.is_dir()} if models_root.exists() else set()
        name_filter = None

    export_path.parent.mkdir(parents=True, exist_ok=True)
    exported_slugs: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        staging = tmp_path / "bundle"
        staging.mkdir(parents=True, exist_ok=True)

        manifest_src = run_dir / "sample_manifest_100.json"
        if manifest_src.exists():
            shutil.copy2(manifest_src, staging / "sample_manifest_100.json")

        lb_src = run_dir / "leaderboard.json"
        if lb_src.exists():
            lb_data = json.loads(lb_src.read_text(encoding="utf-8"))
            if name_filter is not None:
                lb_data["models"] = [
                    it
                    for it in lb_data.get("models", [])
                    if it.get("model", {}).get("name") in name_filter
                    or sanitize_slug(it.get("model", {}).get("name", "")) in slug_filter
                ]
            (staging / "leaderboard.json").write_text(
                json.dumps(lb_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        commits_src = run_dir / "commits_index.json"
        if commits_src.exists():
            c_data = json.loads(commits_src.read_text(encoding="utf-8"))
            if name_filter is not None:
                c_data["commits"] = [
                    c
                    for c in c_data.get("commits", [])
                    if c.get("model_name") in name_filter
                    or sanitize_slug(str(c.get("model_name", ""))) in slug_filter
                ]
            (staging / "commits_index.json").write_text(
                json.dumps(c_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        for slug in sorted(slug_filter):
            m_src = models_root / slug
            if m_src.exists() and m_src.is_dir():
                shutil.copytree(m_src, staging / "models" / slug, dirs_exist_ok=True)
                exported_slugs.append(slug)
            for artifact_root in ("diff_images", "diff_html"):
                source = run_dir / artifact_root / slug
                if source.is_dir():
                    shutil.copytree(source, staging / artifact_root / slug, dirs_exist_ok=True)

        with tarfile.open(export_path, "w:gz") as tf:
            tf.add(staging, arcname="bundle")

    size_mb = round(export_path.stat().st_size / (1024.0 * 1024.0), 3) if export_path.exists() else 0.0
    return {
        "export_path": str(export_path),
        "run_id": run_dir.name,
        "models_exported": exported_slugs,
        "size_mb": size_mb,
    }


def _validate_saved_references(run_dir: Path, manifest: dict[str, Any]) -> None:
    """Check the references actually scored, including overrides on older workers."""
    samples = {str(sample["doc_id"]): sample for sample in manifest.get("samples", [])}
    if not samples:
        raise ValueError(f"Empty sample manifest for '{run_dir}'.")
    for predictions in run_dir.glob("models/*/predictions.jsonl"):
        records = {}
        for line in predictions.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("doc_id"):
                records[str(record["doc_id"])] = record
        for doc_id, record in records.items():
            sample = samples.get(doc_id)
            if sample is None or any(
                str(record.get(key, sample.get(key)) or "") != str(sample.get(key) or "")
                for key in ("ground_truth", "ground_truth_table")
            ):
                raise ValueError(f"Saved reference mismatch for '{doc_id}' in {predictions}.")


def merge_runs(
    sources: list[Path],
    target_run_dir: Path,
    bench_config: OCRBenchmarkConfig,
    allow_partial_manifest: bool = False,
) -> dict[str, Any]:
    """Merge run directories or `.tar.gz` bundles into `target_run_dir` and rebuild Two-Track reports."""
    if not sources:
        raise ValueError("At least one source run directory or .tar.gz bundle is required for merge_runs.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        resolved_dirs: list[Path] = []
        if (target_run_dir / "leaderboard.json").exists() or (target_run_dir / "models").exists():
            resolved_dirs.append(target_run_dir)

        for idx, src in enumerate(sources):
            src_path = Path(src)
            if not src_path.exists():
                raise FileNotFoundError(f"Merge source not found: {src_path}")
            if src_path.is_dir():
                if src_path.resolve() != target_run_dir.resolve():
                    resolved_dirs.append(src_path)
            else:
                ext_dir = tmp_root / f"src_{idx}"
                ext_dir.mkdir(parents=True, exist_ok=True)
                resolved_dirs.append(_safe_extract_tar(src_path, ext_dir))

        base_manifest: dict[str, Any] | None = None
        base_fp = ""
        for sdir in resolved_dirs:
            mf = sdir / "sample_manifest_100.json"
            if not mf.exists():
                if not allow_partial_manifest:
                    raise ValueError(f"Missing sample manifest for '{sdir}'. Use --allow-partial-manifest to merge anyway.")
                continue
            cand_manifest = json.loads(mf.read_text(encoding="utf-8"))
            cand_fp = compute_manifest_fingerprint(cand_manifest)
            if base_manifest is None:
                base_manifest = cand_manifest
                base_fp = cand_fp
            elif cand_fp != base_fp and not allow_partial_manifest:
                raise ValueError(
                    f"Manifest mismatch while merging '{sdir}': fingerprint {cand_fp} != {base_fp}. "
                    "Pass allow_partial_manifest=True (--allow-partial-manifest) to merge anyway."
                )
            if not allow_partial_manifest:
                _validate_saved_references(sdir, cand_manifest)

        target_run_dir.mkdir(parents=True, exist_ok=True)
        if base_manifest is None:
            base_manifest = {
                "dataset_id": bench_config.dataset_id,
                "only_human_verified": bench_config.only_human_verified,
                "sample_size": bench_config.sample_size,
                "samples": [],
            }
        else:
            target_mf = target_run_dir / "sample_manifest_100.json"
            if not target_mf.exists():
                target_mf.write_text(
                    json.dumps(base_manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        merged_results: dict[str, dict[str, Any]] = {}
        commits_by_id: dict[str, dict[str, Any]] = {}

        for sdir in resolved_dirs:
            s_models = sdir / "models"
            if s_models.exists() and sdir.resolve() != target_run_dir.resolve():
                for mdir in sorted(s_models.iterdir()):
                    if not mdir.is_dir():
                        continue
                    dst_m = target_run_dir / "models" / mdir.name
                    shutil.copytree(mdir, dst_m, dirs_exist_ok=True)

            if sdir.resolve() != target_run_dir.resolve():
                for artifact_root in ("diff_images", "diff_html"):
                    source = sdir / artifact_root
                    if source.is_dir():
                        shutil.copytree(source, target_run_dir / artifact_root, dirs_exist_ok=True)

            lb_file = sdir / "leaderboard.json"
            if lb_file.exists():
                lb_data = json.loads(lb_file.read_text(encoding="utf-8"))
                for item in lb_data.get("models", []):
                    m_name = str(item.get("model", {}).get("name", ""))
                    if not m_name:
                        continue
                    slug = sanitize_slug(m_name)
                    cloned = dict(item)
                    cloned["diff_images_dir"] = str(target_run_dir / "diff_images" / slug / "all_pages")
                    cloned["worst_10_dir"] = str(target_run_dir / "diff_images" / slug / "worst_10")
                    merged_results[m_name] = cloned

            for c_entry in load_commits_index(sdir):
                cid = str(c_entry.get("commit_id") or c_entry.get("model_name") or len(commits_by_id))
                c_copy = dict(c_entry)
                slug = sanitize_slug(str(c_copy.get("model_name", "")))
                if slug:
                    c_copy["diff_images_dir"] = str(target_run_dir / "diff_images" / slug / "all_pages")
                    c_copy["worst_10_dir"] = str(target_run_dir / "diff_images" / slug / "worst_10")
                commits_by_id[cid] = c_copy

        # Rebase diff_image_path / diff_html_path / annotated_image_path inside predictions.jsonl
        target_models_dir = target_run_dir / "models"
        if target_models_dir.exists():
            for mdir in sorted(target_models_dir.iterdir()):
                pred_file = mdir / "predictions.jsonl"
                if not pred_file.exists():
                    continue
                slug = mdir.name
                image_root = target_run_dir / "diff_images" / slug
                artifact_dirs = {
                    "diff_image_path": image_root / "all_pages",
                    "diff_html_path": target_run_dir / "diff_html" / slug,
                    "annotated_image_path": image_root / "annotated_pages",
                }
                updated_lines: list[str] = []
                for line in pred_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for key, artifact_dir in artifact_dirs.items():
                        rec[key] = _rebase_rel_diff_path(str(rec.get(key) or ""), artifact_dir)
                    updated_lines.append(json.dumps(rec, ensure_ascii=False))
                pred_file.write_text("\n".join(updated_lines) + ("\n" if updated_lines else ""), encoding="utf-8")

        (target_run_dir / "commits_index.json").write_text(
            json.dumps({"run_id": target_run_dir.name, "commits": list(commits_by_id.values())}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        written = save_leaderboard_and_report(
            run_dir=target_run_dir,
            run_id=target_run_dir.name,
            bench_config=bench_config,
            manifest=base_manifest,
            model_results=list(merged_results.values()),
        )
        lb_out = json.loads(written["leaderboard_json"].read_text(encoding="utf-8"))
        return {
            "run_id": target_run_dir.name,
            "run_dir": str(target_run_dir),
            "models_merged": [m["model"]["name"] for m in lb_out.get("models", [])],
            "mixed_hardware": bool(lb_out.get("mixed_hardware", False)),
            "distinct_gpus": lb_out.get("distinct_gpus", []),
            "manifest_fingerprint": base_fp,
            "written": {k: str(v) for k, v in written.items()},
        }
