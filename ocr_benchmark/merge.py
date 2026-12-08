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


def _rebase_rel_diff_path(raw_path: str, target_run_dir: Path, slug: str, sub_folder: str) -> str:
    if not raw_path:
        return ""
    norm = str(raw_path).replace("\\", "/")
    fname = norm.rsplit("/", 1)[-1]
    if not fname:
        return raw_path
    cand = target_run_dir / "diff_images" / slug / sub_folder / fname
    if cand.exists():
        return str(cand)
    return raw_path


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
            d_src = run_dir / "diff_images" / slug
            if d_src.exists() and d_src.is_dir():
                shutil.copytree(d_src, staging / "diff_images" / slug, dirs_exist_ok=True)

        with tarfile.open(export_path, "w:gz") as tf:
            tf.add(staging, arcname="bundle")

    size_mb = round(export_path.stat().st_size / (1024.0 * 1024.0), 3) if export_path.exists() else 0.0
    return {
        "export_path": str(export_path),
        "run_id": run_dir.name,
        "models_exported": exported_slugs,
        "size_mb": size_mb,
    }


def merge_runs(
    sources: list[Path],
    target_run_dir: Path,
    bench_config: OCRBenchmarkConfig,
    allow_partial_manifest: bool = False,
) -> dict[str, Any]:
    """Merge run directories or `.tar.gz` bundles into `target_run_dir` and rebuild Two-Track reports."""
    if not sources:
        raise ValueError("At least one source run directory or .tar.gz bundle is required for merge_runs.")

    target_run_dir.mkdir(parents=True, exist_ok=True)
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

            s_diffs = sdir / "diff_images"
            if s_diffs.exists() and sdir.resolve() != target_run_dir.resolve():
                for ddir in sorted(s_diffs.iterdir()):
                    if not ddir.is_dir():
                        continue
                    dst_d = target_run_dir / "diff_images" / ddir.name
                    shutil.copytree(ddir, dst_d, dirs_exist_ok=True)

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
                updated_lines: list[str] = []
                for line in pred_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rec["diff_image_path"] = _rebase_rel_diff_path(str(rec.get("diff_image_path", "")), target_run_dir, slug, "all_pages")
                    rec["diff_html_path"] = _rebase_rel_diff_path(str(rec.get("diff_html_path", "")), target_run_dir, slug, "all_pages")
                    rec["annotated_image_path"] = _rebase_rel_diff_path(str(rec.get("annotated_image_path", "")), target_run_dir, slug, "annotated_pages")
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
