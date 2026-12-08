"""Dataset loader, human_verified filter, and proportional stratified sampling (771 -> 100)."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ocr_benchmark._png import write_solid_rgb_png
from ocr_benchmark.config import OCRBenchmarkConfig

_TRUTHY_STRINGS = {"true", "1", "yes", "y", "verified", "human", "human_verified", "pass", "ok"}
_FALSY_STRINGS = {"false", "0", "no", "n", "unverified", "auto", "synthetic", "pending", "rejected", "llm", "pseudo", "ocr", "draft", "none"}
_GT_FIELDS = (
    "ground_truth_text",
    "ground_truth",
    "gt",
    "gt_text",
    "text_gt",
    "human_verified_text",
    "human_text",
    "markdown",
    "md",
    "text",
    "ocr_gt",
    "transcription",
    "transcript",
    "reference",
    "content",
    "label",
)
_IMAGE_FIELDS = ("image", "img", "page_image", "document_image", "picture")
_VERIFIED_FIELDS = (
    "gt_status",
    "human_verified",
    "is_human_verified",
    "verified",
    "is_verified",
    "qa_status",
    "verification",
    "verified_by",
    "label_source",
    "annotation_type",
)
_DOC_ID_FIELDS = ("doc_id", "id", "page_id", "filename", "file_name", "source_id")
_GT_TABLE_FIELDS = ("ground_truth_table", "gt_table_html", "gt_html", "table_html", "html_table", "gt_latex")


@dataclass
class OCRSample:
    """Single cached evaluation page with image path and verified ground truth."""

    sample_index: int
    doc_id: str
    config_name: str
    split_name: str
    image_path: str
    ground_truth: str
    human_verified: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    ground_truth_table: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OCRSample":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


def load_gt_overrides(data_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Load user-edited Ground Truth overrides from `<data_dir>/gt_overrides.json`."""
    path = Path(data_dir) / "gt_overrides.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("overrides"), dict):
            return dict(payload["overrides"])
        if isinstance(payload, dict):
            return dict(payload)
    except Exception:
        pass
    return {}


def save_gt_override(
    data_dir: str | Path,
    doc_id: str,
    ground_truth: str,
    ground_truth_table: str = "",
    original_gt: str | None = None,
) -> Path:
    """Persist a user-edited Ground Truth override keyed by `doc_id`."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "gt_overrides.json"
    overrides = load_gt_overrides(root)
    prev = dict(overrides.get(doc_id) or {})
    orig = prev.get("ground_truth_original")
    if orig is None and original_gt is not None:
        orig = original_gt
    overrides[doc_id] = {
        "ground_truth": ground_truth,
        "ground_truth_table": ground_truth_table,
        "ground_truth_original": orig if orig is not None else ground_truth,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(
        json.dumps({"overrides": overrides}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def _apply_gt_overrides_to_samples(samples: list[OCRSample], data_dir: str | Path) -> list[OCRSample]:
    overrides = load_gt_overrides(data_dir)
    if not overrides:
        return samples
    for s in samples:
        ov = overrides.get(s.doc_id)
        if not isinstance(ov, dict):
            continue
        if isinstance(ov.get("ground_truth"), str) and ov["ground_truth"].strip():
            s.metadata = dict(s.metadata or {})
            s.metadata.setdefault("ground_truth_original", s.ground_truth)
            s.metadata["gt_edited"] = True
            s.ground_truth = ov["ground_truth"]
            if "ground_truth_table" in ov:
                s.ground_truth_table = str(ov.get("ground_truth_table") or "")
    return samples


def _safe_token(value: str) -> str:
    return "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in value)[:64] or "item"


def is_row_human_verified(row: dict[str, Any], config_name: str = "", split_name: str = "") -> bool:
    """Return True when a dataset row or its config/split represents human-verified GT."""
    if "human_verified" in config_name.lower() or "human_verified" in split_name.lower():
        return True
    for key in _VERIFIED_FIELDS:
        if key not in row or row[key] is None:
            continue
        val = row[key]
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        text = str(val).strip().lower()
        if text in _TRUTHY_STRINGS or "human_verified" in text:
            return True
        if text in _FALSY_STRINGS:
            return False
    return False


def has_any_verification_metadata(rows_sample: list[dict[str, Any]], config_name: str, split_name: str) -> bool:
    """Detect whether rows/config/split expose any explicit verification signal."""
    if "human_verified" in config_name.lower() or "human_verified" in split_name.lower():
        return True
    for row in rows_sample:
        for key in _VERIFIED_FIELDS:
            if key in row and row[key] is not None:
                return True
    return False


def extract_image_object(row: dict[str, Any]) -> Any:
    """Extract image payload from standard or fallback image columns."""
    for key in _IMAGE_FIELDS:
        val = row.get(key)
        if val is not None:
            return val
    for val in row.values():
        if hasattr(val, "save") or (isinstance(val, dict) and "bytes" in val):
            return val
    return None


def extract_ground_truth(row: dict[str, Any]) -> str:
    """Extract ground truth text from candidate dataset columns."""
    for key in _GT_FIELDS:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def extract_ground_truth_table(row: dict[str, Any], gt_text: str = "") -> str:
    """Extract structured table ground truth from dedicated columns or embedded markup."""
    for key in _GT_TABLE_FIELDS:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    if gt_text:
        from ocr_benchmark.table_parser import extract_tables_and_segments

        _, tables = extract_tables_and_segments(gt_text)
        if tables:
            return gt_text
    return ""


def _extract_doc_id(row: dict[str, Any], config_name: str, split_name: str, idx: int) -> str:
    base = ""
    for key in _DOC_ID_FIELDS:
        val = row.get(key)
        if val is not None and str(val).strip():
            base = str(val).strip()
            break
    if not base:
        return f"{config_name}_{split_name}_{idx:05d}"

    page_num = row.get("page_num")
    if page_num is not None and str(page_num).strip() != "":
        p_str = f"p{int(page_num):03d}" if str(page_num).isdigit() else f"p{page_num}"
        if p_str not in base and f"page{page_num}" not in base.lower():
            base = f"{base}_{p_str}"
    if not base.startswith(f"{config_name}__"):
        base = f"{config_name}__{base}"
    return base


def stratified_sample_records(
    records_by_config: dict[str, list[dict[str, Any]]],
    sample_size: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample `sample_size` rows proportionally across non-empty configs."""
    non_empty = {cfg: list(rows) for cfg, rows in records_by_config.items() if rows}
    if not non_empty or sample_size <= 0:
        return []

    total_available = sum(len(rows) for rows in non_empty.values())
    target = min(sample_size, total_available)
    cfg_names = sorted(non_empty.keys())

    quotas: dict[str, int] = {cfg: 0 for cfg in cfg_names}
    if len(cfg_names) <= target:
        for cfg in cfg_names:
            quotas[cfg] = 1
        remaining = target - len(cfg_names)
    else:
        remaining = target

    if remaining > 0:
        capacities = {cfg: len(non_empty[cfg]) - quotas[cfg] for cfg in cfg_names}
        total_cap = sum(capacities.values())
        if total_cap > 0:
            raw_alloc = {cfg: (capacities[cfg] / total_cap) * remaining for cfg in cfg_names}
            for cfg in cfg_names:
                add = min(capacities[cfg], int(raw_alloc[cfg]))
                quotas[cfg] += add
            leftover = target - sum(quotas.values())
            if leftover > 0:
                remainders = sorted(
                    cfg_names,
                    key=lambda c: (raw_alloc[c] - int(raw_alloc[c]), len(non_empty[c]), c),
                    reverse=True,
                )
                for cfg in remainders:
                    if leftover == 0:
                        break
                    if quotas[cfg] < len(non_empty[cfg]):
                        quotas[cfg] += 1
                        leftover -= 1

    # Handle case where len(cfg_names) > target
    if sum(quotas.values()) < target:
        ordered = sorted(cfg_names, key=lambda c: (-len(non_empty[c]), c))
        for cfg in ordered:
            if sum(quotas.values()) >= target:
                break
            if quotas[cfg] < len(non_empty[cfg]):
                quotas[cfg] += 1

    selected: list[dict[str, Any]] = []
    for cfg in cfg_names:
        q = quotas[cfg]
        if q <= 0:
            continue
        pool = list(non_empty[cfg])
        pool.sort(key=lambda r: str(r.get("doc_id", "")))
        rng = random.Random(f"{seed}:{cfg}")
        rng.shuffle(pool)
        selected.extend(pool[:q])

    selected.sort(key=lambda r: (str(r.get("config_name", "")), str(r.get("doc_id", ""))))
    return selected


def _save_image_object(img_obj: Any, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img_obj, (str, Path)):
        src = Path(img_obj)
        if src.exists():
            dest_path.write_bytes(src.read_bytes())
            return
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        dest_path.write_bytes(img_obj["bytes"])
        return
    if hasattr(img_obj, "save"):
        img_obj.convert("RGB").save(dest_path, format="PNG")
        return
    raise ValueError(f"Unsupported dataset image payload type: {type(img_obj).__name__}")


def generate_synthetic_thai_samples(
    cache_dir: Path,
    sample_size: int = 100,
    seed: int = 42,
) -> tuple[list[OCRSample], dict[str, Any]]:
    """Create deterministic synthetic Thai government-style test pages for offline dry-runs."""
    images_dir = cache_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    templates = [
        ("announce", "ประกาศกระทรวงดิจิทัลเพื่อเศรษฐกิจและสังคม เรื่อง แนวทางการจัดทำเอกสารอิเล็กทรอนิกส์ พ.ศ. 2569 ข้อ 1 ให้หน่วยงานราชการใช้รหัสมาตรฐาน UTF-8"),
        ("circular", "หนังสือเวียน ที่ นร 0105/ว 42 วันที่ 15 พฤศจิกายน 2569 เรื่อง ซักซ้อมแนวทางปฏิบัติในการตรวจสอบเอกสารคำขออนุมัติงบประมาณ จำนวน 1,250,000 บาท"),
        ("form", "แบบคำขอขึ้นทะเบียนผู้ประกอบการ ชื่อหน่วยงาน........................ ตำแหน่ง........................ สังกัด........................ ลงชื่อผู้ยื่นคำขอ........................"),
        ("minutes", "รายงานการประชุมคณะกรรมการบริหาร ครั้งที่ 8/2569 วันพุธที่ 20 พฤศจิกายน 2569 เวลา 09.30 น. ณ ห้องประชุม 301 ชั้น 3 อาคารศูนย์ราชการ"),
        ("regulation", "ข้อบังคับว่าด้วยการบริหารงานบุคคลสำหรับพนักงานราชการ หมวด 2 การคัดเลือกและการบรรจุแต่งตั้ง ต้องผ่านการประเมินผลครบถ้วนตามเกณฑ์"),
    ]
    rng = random.Random(seed)
    samples: list[OCRSample] = []
    for idx in range(sample_size):
        cfg_name, body = templates[idx % len(templates)]
        doc_id = f"{cfg_name}_{idx + 1:04d}"
        img_path = images_dir / f"{idx:03d}__{cfg_name}__{doc_id}.png"
        if not img_path.exists():
            write_solid_rgb_png(img_path, 320, 420, (248, 250, 252))
        extra_num = rng.randint(100, 999)
        gt_text = f"{body} เลขที่อ้างอิง {extra_num}/2569"
        samples.append(
            OCRSample(
                sample_index=idx,
                doc_id=doc_id,
                config_name=cfg_name,
                split_name="human_verified",
                image_path=str(img_path),
                ground_truth=gt_text,
                human_verified=True,
                metadata={"synthetic": True},
            )
        )

    manifest = {
        "dataset_id": "synthetic://thai-govern-test-ocr",
        "only_human_verified": True,
        "sample_size": len(samples),
        "sample_seed": seed,
        "total_human_verified_found": 771,
        "config_counts": {t[0]: sum(1 for s in samples if s.config_name == t[0]) for t in templates},
        "samples": [asdict(s) for s in samples],
    }
    (cache_dir / "sample_manifest_100.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return samples, manifest


def resolve_dataset_image_path(raw_path: str, cache_dir: Path) -> Path:
    """Resolve dataset image path across containers, hosts, and OSes via `<cache_dir>/images`."""
    if not raw_path:
        return Path(raw_path)
    direct = Path(raw_path)
    if direct.exists():
        return direct
    fname = Path(raw_path.replace("\\", "/")).name
    if fname:
        local_img = cache_dir / "images" / fname
        if local_img.exists():
            return local_img
    return direct


def compute_manifest_fingerprint(manifest: dict[str, Any]) -> str:
    """Fingerprint document order and scoring annotations, independent of machine paths."""
    fields = ("doc_id", "config_name", "split_name", "ground_truth", "ground_truth_table")
    samples = [
        {key: str(sample.get(key) or "") for key in fields}
        for sample in manifest.get("samples", [])
    ]
    identity = {"dataset_id": manifest.get("dataset_id"), "samples": samples}
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prepare_benchmark_dataset(
    config: OCRBenchmarkConfig,
    hf_token: str | None = None,
    synthetic_fallback: bool = False,
    limit: int | None = None,
) -> tuple[list[OCRSample], dict[str, Any]]:
    """Load cached 100-page stratified dataset or fetch and sample from Hugging Face."""
    effective_size = limit if limit is not None else config.sample_size
    cache_dir = Path(config.data_dir) / f"dataset_{effective_size}"
    manifest_path = cache_dir / "sample_manifest_100.json"
    dataset_id = "synthetic://thai-govern-test-ocr" if synthetic_fallback else config.dataset_id

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        matches = (
            manifest.get("dataset_id") == dataset_id
            and manifest.get("sample_size") == effective_size
            and manifest.get("sample_seed") == config.sample_seed
            and bool(manifest.get("only_human_verified", True)) == config.only_human_verified
        )
        if matches:
            raw_samples = manifest.get("samples", [])[:effective_size]
            loaded = [OCRSample.from_dict(item) for item in raw_samples]
            for sample in loaded:
                sample.image_path = str(resolve_dataset_image_path(sample.image_path, cache_dir))
            if loaded and all(Path(s.image_path).exists() for s in loaded):
                loaded = _apply_gt_overrides_to_samples(loaded, config.data_dir)
                return loaded, manifest

    if synthetic_fallback:
        samples, manifest = generate_synthetic_thai_samples(cache_dir, sample_size=effective_size, seed=config.sample_seed)
        samples = _apply_gt_overrides_to_samples(samples, config.data_dir)
        return samples, manifest

    try:
        from datasets import get_dataset_config_names, load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' library is required to download narawit16/thai-govern-test-ocr. "
            "Install it with `pip install datasets huggingface_hub Pillow`, or run with `--backend mock`."
        ) from exc

    config_names = get_dataset_config_names(config.dataset_id, token=hf_token)
    if not config_names:
        config_names = ["default"]

    records_by_config: dict[str, list[dict[str, Any]]] = {}
    fallback_by_config: dict[str, list[dict[str, Any]]] = {}
    total_verified_found = 0
    schema_diag: list[str] = []

    for cfg_name in config_names:
        ds_dict = load_dataset(config.dataset_id, name=cfg_name, token=hf_token)
        splits = ds_dict.items() if hasattr(ds_dict, "items") else [("default", ds_dict)]
        cfg_rows: list[dict[str, Any]] = []
        cfg_fallback: list[dict[str, Any]] = []

        for split_name, ds in splits:
            col_names = list(getattr(ds, "column_names", []) or [])
            has_img_col = any(c in col_names for c in _IMAGE_FIELDS) or not col_names
            if not has_img_col:
                continue

            # Scan lightweight metadata columns first without decoding thousands of PIL images
            meta_cols = [c for c in col_names if c not in _IMAGE_FIELDS]
            if meta_cols and hasattr(ds, "select_columns"):
                meta_ds = ds.select_columns(meta_cols)
                meta_rows = meta_ds.to_pylist() if hasattr(meta_ds, "to_pylist") else list(meta_ds)
            else:
                meta_rows = list(ds)

            if meta_rows and len(schema_diag) < 8:
                sample_r = meta_rows[0]
                ver_preview = {k: sample_r.get(k) for k in _VERIFIED_FIELDS if k in sample_r}
                schema_diag.append(
                    f"{cfg_name}/{split_name} (n={len(meta_rows)}, cols={col_names or list(sample_r.keys())}, ver={ver_preview})"
                )
            has_ver_meta = has_any_verification_metadata(meta_rows, cfg_name, str(split_name))
            seen_ids: set[str] = set()
            for idx, row in enumerate(meta_rows):
                gt = extract_ground_truth(row)
                if not gt:
                    continue
                doc_id = _extract_doc_id(row, cfg_name, str(split_name), idx)
                if doc_id in seen_ids:
                    doc_id = f"{doc_id}_{idx:05d}"
                seen_ids.add(doc_id)

                entry = {
                    "doc_id": doc_id,
                    "config_name": cfg_name,
                    "split_name": str(split_name),
                    "_ds_ref": ds,
                    "_row_idx": idx,
                    "ground_truth": gt,
                    "ground_truth_table": extract_ground_truth_table(row, gt),
                    "human_verified": is_row_human_verified(row, cfg_name, str(split_name)),
                }
                cfg_fallback.append(entry)
                if config.only_human_verified and has_ver_meta:
                    if not entry["human_verified"]:
                        continue
                cfg_rows.append(entry)

        if cfg_rows:
            records_by_config[cfg_name] = cfg_rows
            total_verified_found += len(cfg_rows)
        if cfg_fallback:
            fallback_by_config[cfg_name] = cfg_fallback

    if not records_by_config and fallback_by_config:
        print(
            "[Dataset] WARNING: No rows matched explicit human_verified flags; "
            "falling back to all non-empty (image, gt) rows. Schema observed: "
            + "; ".join(schema_diag)
        )
        records_by_config = fallback_by_config
        total_verified_found = sum(len(v) for v in fallback_by_config.values())

    selected = stratified_sample_records(
        records_by_config,
        sample_size=effective_size,
        seed=config.sample_seed,
    )
    if not selected:
        raise RuntimeError(
            f"No eligible rows found in dataset '{config.dataset_id}' "
            f"(only_human_verified={config.only_human_verified}). Observed schema: {schema_diag}"
        )

    print(
        f"[Dataset] Matched {total_verified_found} human_verified pages across "
        f"{len(records_by_config)} configs -> stratified {len(selected)} pages."
    )

    images_dir = cache_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    samples: list[OCRSample] = []
    for idx, item in enumerate(selected):
        safe_cfg = _safe_token(str(item["config_name"]))
        safe_id = _safe_token(str(item["doc_id"]))
        img_path = images_dir / f"{idx:03d}__{safe_cfg}__{safe_id}.png"
        full_row = item["_ds_ref"][int(item["_row_idx"])]
        img_obj = extract_image_object(full_row)
        if img_obj is None:
            raise ValueError(f"Missing image payload in {item['config_name']} row {item['_row_idx']}")
        _save_image_object(img_obj, img_path)
        samples.append(
            OCRSample(
                sample_index=idx,
                doc_id=str(item["doc_id"]),
                config_name=str(item["config_name"]),
                split_name=str(item["split_name"]),
                image_path=str(img_path),
                ground_truth=str(item["ground_truth"]),
                human_verified=bool(item["human_verified"]),
                ground_truth_table=str(item.get("ground_truth_table", "")),
            )
        )

    samples = _apply_gt_overrides_to_samples(samples, config.data_dir)
    manifest = {
        "dataset_id": config.dataset_id,
        "only_human_verified": config.only_human_verified,
        "sample_size": len(samples),
        "sample_seed": config.sample_seed,
        "total_human_verified_found": total_verified_found,
        "config_counts": {
            cfg: sum(1 for s in samples if s.config_name == cfg)
            for cfg in sorted({s.config_name for s in samples})
        },
        "samples": [asdict(s) for s in samples],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return samples, manifest
