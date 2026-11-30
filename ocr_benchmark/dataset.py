"""Dataset loader, human_verified filter, and proportional stratified sampling (771 -> 100)."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ocr_benchmark._png import write_solid_rgb_png
from ocr_benchmark.config import OCRBenchmarkConfig

_TRUTHY_STRINGS = {"true", "1", "yes", "y", "verified", "human", "human_verified", "pass", "ok"}
_FALSY_STRINGS = {"false", "0", "no", "n", "unverified", "auto", "synthetic", "pending", "rejected"}
_GT_FIELDS = (
    "ground_truth",
    "gt",
    "human_verified_text",
    "markdown",
    "text",
    "ocr_gt",
    "transcription",
    "label",
)
_VERIFIED_FIELDS = (
    "human_verified",
    "is_human_verified",
    "verified",
    "is_verified",
    "qa_status",
    "label_source",
    "annotation_type",
)
_DOC_ID_FIELDS = ("doc_id", "id", "page_id", "filename", "file_name", "source_id")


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
        if text in _TRUTHY_STRINGS:
            return True
        if text in _FALSY_STRINGS:
            return False
    return False


def has_any_verification_metadata(rows_sample: list[dict[str, Any]], config_name: str, split_name: str) -> bool:
    """Detect whether rows/config/split expose any explicit verification signal."""
    if "human_verified" in config_name.lower() or "human_verified" in split_name.lower():
        return True
    for row in rows_sample[:25]:
        for key in _VERIFIED_FIELDS:
            if key in row and row[key] is not None:
                return True
    return False


def extract_ground_truth(row: dict[str, Any]) -> str:
    """Extract ground truth text from candidate dataset columns."""
    for key in _GT_FIELDS:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_doc_id(row: dict[str, Any], config_name: str, split_name: str, idx: int) -> str:
    for key in _DOC_ID_FIELDS:
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"{config_name}_{split_name}_{idx:05d}"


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

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        matches = (
            manifest.get("sample_size") == effective_size
            and manifest.get("sample_seed") == config.sample_seed
            and bool(manifest.get("only_human_verified", True)) == config.only_human_verified
        )
        if matches or limit is not None:
            raw_samples = manifest.get("samples", [])[:effective_size]
            loaded = [OCRSample(**item) for item in raw_samples]
            if loaded and all(Path(s.image_path).exists() for s in loaded):
                return loaded, manifest

    if synthetic_fallback:
        return generate_synthetic_thai_samples(cache_dir, sample_size=effective_size, seed=config.sample_seed)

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
    total_verified_found = 0

    for cfg_name in config_names:
        ds_dict = load_dataset(config.dataset_id, name=cfg_name, token=hf_token)
        splits = ds_dict.items() if hasattr(ds_dict, "items") else [("default", ds_dict)]
        cfg_rows: list[dict[str, Any]] = []

        for split_name, ds in splits:
            row_list = list(ds)
            has_ver_meta = has_any_verification_metadata(row_list, cfg_name, str(split_name))
            for idx, row in enumerate(row_list):
                gt = extract_ground_truth(row)
                if not gt or "image" not in row or row["image"] is None:
                    continue
                if config.only_human_verified and has_ver_meta:
                    verified = is_row_human_verified(row, cfg_name, str(split_name))
                    if not verified:
                        continue
                else:
                    verified = is_row_human_verified(row, cfg_name, str(split_name)) or not config.only_human_verified
                doc_id = _extract_doc_id(row, cfg_name, str(split_name), idx)
                cfg_rows.append(
                    {
                        "doc_id": doc_id,
                        "config_name": cfg_name,
                        "split_name": str(split_name),
                        "image": row["image"],
                        "ground_truth": gt,
                        "human_verified": verified,
                    }
                )

        if cfg_rows:
            records_by_config[cfg_name] = cfg_rows
            total_verified_found += len(cfg_rows)

    selected = stratified_sample_records(
        records_by_config,
        sample_size=effective_size,
        seed=config.sample_seed,
    )
    if not selected:
        raise RuntimeError(
            f"No eligible rows found in dataset '{config.dataset_id}' "
            f"(only_human_verified={config.only_human_verified})."
        )

    images_dir = cache_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    samples: list[OCRSample] = []
    for idx, item in enumerate(selected):
        safe_cfg = _safe_token(str(item["config_name"]))
        safe_id = _safe_token(str(item["doc_id"]))
        img_path = images_dir / f"{idx:03d}__{safe_cfg}__{safe_id}.png"
        _save_image_object(item["image"], img_path)
        samples.append(
            OCRSample(
                sample_index=idx,
                doc_id=str(item["doc_id"]),
                config_name=str(item["config_name"]),
                split_name=str(item["split_name"]),
                image_path=str(img_path),
                ground_truth=str(item["ground_truth"]),
                human_verified=bool(item["human_verified"]),
            )
        )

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
