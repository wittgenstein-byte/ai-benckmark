"""Pre-flight environment, GPU CUDA, local engine, and model repo readiness checks."""

from __future__ import annotations

import json
import importlib.util
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec
from ocr_benchmark.hardware import HardwareInfo, detect_hardware_info
from ocr_benchmark.lifecycle import (
    _read_linux_available_memory_gb,
    ensure_nonroot_user_env,
    measure_dir_size_gb,
)


def _probe_hf_repo(
    repo_id: str,
    hf_token: str | None = None,
    timeout_s: float = 3.0,
    revision: str | None = None,
) -> tuple[bool, str]:
    """Check whether `repo_id` (and optional `revision`) exists on Hugging Face Hub."""
    if revision and revision not in {"main", ""}:
        rev_q = urllib.parse.quote(revision, safe="")
        url = f"https://huggingface.co/api/models/{repo_id}/revision/{rev_q}"
    else:
        url = f"https://huggingface.co/api/models/{repo_id}"
    headers = {"User-Agent": "thai-ocr-benchmark-preflight/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            code = getattr(resp, "status", 200)
            return (200 <= code < 300), f"HTTP {code}"
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return False, f"HTTP {exc.code} (gated/private repo — set HF_TOKEN)"
        if exc.code == 404:
            return False, "HTTP 404 (repo not found)"
        return False, f"HTTP {exc.code}"
    except Exception as exc:
        return False, f"unreachable ({type(exc).__name__}: {exc})"


def _probe_local_engine(engine_type: str) -> dict[str, Any]:
    """Verify local Python/CLI OCR engine dependencies without downloading model weights."""
    ensure_nonroot_user_env()
    if engine_type == "tesseract":
        tess_bin = shutil.which("tesseract")
        if not tess_bin:
            return {"ok": False, "detail": "tesseract binary missing from PATH"}
        try:
            proc = subprocess.run(
                [tess_bin, "--list-langs"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            langs = proc.stdout + "\n" + proc.stderr
            has_tha = "tha" in langs.split()
            return {
                "ok": has_tha,
                "detail": "tesseract + tha ready" if has_tha else "tesseract present, missing 'tha' language pack",
            }
        except Exception as exc:
            return {"ok": False, "detail": f"tesseract probe failed: {exc}"}

    if engine_type == "akson_ocr":
        try:
            import onnxruntime  # type: ignore  # noqa: F401
            return {"ok": True, "detail": "onnxruntime importable"}
        except Exception as exc:
            return {"ok": False, "detail": f"onnxruntime missing: {exc}"}

    if engine_type == "docling_easyocr":
        errors: list[str] = []
        for mod in ("docling", "easyocr"):
            try:
                __import__(mod)
            except Exception as exc:
                errors.append(f"{mod} ({type(exc).__name__}: {exc})")
        if errors:
            return {"ok": False, "detail": "import failed: " + "; ".join(errors)}
        return {"ok": True, "detail": "docling + easyocr importable"}

    if engine_type == "paddleocr_v5_thai":
        try:
            import paddleocr  # type: ignore  # noqa: F401
        except Exception as exc:
            return {"ok": False, "detail": f"paddleocr missing: {exc}"}

        if getattr(paddleocr, "PPStructureV3", None) is None:
            return {
                "ok": False,
                "detail": 'PPStructureV3 missing — install `pip install "paddleocr[doc-parser]>=3.0.0"` and rebuild ocr-pipelines-spark',
            }

        missing_mods: list[str] = []
        for mod in ("paddlex", "bs4", "lxml"):
            if importlib.util.find_spec(mod) is None:
                missing_mods.append(mod)
        if missing_mods:
            return {
                "ok": False,
                "detail": (
                    f"doc-parser dependencies missing ({', '.join(missing_mods)}) — "
                    'install `pip install "paddleocr[doc-parser]>=3.0.0"` and rebuild ocr-pipelines-spark'
                ),
            }

        has_paddle = importlib.util.find_spec("paddle") is not None
        has_ort = importlib.util.find_spec("onnxruntime") is not None
        if not has_paddle and not has_ort:
            return {"ok": False, "detail": "neither paddlepaddle nor onnxruntime is installed"}
        backend_note = "paddle" if has_paddle else "onnxruntime"
        return {"ok": True, "detail": f"paddleocr + PPStructureV3 + doc-parser ready ({backend_note})"}

    return {"ok": True, "detail": f"{engine_type} ready"}


def _parse_version_tuple(ver_str: str) -> tuple[int, int, int] | None:
    """Parse major.minor.patch tuple from version strings like '0.32.0rc1+cu130'."""
    m = re.match(r"^\s*v?(\d+)\.(\d+)(?:\.(\d+))?", str(ver_str or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)


def _check_model_vllm_runtime(spec: OCRModelSpec, docker_check: dict[str, Any]) -> tuple[bool, str]:
    """Validate that the detected vLLM/transformers/huggingface-hub versions match the model's requirements."""
    if not docker_check.get("ok") or docker_check.get("skipped"):
        return bool(docker_check.get("ok")), str(docker_check.get("detail", ""))

    vllm_raw = str(docker_check.get("vllm_version", ""))
    tf_raw = str(docker_check.get("transformers_version", ""))
    hf_raw = str(docker_check.get("huggingface_hub_version", ""))
    vllm_ver = _parse_version_tuple(vllm_raw)
    tf_ver = _parse_version_tuple(tf_raw)
    hf_ver = _parse_version_tuple(hf_raw)

    if vllm_ver is not None:
        if spec.engine_type == "openthai_md":
            issues: list[str] = []
            if not ((0, 25, 0) <= vllm_ver < (0, 33, 0)):
                issues.append(f"vllm=={vllm_raw} (requires >=0.25.0,<0.33)")
            if tf_ver is not None and not ((5, 14, 1) <= tf_ver < (5, 20, 0)):
                issues.append(f"transformers=={tf_raw} (requires >=5.14.1,<5.20)")
            if hf_ver is not None and not ((1, 24, 0) <= hf_ver < (2, 0, 0)):
                issues.append(f"huggingface-hub=={hf_raw} (requires >=1.24.0,<2)")
            if issues:
                return False, "Unsupported Nemotron/OpenThai-MD runtime: " + "; ".join(issues)
        elif spec.name == "openthai2.0-qwen3.8-27b" and vllm_ver < (0, 26, 0):
            return False, f"vLLM {vllm_raw} < 0.26.0 required for Qwen3.8"
        elif spec.name == "qwen36-35b-a3b-vlm" and vllm_ver < (0, 17, 0):
            return False, f"vLLM {vllm_raw} < 0.17.0 required for Qwen3.6"

    return True, str(docker_check.get("detail", ""))


def _probe_vllm_docker_cuda(vllm_image: str) -> dict[str, Any]:
    """Verify Docker daemon access, built vLLM Spark image, and GPU CUDA visibility inside it."""
    if not shutil.which("docker"):
        return {"ok": False, "detail": "docker CLI not found"}
    inspect_proc = subprocess.run(
        ["docker", "image", "inspect", vllm_image],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if inspect_proc.returncode != 0:
        err_txt = (inspect_proc.stderr or inspect_proc.stdout or "").strip()
        if "permission denied" in err_txt.lower() or "cannot connect to the docker daemon" in err_txt.lower():
            return {"ok": False, "detail": f"Docker socket access failed inside container: {err_txt} (check DOCKER_GID in .env)"}
        return {"ok": False, "detail": f"Docker image '{vllm_image}' not built locally"}

    probe_cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        vllm_image,
        "python3",
        "-c",
        (
            "import huggingface_hub, json, torch, transformers, vllm; "
            "print(json.dumps({'cuda': bool(torch.cuda.is_available()), "
            "'device_count': int(torch.cuda.device_count()) if torch.cuda.is_available() else 0, "
            "'vllm': str(getattr(vllm, '__version__', 'unknown')), "
            "'transformers': str(getattr(transformers, '__version__', 'unknown')), "
            "'huggingface_hub': str(getattr(huggingface_hub, '__version__', 'unknown'))}))"
        ),
    ]
    try:
        proc = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            return {"ok": False, "detail": "vLLM CUDA probe failed: " + " | ".join(err)}
        last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "{}"
        info = json.loads(last_line)
        cuda_ok = bool(info.get("cuda"))
        vllm_v = str(info.get("vllm", "unknown"))
        tf_v = str(info.get("transformers", "unknown"))
        hf_v = str(info.get("huggingface_hub", "unknown"))
        return {
            "ok": cuda_ok,
            "cuda_available": cuda_ok,
            "device_count": info.get("device_count", 0),
            "vllm_version": vllm_v,
            "transformers_version": tf_v,
            "huggingface_hub_version": hf_v,
            "detail": (
                f"vLLM {vllm_v}, transformers {tf_v}, hf_hub {hf_v} CUDA OK (gpus={info.get('device_count')})"
                if cuda_ok
                else f"vLLM {vllm_v} has torch.cuda.is_available()==False (check host NVIDIA driver vs base image)"
            ),
        }
    except Exception as exc:
        return {"ok": False, "detail": f"vLLM CUDA probe error: {type(exc).__name__}: {exc}"}


def run_preflight_checks(
    bench_config: OCRBenchmarkConfig,
    models: list[OCRModelSpec],
    use_docker: bool = True,
    hf_token: str | None = None,
    probe_docker_cuda: bool = True,
    hw_info: HardwareInfo | None = None,
) -> dict[str, Any]:
    """Run non-destructive readiness checks across host memory, disk, vLLM CUDA, engines, and HF repos."""
    ensure_nonroot_user_env()
    data_dir = Path(bench_config.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(data_dir)
    free_disk_gb = round(disk.free / (1024**3), 2)
    avail_ram_gb = _read_linux_available_memory_gb()
    avail_ram_rounded = round(avail_ram_gb, 2) if avail_ram_gb is not None else None
    hw = hw_info or detect_hardware_info()

    if hw.memory_mode == "discrete" and hw.gpu_mem_total_gb > 0:
        effective_mem_gb: float | None = hw.gpu_mem_free_gb
        mem_label = f"GPU VRAM Free ({hw.gpu_name or 'GPU'})"
    else:
        effective_mem_gb = avail_ram_gb if avail_ram_gb is not None else (hw.gpu_mem_free_gb if hw.memory_mode == "unified" else None)
        mem_label = "MemAvailable"

    vllm_image = os.environ.get("VLLM_DOCKER_IMAGE", "ocr-vllm-spark:latest")
    docker_check: dict[str, Any]
    has_vllm_models = any(m.container_group == "vllm-spark" for m in models)
    if not use_docker or not has_vllm_models:
        docker_check = {"ok": True, "skipped": True, "detail": "Docker vLLM check skipped (--no-docker or no vllm models)"}
    elif not probe_docker_cuda:
        docker_check = {"ok": bool(shutil.which("docker")), "skipped": True, "detail": "CUDA container run skipped"}
    else:
        docker_check = _probe_vllm_docker_cuda(vllm_image)

    model_results: list[dict[str, Any]] = []
    all_models_ok = True
    for spec in models:
        notes: list[str] = []
        active_repo = spec.hf_repo_id
        min_bf16 = spec.engine_options.get("min_free_mem_gb_for_bf16")
        mem_ok = True

        if min_bf16 is not None and effective_mem_gb is not None:
            try:
                threshold_gb = float(min_bf16)
            except (TypeError, ValueError):
                threshold_gb = 0.0
            if threshold_gb > 0 and effective_mem_gb < threshold_gb:
                mem_ok = False
                notes.append(
                    f"{mem_label}={effective_mem_gb:.1f}GB < {threshold_gb:.1f}GB required for BF16 {active_repo} — free memory before running"
                )

        if spec.container_group == "vllm-spark":
            eng_ok, eng_detail = _check_model_vllm_runtime(spec, docker_check)
            engine_probe = {"ok": eng_ok, "detail": eng_detail}
        else:
            engine_probe = _probe_local_engine(spec.engine_type)

        repo_ok = True
        repo_detail = "local asset / built-in"
        if active_repo:
            if spec.revision and spec.revision != "main":
                repo_ok, repo_detail = _probe_hf_repo(active_repo, hf_token=hf_token, revision=spec.revision)
            else:
                repo_ok, repo_detail = _probe_hf_repo(active_repo, hf_token=hf_token)

        model_ok = bool(engine_probe.get("ok")) and repo_ok and mem_ok
        if not model_ok:
            all_models_ok = False
        model_results.append(
            {
                "name": spec.name,
                "engine_type": spec.engine_type,
                "container_group": spec.container_group,
                "hf_repo_id": active_repo,
                "revision": spec.revision or "main",
                "mem_ok": mem_ok,
                "ok": model_ok,
                "engine_ok": bool(engine_probe.get("ok")),
                "engine_detail": str(engine_probe.get("detail", "")),
                "repo_ok": repo_ok,
                "repo_detail": repo_detail,
                "notes": notes,
            }
        )

    ephemeral_dir = data_dir / "ephemeral_cache"
    ephemeral_gb = round(measure_dir_size_gb(ephemeral_dir), 2) if ephemeral_dir.exists() else 0.0
    disk_ok = free_disk_gb >= 10.0

    overall_ok = bool(docker_check.get("ok")) and disk_ok and all_models_ok
    return {
        "ok": overall_ok,
        "hardware": asdict(hw),
        "system": {
            "avail_ram_gb": avail_ram_rounded,
            "gpu_mem_free_gb": hw.gpu_mem_free_gb,
            "memory_mode": hw.memory_mode,
            "free_disk_gb": free_disk_gb,
            "ephemeral_cache_gb": ephemeral_gb,
            "disk_ok": disk_ok,
        },
        "vllm_docker": docker_check,
        "models": model_results,
    }
