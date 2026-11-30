"""Pre-flight environment, GPU CUDA, local engine, and model repo readiness checks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ocr_benchmark.config import OCRBenchmarkConfig, OCRModelSpec
from ocr_benchmark.lifecycle import _read_linux_available_memory_gb, measure_dir_size_gb


def _probe_hf_repo(repo_id: str, hf_token: str | None = None, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Check whether `repo_id` exists and is reachable/accessible on Hugging Face Hub."""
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
        missing: list[str] = []
        for mod in ("docling", "easyocr"):
            try:
                __import__(mod)
            except Exception:
                missing.append(mod)
        if missing:
            return {"ok": False, "detail": f"missing packages: {', '.join(missing)}"}
        return {"ok": True, "detail": "docling + easyocr importable"}

    if engine_type == "paddleocr_v5_thai":
        try:
            import paddleocr  # type: ignore  # noqa: F401
            return {"ok": True, "detail": "paddleocr importable"}
        except Exception as exc:
            return {"ok": False, "detail": f"paddleocr missing: {exc}"}

    return {"ok": True, "detail": f"{engine_type} ready"}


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
            "import json, torch, vllm; "
            "print(json.dumps({'cuda': bool(torch.cuda.is_available()), "
            "'device_count': int(torch.cuda.device_count()) if torch.cuda.is_available() else 0, "
            "'vllm': str(getattr(vllm, '__version__', 'unknown'))}))"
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
        return {
            "ok": cuda_ok,
            "cuda_available": cuda_ok,
            "device_count": info.get("device_count", 0),
            "vllm_version": info.get("vllm", "unknown"),
            "detail": (
                f"vLLM {info.get('vllm')} CUDA OK (gpus={info.get('device_count')})"
                if cuda_ok
                else f"vLLM {info.get('vllm')} has torch.cuda.is_available()==False (check host NVIDIA driver vs base image)"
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
) -> dict[str, Any]:
    """Run non-destructive readiness checks across host memory, disk, vLLM CUDA, engines, and HF repos."""
    data_dir = Path(bench_config.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(data_dir)
    free_disk_gb = round(disk.free / (1024**3), 2)
    avail_ram_gb = _read_linux_available_memory_gb()
    avail_ram_rounded = round(avail_ram_gb, 2) if avail_ram_gb is not None else None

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
        fallback_repo = str(spec.engine_options.get("fallback_hf_repo_id", "")).strip()
        min_bf16 = spec.engine_options.get("min_free_mem_gb_for_bf16")
        using_fallback = False

        if min_bf16 is not None and fallback_repo and avail_ram_gb is not None:
            try:
                threshold_gb = float(min_bf16)
            except (TypeError, ValueError):
                threshold_gb = 0.0
            if threshold_gb > 0 and avail_ram_gb < threshold_gb:
                using_fallback = True
                active_repo = fallback_repo
                notes.append(
                    f"MemAvailable={avail_ram_gb:.1f}GB < {threshold_gb:.1f}GB -> will auto-switch to {fallback_repo}"
                )

        if spec.container_group == "vllm-spark":
            engine_probe = dict(docker_check)
        else:
            engine_probe = _probe_local_engine(spec.engine_type)

        repo_ok = True
        repo_detail = "local asset / built-in"
        if active_repo:
            repo_ok, repo_detail = _probe_hf_repo(active_repo, hf_token=hf_token)

        model_ok = bool(engine_probe.get("ok")) and repo_ok
        if not model_ok:
            all_models_ok = False
        model_results.append(
            {
                "name": spec.name,
                "engine_type": spec.engine_type,
                "container_group": spec.container_group,
                "hf_repo_id": active_repo,
                "using_fallback_quant": using_fallback,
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
        "system": {
            "avail_ram_gb": avail_ram_rounded,
            "free_disk_gb": free_disk_gb,
            "ephemeral_cache_gb": ephemeral_gb,
            "disk_ok": disk_ok,
        },
        "vllm_docker": docker_check,
        "models": model_results,
    }
