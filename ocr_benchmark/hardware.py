"""Host hardware inspection (discrete VRAM vs unified memory) and profile selection."""

from __future__ import annotations

import platform
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class HardwareInfo:
    """Snapshot of the current machine's architecture, GPU, and memory topology."""

    hostname: str
    arch: str
    os_name: str
    gpu_detected: bool
    gpu_name: str | None
    gpu_count: int
    driver_version: str | None
    memory_mode: str  # "unified", "discrete", or "cpu"
    gpu_mem_total_gb: float
    gpu_mem_free_gb: float
    gpu_mem_avail_ratio: float
    sys_ram_total_gb: float
    sys_ram_avail_gb: float


def _normalize_arch(raw_machine: str) -> str:
    val = (raw_machine or "").strip().lower()
    if val in {"aarch64", "arm64"}:
        return "arm64"
    if val in {"x86_64", "amd64"}:
        return "amd64"
    return val or "unknown"


def _parse_mib(raw: str) -> float | None:
    cleaned = (raw or "").strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NOT SUPPORTED"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _read_host_ram_gb() -> tuple[float, float]:
    """Return `(sys_ram_total_gb, sys_ram_avail_gb)` using `/proc/meminfo` or psutil."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            vals: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                parts = v.strip().split()
                if parts and parts[0].isdigit():
                    vals[k] = int(parts[0])
            total_kb = vals.get("MemTotal", 0)
            avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
            if total_kb > 0:
                return (
                    round(total_kb / (1024.0 * 1024.0), 2),
                    round(avail_kb / (1024.0 * 1024.0), 2),
                )
        except Exception:
            pass
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return (
            round(vm.total / (1024.0**3), 2),
            round(vm.available / (1024.0**3), 2),
        )
    except Exception:
        return 0.0, 0.0


def detect_hardware_info() -> HardwareInfo:
    """Detect CPU arch, system RAM, and discrete vs unified GPU memory."""
    hostname = socket.gethostname()
    arch = _normalize_arch(platform.machine())
    os_name = platform.system() or "Linux"
    sys_total_gb, sys_avail_gb = _read_host_ram_gb()

    gpu_detected = False
    gpu_name: str | None = None
    gpu_count = 0
    driver_version: str | None = None
    memory_mode = "cpu"
    gpu_mem_total_gb = sys_total_gb
    gpu_mem_free_gb = sys_avail_gb
    gpu_mem_avail_ratio = (
        max(0.0, min(1.0, sys_avail_gb / sys_total_gb)) if sys_total_gb > 0 else 1.0
    )

    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [
                    nvsmi,
                    "--query-gpu=name,memory.total,memory.free,memory.used,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if proc.returncode == 0 and lines:
                gpu_detected = True
                gpu_count = len(lines)
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 5:
                    gpu_name = parts[0] or None
                    total_mib = _parse_mib(parts[1])
                    free_mib = _parse_mib(parts[2])
                    used_mib = _parse_mib(parts[3])
                    driver_version = parts[4] or None
                    if total_mib is not None and total_mib > 0.0:
                        memory_mode = "discrete"
                        free_val = (
                            free_mib
                            if free_mib is not None
                            else max(0.0, total_mib - (used_mib or 0.0))
                        )
                        gpu_mem_total_gb = round(total_mib / 1024.0, 2)
                        gpu_mem_free_gb = round(free_val / 1024.0, 2)
                        gpu_mem_avail_ratio = max(0.0, min(1.0, free_val / total_mib))
                    else:
                        memory_mode = "unified"
                        gpu_mem_total_gb = sys_total_gb
                        gpu_mem_free_gb = sys_avail_gb
                        gpu_mem_avail_ratio = (
                            max(0.0, min(1.0, sys_avail_gb / sys_total_gb))
                            if sys_total_gb > 0
                            else 1.0
                        )
        except Exception:
            pass

    return HardwareInfo(
        hostname=hostname,
        arch=arch,
        os_name=os_name,
        gpu_detected=gpu_detected,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        driver_version=driver_version,
        memory_mode=memory_mode,
        gpu_mem_total_gb=gpu_mem_total_gb,
        gpu_mem_free_gb=gpu_mem_free_gb,
        gpu_mem_avail_ratio=gpu_mem_avail_ratio,
        sys_ram_total_gb=sys_total_gb,
        sys_ram_avail_gb=sys_avail_gb,
    )


def resolve_hardware_profile_name(requested: str | None, hw: HardwareInfo) -> str:
    """Resolve `--hardware-profile` (`auto`, `none`, or explicit name) into a concrete profile."""
    if not requested:
        return ""
    norm = requested.strip().lower()
    if norm in {"none", "off", "raw"}:
        return ""
    if norm != "auto":
        return requested.strip()
    if hw.memory_mode == "unified" or "gb10" in (hw.gpu_name or "").lower():
        return "dgx-spark"
    if hw.memory_mode == "discrete":
        if hw.gpu_mem_total_gb <= 16.5:
            return "a2000-12gb"
        if hw.gpu_mem_total_gb <= 32.5:
            return "vram-24gb"
        return "vram-48gb+"
    return "cpu"
