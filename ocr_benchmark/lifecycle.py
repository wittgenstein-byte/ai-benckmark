"""Ephemeral Pull -> Container Serve -> Purge disk/memory lifecycle manager."""

from __future__ import annotations

import os
import secrets
import shlex
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dataclasses import asdict
from ocr_benchmark.config import OCRModelSpec
from ocr_benchmark.hardware import HardwareInfo, detect_hardware_info


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in name)


def measure_dir_size_gb(path: Path) -> float:
    """Compute recursive directory size in gigabytes (GiB)."""
    if not path.exists():
        return 0.0
    total_bytes = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total_bytes += fpath.stat().st_size
            except OSError:
                continue
    return total_bytes / (1024**3)


def ensure_nonroot_user_env() -> None:
    """Populate HOME/USER/LOGNAME so getpass.getuser() and expanduser('~') work for unmapped Docker UIDs."""
    if not os.environ.get("HOME"):
        os.environ["HOME"] = "/tmp"
    if not os.environ.get("USER"):
        os.environ["USER"] = "ocr"
    if not os.environ.get("LOGNAME"):
        os.environ["LOGNAME"] = os.environ["USER"]


def build_ephemeral_env(cache_dir: Path) -> dict[str, str]:
    """Point HuggingFace, PaddleX, EasyOCR, Torch, and Tesseract caches inside `cache_dir`."""
    ensure_nonroot_user_env()
    hf_dir = cache_dir / "hf"
    paddle_dir = cache_dir / "paddlex"
    easyocr_dir = cache_dir / "easyocr"
    torch_dir = cache_dir / "torch"
    inductor_dir = torch_dir / "inductor"
    tess_dir = cache_dir / "tessdata"
    for d in (hf_dir, paddle_dir, easyocr_dir, torch_dir, inductor_dir, tess_dir):
        d.mkdir(parents=True, exist_ok=True)
    return {
        "HOME": os.environ["HOME"],
        "USER": os.environ["USER"],
        "LOGNAME": os.environ["LOGNAME"],
        "HF_HOME": str(hf_dir),
        "HUGGINGFACE_HUB_CACHE": str(hf_dir / "hub"),
        "PADDLE_PDX_CACHE_HOME": str(paddle_dir),
        "PADDLE_PDX_MODEL_SOURCE": "BOS",
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
        "PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT": "0",
        "FLAGS_use_mkldnn": "0",
        "EASYOCR_MODULE_PATH": str(easyocr_dir),
        "TORCH_HOME": str(torch_dir),
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_dir),
        "TESSDATA_PREFIX": str(tess_dir),
    }


@dataclass
class PullResult:
    cache_dir: Path
    disk_gb: float
    pull_time_s: float
    env_overrides: dict[str, str]


def pull_model_weights(
    spec: OCRModelSpec,
    data_dir: Path,
    hf_token: str | None = None,
    backend_override: str | None = None,
) -> PullResult:
    """Pull full model weights/assets into an ephemeral per-model directory."""
    cache_dir = data_dir / "ephemeral_cache" / _safe_name(spec.name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env_overrides = build_ephemeral_env(cache_dir)
    start_t = time.perf_counter()

    if backend_override == "mock" or spec.engine_type == "mock":
        dummy_bin = cache_dir / "mock_weights.bin"
        if not dummy_bin.exists():
            dummy_bin.write_bytes(b"MOCKWEIGHT" * 65536)  # ~640 KB real disk allocation for purge verification
        return PullResult(
            cache_dir=cache_dir,
            disk_gb=measure_dir_size_gb(cache_dir),
            pull_time_s=time.perf_counter() - start_t,
            env_overrides=env_overrides,
        )

    if spec.engine_type == "tesseract":
        tess_dir = Path(env_overrides["TESSDATA_PREFIX"])
        for lang_code in ("tha", "eng"):
            target = tess_dir / f"{lang_code}.traineddata"
            if not target.exists():
                url = f"https://github.com/tesseract-ocr/tessdata_best/raw/main/{lang_code}.traineddata"
                urllib.request.urlretrieve(url, str(target))
    elif spec.engine_type in {"vllm_vision", "openthai_md", "akson_ocr"} and spec.hf_repo_id:
        model_dir = cache_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            snapshot_download(
                repo_id=spec.hf_repo_id,
                revision=spec.revision or "main",
                local_dir=str(model_dir),
                token=hf_token,
            )
        except ImportError:
            cmd = [
                "hf",
                "download",
                spec.hf_repo_id,
                "--revision",
                spec.revision or "main",
                "--local-dir",
                str(model_dir),
            ]
            env = dict(os.environ, **env_overrides)
            if hf_token:
                env["HF_TOKEN"] = hf_token
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to download {spec.hf_repo_id}: {proc.stderr.strip()}")
    elif spec.engine_type == "docling_easyocr":
        os.environ.update(env_overrides)
        docling_cli = shutil.which("docling-tools")
        if docling_cli:
            env = dict(os.environ, **env_overrides)
            subprocess.run(
                [docling_cli, "models", "download", "easyocr", "--easyocr-lang", "th", "--easyocr-lang", "en"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
    elif spec.engine_type == "paddleocr_v5_thai":
        os.environ.update(env_overrides)

    return PullResult(
        cache_dir=cache_dir,
        disk_gb=measure_dir_size_gb(cache_dir),
        pull_time_s=time.perf_counter() - start_t,
        env_overrides=env_overrides,
    )


def _detect_workspace_host_root() -> str:
    """Resolve host path corresponding to `/workspace` when running inside a container."""
    env_root = os.environ.get("HOST_REPO_ROOT", "").strip()
    if env_root:
        return env_root
    if not Path("/workspace").exists() or not shutil.which("docker"):
        return ""
    for cid in (os.environ.get("HOSTNAME", "").strip(), "ocr-benchmark-ui"):
        if not cid:
            continue
        try:
            proc = subprocess.run(
                [
                    "docker",
                    "inspect",
                    cid,
                    "--format",
                    '{{range .Mounts}}{{if eq .Destination "/workspace"}}{{.Source}}{{end}}{{end}}',
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            continue
    return ""


def _read_linux_meminfo_kb() -> tuple[int, int] | None:
    """Return `(MemTotal_kB, MemAvailable_kB)` from `/proc/meminfo` on Linux."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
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
            return total_kb, avail_kb
    except Exception:
        return None
    return None


def _read_linux_available_memory_ratio() -> float | None:
    """Return MemAvailable / MemTotal in [0, 1] from `/proc/meminfo` when running on Linux."""
    info = _read_linux_meminfo_kb()
    if info is None:
        return None
    total_kb, avail_kb = info
    return max(0.0, min(1.0, avail_kb / total_kb))


def _read_linux_available_memory_gb() -> float | None:
    """Return MemAvailable in GiB from `/proc/meminfo` when running on Linux."""
    info = _read_linux_meminfo_kb()
    if info is None:
        return None
    _, avail_kb = info
    return avail_kb / (1024.0 * 1024.0)


def _clamp_vllm_args_to_available_memory(
    args: list[str],
    avail_ratio: float | None = None,
    hw_info: HardwareInfo | None = None,
) -> list[str]:
    """Clamp `--gpu-memory-utilization` to free GPU VRAM (discrete) or MemAvailable (unified)."""
    cap_mult = 0.90
    cap_max = 0.88
    label = ""
    if avail_ratio is not None:
        ratio = avail_ratio
        label = f"host MemAvailable={ratio * 100:.1f}%"
    else:
        hw = hw_info or detect_hardware_info()
        if hw.memory_mode == "discrete" and hw.gpu_mem_total_gb > 0:
            ratio = hw.gpu_mem_avail_ratio
            cap_mult = 0.92
            cap_max = 0.92
            label = f"discrete GPU {hw.gpu_name or 'GPU'} free VRAM={hw.gpu_mem_free_gb:.1f}/{hw.gpu_mem_total_gb:.1f}GB"
        else:
            ratio_linux = _read_linux_available_memory_ratio()
            if ratio_linux is None:
                return list(args)
            ratio = ratio_linux
            label = f"host MemAvailable={ratio * 100:.1f}%"

    safe_cap = round(max(0.15, min(cap_max, ratio * cap_mult)), 2)
    out = list(args)
    for idx, tok in enumerate(out):
        if tok == "--gpu-memory-utilization" and idx + 1 < len(out):
            try:
                requested = float(out[idx + 1])
            except ValueError:
                continue
            if requested > safe_cap:
                print(
                    f"[vLLM] Clamping --gpu-memory-utilization from {requested:.2f} -> {safe_cap:.2f} "
                    f"({label})"
                )
                out[idx + 1] = f"{safe_cap:.2f}"
    return out


def _has_explicit_attention_backend(args: list[str]) -> bool:
    """Return True when serve args already specify an explicit attention backend flag."""
    for tok in args:
        if tok == "--attention-backend" or tok.startswith("--attention-backend=") or tok.startswith("--attention-config"):
            return True
    return False


_VLLM_ABI_SHIM_SOURCE = """\"\"\"Auto-generated sitecustomize guard for vLLM containers with ABI-broken optional CUDA extensions.\"\"\"

import ctypes
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import pathlib
import sys


def _install_vllm_resolve_hook() -> None:
    \"\"\"Wrap vllm.utils.import_utils.resolve_obj_by_qualname so missing attention backends return an unavailable stub.\"\"\"

    class _VllmImportUtilsHookFinder(importlib.abc.MetaPathFinder):
        def __init__(self) -> None:
            self._busy: set[str] = set()

        def find_spec(self, fullname, path=None, target=None):
            if fullname not in {
                "vllm.utils.import_utils",
                "vllm.utils",
                "vllm.v1.sample.ops.topk_topp_sampler",
                "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
            } or fullname in self._busy:
                return None
            self._busy.add(fullname)
            try:
                for finder in list(sys.meta_path):
                    if finder is self:
                        continue
                    try:
                        spec = finder.find_spec(fullname, path, target)
                    except Exception:
                        continue
                    if spec is not None and spec.loader is not None:
                        orig_exec = spec.loader.exec_module

                        def _wrapped_exec(module, _orig=orig_exec, _fname=fullname):
                            _orig(module)
                            if _fname == "vllm.v1.sample.ops.topk_topp_sampler":
                                orig_fi_supp = getattr(module, "flashinfer_sampler_supported", None)
                                if callable(orig_fi_supp) and not getattr(orig_fi_supp, "_ocr_safe_wrapped", False):
                                    def _safe_fi_supported(*args, _fn=orig_fi_supp, **kwargs):
                                        try:
                                            if importlib.util.find_spec("flashinfer") is None:
                                                return False
                                            return _fn(*args, **kwargs)
                                        except (ImportError, PermissionError, OSError):
                                            return False
                                    _safe_fi_supported._ocr_safe_wrapped = True
                                    module.flashinfer_sampler_supported = _safe_fi_supported
                                return
                            if _fname == "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn":
                                orig_gdn_res = getattr(module, "_resolve_gdn_prefill_backend", None)
                                if callable(orig_gdn_res) and not getattr(orig_gdn_res, "_ocr_safe_wrapped", False):
                                    def _safe_gdn_resolve(*args, _fn=orig_gdn_res, **kwargs):
                                        backend, active_backend = _fn(*args, **kwargs)
                                        if active_backend == "flashinfer" and importlib.util.find_spec("flashinfer") is None:
                                            return backend, "triton"
                                        return backend, active_backend
                                    _safe_gdn_resolve._ocr_safe_wrapped = True
                                    module._resolve_gdn_prefill_backend = _safe_gdn_resolve
                                return
                            orig_fn = getattr(module, "resolve_obj_by_qualname", None)
                            if callable(orig_fn) and not getattr(orig_fn, "_ocr_safe_wrapped", False):
                                def _safe_resolve(qualname, _fn=orig_fn):
                                    try:
                                        return _fn(qualname)
                                    except (ImportError, PermissionError, OSError) as exc:
                                        if ".attention.backends." not in str(qualname):
                                            raise
                                        base_cls = object
                                        for base_mod in (
                                            "vllm.v1.attention.backends.abstract",
                                            "vllm.attention.backends.abstract",
                                        ):
                                            try:
                                                ab_mod = importlib.import_module(base_mod)
                                                ab_cls = getattr(ab_mod, "AttentionBackend", None)
                                                if ab_cls is not None:
                                                    base_cls = ab_cls
                                                    break
                                            except Exception:
                                                continue
                                        reason = f"{qualname} unavailable: {exc}"

                                        class _UnavailableAttentionBackend(base_cls):
                                            accept_output_buffer = False

                                            @staticmethod
                                            def get_name() -> str:
                                                return "UNAVAILABLE"

                                            @classmethod
                                            def supports_compute_capability(cls, capability) -> bool:
                                                return False

                                            @classmethod
                                            def supports_attn_type(cls, attn_type) -> bool:
                                                return False

                                            @classmethod
                                            def validate_configuration(cls, *args, **kwargs):
                                                return [reason]

                                            @staticmethod
                                            def get_supported_dtypes():
                                                return []

                                            @staticmethod
                                            def get_supported_head_sizes():
                                                return []

                                            @staticmethod
                                            def get_impl_cls():
                                                raise NotImplementedError(reason)

                                            @staticmethod
                                            def get_metadata_cls():
                                                raise NotImplementedError(reason)

                                            @staticmethod
                                            def get_kv_cache_shape(*args, **kwargs):
                                                raise NotImplementedError(reason)

                                        return _UnavailableAttentionBackend

                                _safe_resolve._ocr_safe_wrapped = True
                                module.resolve_obj_by_qualname = _safe_resolve

                        spec.loader.exec_module = _wrapped_exec
                        return spec
            finally:
                self._busy.discard(fullname)
            return None

    sys.meta_path.insert(0, _VllmImportUtilsHookFinder())


def _init_vllm_abi_guard() -> None:
    _install_vllm_resolve_hook()

    try:
        import torch  # noqa: F401 - loads libc10/libtorch symbols without initializing CUDA
    except Exception:
        pass

    rtld_now = getattr(os, "RTLD_NOW", getattr(ctypes, "RTLD_LOCAL", 0))

    def _collect_so_paths(pkg_name: str) -> list[str]:
        spec = importlib.machinery.PathFinder.find_spec(pkg_name)
        if spec is None:
            return []
        paths: list[str] = []
        if spec.origin and spec.origin.endswith(".so"):
            paths.append(spec.origin)
        for loc in spec.submodule_search_locations or ():
            loc_path = pathlib.Path(loc)
            if loc_path.exists():
                for p in sorted(loc_path.rglob("*.so")):
                    paths.append(str(p))
        return paths

    def _has_broken_so(pkg_names: tuple[str, ...]) -> bool:
        for name in pkg_names:
            for so_path in _collect_so_paths(name):
                try:
                    ctypes.CDLL(so_path, mode=rtld_now)
                except OSError:
                    return True
        return False

    blocked: set[str] = set()
    if _has_broken_so(("flash_attn", "flash_attn_2_cuda")):
        blocked.update({"flash_attn", "flash_attn_2_cuda"})

    if _has_broken_so(("flashinfer", "flashinfer_cubin")):
        blocked.update({"flashinfer", "flashinfer_cubin"})

    if not blocked:
        return

    for mod_name in list(sys.modules):
        if mod_name.split(".", 1)[0] in blocked:
            sys.modules.pop(mod_name, None)

    class _BlockedABIExtensionFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".", 1)[0] in blocked:
                raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
            return None

    sys.meta_path.insert(0, _BlockedABIExtensionFinder())

    orig_find_spec = importlib.util.find_spec

    def _guarded_find_spec(name, package=None):
        top = name.lstrip(".").split(".", 1)[0]
        if top in blocked:
            return None
        return orig_find_spec(name, package=package)

    importlib.util.find_spec = _guarded_find_spec

    blocked_dists: set[str] = set()
    if "flash_attn" in blocked:
        blocked_dists.update({"flash-attn", "flash-attn-2"})
    if "flashinfer" in blocked:
        blocked_dists.update({"flashinfer", "flashinfer-python", "flashinfer-cubin"})

    orig_distribution = importlib.metadata.distribution

    def _guarded_distribution(distribution_name):
        norm = str(distribution_name).strip().lower().replace("_", "-")
        if norm in blocked_dists:
            raise importlib.metadata.PackageNotFoundError(distribution_name)
        return orig_distribution(distribution_name)

    importlib.metadata.distribution = _guarded_distribution


_init_vllm_abi_guard()
"""


def _write_vllm_abi_shim(cache_dir: Path) -> Path:
    """Write `sitecustomize.py` into `cache_dir/pyshim` to mask ABI-broken optional extensions."""
    shim_dir = cache_dir / "pyshim"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_file = shim_dir / "sitecustomize.py"
    shim_file.write_text(_VLLM_ABI_SHIM_SOURCE, encoding="utf-8")
    return shim_file


class DockerModelOrchestrator:
    """Start/stop ephemeral vLLM Docker containers on DGX Spark to release 100% Unified Memory."""

    def __init__(
        self,
        container_name: str = "ocr-bench-vllm",
        vllm_image: str | None = None,
        hf_token: str | None = None,
    ) -> None:
        self.container_name = container_name
        self.vllm_image = vllm_image or os.environ.get("VLLM_DOCKER_IMAGE", "ocr-vllm-spark:latest")
        self.hf_token = hf_token or os.environ.get("HF_TOKEN", "")
        self._fallback_attention_backend: str | None = None

    def stop_container(self) -> None:
        if not shutil.which("docker"):
            return
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True, check=False)

    def get_container_logs(self, tail: int = 80) -> str:
        """Fetch recent stdout/stderr logs from the managed vLLM container."""
        try:
            proc = subprocess.run(
                ["docker", "logs", "--tail", str(tail), self.container_name],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
            return combined
        except Exception:
            return ""

    def is_container_running(self) -> bool | None:
        """Return True if running, False if exited/missing, None if status cannot be determined."""
        try:
            proc = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", self.container_name],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode != 0:
                return False if proc.stderr.strip() else None
            val = proc.stdout.strip().lower()
            if val == "true":
                return True
            if val == "false":
                return False
        except Exception:
            return None
        return None

    def start_vllm_for_model(
        self,
        spec: OCRModelSpec,
        cache_dir: Path,
        ready_timeout_s: float | None = None,
    ) -> float:
        """Launch ephemeral vLLM container mounted on `cache_dir` and wait until healthy."""
        if ready_timeout_s is None:
            raw_timeout = spec.engine_options.get("ready_timeout_s") or os.environ.get("VLLM_READY_TIMEOUT_S")
            try:
                effective_ready_timeout_s = float(raw_timeout) if raw_timeout is not None else 1200.0
            except (TypeError, ValueError):
                effective_ready_timeout_s = 1200.0
        else:
            effective_ready_timeout_s = float(ready_timeout_s)
        self.stop_container()
        parsed = urlparse(spec.base_url)
        host_port = parsed.port or 8000
        model_path_in_cache = cache_dir / "model"
        serve_target = "/models/model" if model_path_in_cache.exists() else spec.hf_repo_id

        # Enforce non-empty VLLM_API_KEY so vLLM never runs unauthenticated
        api_key = spec.api_key if spec.api_key and spec.api_key.upper() != "EMPTY" else os.environ.get("VLLM_API_KEY", "")
        if not api_key or api_key.upper() == "EMPTY":
            if os.environ.get("ALLOW_INSECURE_EMPTY_VLLM_KEY") == "true":
                api_key = "EMPTY"
            else:
                api_key = secrets.token_hex(24)
        spec.api_key = api_key

        docker_network = os.environ.get("OCR_DOCKER_NETWORK", "").strip()
        host_repo_root = _detect_workspace_host_root()
        resolved_cache = cache_dir.resolve()
        mount_cache_src = str(resolved_cache)
        if host_repo_root:
            ws_root = Path("/workspace").resolve()
            try:
                rel_cache = resolved_cache.relative_to(ws_root)
                mount_cache_src = f"{host_repo_root.rstrip('/')}/{rel_cache.as_posix()}"
            except ValueError:
                pass

        effective_args = _clamp_vllm_args_to_available_memory(list(spec.vllm_serve_args))
        _write_vllm_abi_shim(cache_dir)

        env_attn = os.environ.get("VLLM_ATTENTION_BACKEND", "").strip()
        if _has_explicit_attention_backend(effective_args):
            attempt_backends: list[str | None] = [None]
        elif env_attn:
            attempt_backends = [env_attn] + [b for b in (None, "TRITON_ATTN", "FLASH_ATTN") if b != env_attn]
        elif self._fallback_attention_backend:
            attempt_backends = [self._fallback_attention_backend] + [
                b for b in ("TRITON_ATTN", "FLASH_ATTN") if b != self._fallback_attention_backend
            ]
        else:
            attempt_backends = [None, "TRITON_ATTN", "FLASH_ATTN"]

        last_logs = ""
        for attempt_idx, attn_backend in enumerate(attempt_backends):
            self.stop_container()
            attempt_args = list(effective_args)
            if attn_backend:
                attempt_args.extend(["--attention-backend", attn_backend])

            cmd = [
                "docker",
                "run",
                "-d",
                "--name",
                self.container_name,
                "--gpus",
                "all",
                "--ipc=host",
                "--security-opt",
                "no-new-privileges:true",
            ]
            if hasattr(os, "getuid") and hasattr(os, "getgid"):
                cmd.extend(["-u", f"{os.getuid()}:{os.getgid()}"])
            if docker_network:
                cmd.extend(["--network", docker_network])
                spec.base_url = f"http://{self.container_name}:8000/v1"
                health_url = f"http://{self.container_name}:8000/v1/models"
            else:
                cmd.extend(["-p", f"127.0.0.1:{host_port}:8000"])
                health_url = f"http://127.0.0.1:{host_port}/v1/models"

            cmd.extend([
                "-v",
                f"{mount_cache_src}:/models",
                "-e",
                "HOME=/tmp",
                "-e",
                "USER=ocr",
                "-e",
                "LOGNAME=ocr",
                "-e",
                "PYTHONUSERBASE=/tmp/pyuser",
                "-e",
                "XDG_CACHE_HOME=/tmp/.cache",
                "-e",
                "TRITON_CACHE_DIR=/tmp/triton",
                "-e",
                "VLLM_CACHE_ROOT=/tmp/vllm",
                "-e",
                "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
                "-e",
                "FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer",
                "-e",
                "FLASHINFER_CACHE_DIR=/tmp/flashinfer_cache",
                "-e",
                f"VLLM_USE_FLASHINFER_SAMPLER={os.environ.get('VLLM_USE_FLASHINFER_SAMPLER', '0')}",
                "-e",
                f"VLLM_GDN_PREFILL_BACKEND={os.environ.get('VLLM_GDN_PREFILL_BACKEND', 'triton')}",
                "-e",
                "PYTHONPATH=/models/pyshim",
                "-e",
                "HF_HOME=/models/hf",
            ])
            effective_env_attn = attn_backend if attn_backend is not None else (env_attn if _has_explicit_attention_backend(effective_args) else "")
            if effective_env_attn:
                cmd.extend(["-e", f"VLLM_ATTENTION_BACKEND={effective_env_attn}"])
            if api_key and api_key.upper() != "EMPTY":
                cmd.extend(["-e", f"VLLM_API_KEY={api_key}"])
            if self.hf_token:
                cmd.extend(["-e", f"HF_TOKEN={self.hf_token}"])

            if spec.engine_type == "openthai_md":
                args_str = " ".join(shlex.quote(a) for a in attempt_args)
                inner_cmd = (
                    "if ! pip install --user --no-deps --no-build-isolation /models/model >/tmp/openthai_patch.log 2>&1; then "
                    "pip install --user --no-deps /models/model >>/tmp/openthai_patch.log 2>&1 || cat /tmp/openthai_patch.log >&2; "
                    "fi; "
                    "USER_SITE=$(python3 -c 'import site; print(site.getusersitepackages())' 2>/dev/null || echo /tmp/pyuser/lib/python3.12/site-packages); "
                    "export PYTHONPATH=/models/pyshim:/models/model:${USER_SITE}:${PYTHONPATH:-}; "
                    f"exec vllm serve {shlex.quote(serve_target)} {args_str}"
                )
                cmd.extend([self.vllm_image, "bash", "-lc", inner_cmd])
            else:
                cmd.extend([self.vllm_image, "vllm", "serve", serve_target, *attempt_args])

            start_t = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to start vLLM container for {spec.name}: {proc.stderr.strip()}")

            deadline = start_t + effective_ready_timeout_s
            retry_next_backend = False
            while time.perf_counter() < deadline:
                try:
                    req = urllib.request.Request(
                        health_url,
                        headers={"Authorization": f"Bearer {spec.api_key}"},
                    )
                    with urllib.request.urlopen(req, timeout=3.0) as resp:
                        if resp.status == 200:
                            if attn_backend and not env_attn:
                                self._fallback_attention_backend = attn_backend
                            return time.perf_counter() - start_t
                except Exception:
                    pass
                if self.is_container_running() is False:
                    logs = self.get_container_logs(250)
                    last_logs = logs
                    self.stop_container()
                    if (
                        attempt_idx + 1 < len(attempt_backends)
                        and any(
                            tok in logs.lower()
                            for tok in (
                                "flashinfer",
                                "attention",
                                "triton_attn",
                                "flash_attn",
                                "notimplementederror",
                                "undefined symbol",
                            )
                        )
                    ):
                        next_backend = attempt_backends[attempt_idx + 1]
                        print(
                            f"[vLLM] Startup failed with attention backend '{attn_backend or 'auto'}' for '{spec.name}'; "
                            f"retrying with --attention-backend {next_backend}..."
                        )
                        retry_next_backend = True
                        break
                    raise RuntimeError(
                        f"vLLM container for '{spec.name}' exited early during startup:\n{logs[-6000:]}"
                    )
                time.sleep(2.0)

            if retry_next_backend:
                continue

            logs = self.get_container_logs(250)
            self.stop_container()
            raise TimeoutError(
                f"vLLM container for '{spec.name}' did not become ready within {effective_ready_timeout_s}s\n{logs[-6000:]}"
            )

        raise RuntimeError(
            f"vLLM container for '{spec.name}' exited early during startup:\n{last_logs[-6000:]}"
        )


def purge_model_weights(cache_dir: Path) -> tuple[float, bool]:
    """Delete ephemeral weights directory and return (freed_gb, purged_ok)."""
    if not cache_dir.exists():
        return 0.0, True
    size_before = measure_dir_size_gb(cache_dir)
    shutil.rmtree(cache_dir, ignore_errors=True)
    purged = not cache_dir.exists()
    return size_before, purged
