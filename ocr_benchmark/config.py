"""Configuration dataclasses and YAML/JSON profile loader for Thai OCR benchmarking."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

_ENV_VAR_DEFAULT_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env_vars_with_defaults(value: Any) -> Any:
    """Recursively expand ${VAR:-default} and ${VAR} placeholders in config values."""
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            env_val = os.environ.get(var_name)
            return env_val if env_val not in (None, "") else default_val

        return _ENV_VAR_DEFAULT_RE.sub(_repl, value)
    if isinstance(value, dict):
        return {k: _expand_env_vars_with_defaults(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars_with_defaults(v) for v in value]
    return value


@dataclass
class OCRModelSpec:
    """Configuration for a single OCR or VLM model under test."""

    name: str
    display_name: str
    engine_type: str
    hf_repo_id: str = ""
    revision: str = "main"
    container_group: str = "ocr-pipelines"  # "vllm-spark" or "ocr-pipelines"
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    vllm_serve_args: list[str] = field(default_factory=list)
    system_prompt: str = ""
    user_prompt: str = ""
    temperature: float = 0.0
    max_tokens: int = 8192
    concurrency: int = 4
    request_timeout_s: float | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    engine_options: dict[str, Any] = field(default_factory=dict)
    purge_after_run: bool = True
    base_model_name: str = ""
    hardware_profile: str = ""
    instance_tag: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OCRModelSpec":
        expanded = _expand_env_vars_with_defaults(data)
        name = str(expanded["name"])
        return cls(
            name=name,
            display_name=str(expanded.get("display_name", name)),
            engine_type=str(expanded["engine_type"]).lower(),
            hf_repo_id=str(expanded.get("hf_repo_id", "")),
            revision=str(expanded.get("revision", "main")),
            container_group=str(expanded.get("container_group", "ocr-pipelines")).lower(),
            base_url=str(expanded.get("base_url", "http://127.0.0.1:8000/v1")).rstrip("/"),
            api_key=str(expanded.get("api_key", "EMPTY")) or "EMPTY",
            vllm_serve_args=[str(x) for x in expanded.get("vllm_serve_args", [])],
            system_prompt=str(expanded.get("system_prompt", "")),
            user_prompt=str(expanded.get("user_prompt", "")),
            temperature=float(expanded.get("temperature", 0.0)),
            max_tokens=int(expanded.get("max_tokens", 8192)),
            concurrency=max(1, int(expanded.get("concurrency", 4))),
            request_timeout_s=(
                float(expanded["request_timeout_s"])
                if expanded.get("request_timeout_s") is not None
                else None
            ),
            extra_body=dict(expanded.get("extra_body", {})),
            engine_options=dict(expanded.get("engine_options", {})),
            purge_after_run=bool(expanded.get("purge_after_run", True)),
            base_model_name=str(expanded.get("base_model_name", "")),
            hardware_profile=str(expanded.get("hardware_profile", "")),
            instance_tag=str(expanded.get("instance_tag", "")),
        )

    def config_hash(self) -> str:
        """Return a short deterministic hash of the model configuration."""
        payload = asdict(self)
        payload.pop("api_key", None)
        for opt_key in ("base_model_name", "hardware_profile", "instance_tag"):
            if not payload.get(opt_key):
                payload.pop(opt_key, None)
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:12]


@dataclass
class OCRBenchmarkConfig:
    """Global benchmark parameters for the Thai government OCR suite."""

    dataset_id: str = "narawit16/thai-govern-test-ocr"
    only_human_verified: bool = True
    sample_size: int = 100
    sample_seed: int = 42
    warmup_pages: int = 2
    checkpoint_every_n: int = 20
    request_timeout_s: float = 300.0
    monitor_interval_s: float = 0.5
    data_dir: str = "./ocr_benchmark_data"
    output_dir: str = "./ocr_benchmark_outputs"
    save_diff_images: bool = True
    worst_k_images: int = 10
    auto_git_commit: bool = False
    purge_weights_after_model: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OCRBenchmarkConfig":
        expanded = _expand_env_vars_with_defaults(data)
        return cls(
            dataset_id=str(expanded.get("dataset_id", "narawit16/thai-govern-test-ocr")),
            only_human_verified=bool(expanded.get("only_human_verified", True)),
            sample_size=max(1, int(expanded.get("sample_size", 100))),
            sample_seed=int(expanded.get("sample_seed", 42)),
            warmup_pages=max(0, int(expanded.get("warmup_pages", 2))),
            checkpoint_every_n=max(1, int(expanded.get("checkpoint_every_n", 20))),
            request_timeout_s=float(expanded.get("request_timeout_s", 300.0)),
            monitor_interval_s=max(0.1, float(expanded.get("monitor_interval_s", 0.5))),
            data_dir=str(expanded.get("data_dir", "./ocr_benchmark_data")),
            output_dir=str(expanded.get("output_dir", "./ocr_benchmark_outputs")),
            save_diff_images=bool(expanded.get("save_diff_images", True)),
            worst_k_images=max(1, int(expanded.get("worst_k_images", 10))),
            auto_git_commit=bool(expanded.get("auto_git_commit", False)),
            purge_weights_after_model=bool(expanded.get("purge_weights_after_model", True)),
        )


def load_ocr_config(config_path: str | Path) -> tuple[OCRBenchmarkConfig, dict[str, OCRModelSpec]]:
    """Load OCRBenchmarkConfig and ordered OCRModelSpec mapping from YAML or JSON."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"OCR config file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore

            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except ImportError as exc:
            sibling_json = path.with_suffix(".json")
            if sibling_json.exists():
                payload = json.loads(sibling_json.read_text(encoding="utf-8"))
            else:
                raise RuntimeError(
                    "PyYAML is required to load .yaml/.yml OCR configs when no sibling .json exists. "
                    "Install PyYAML (`pip install pyyaml`) or pass a .json config."
                ) from exc
    else:
        raise ValueError(f"Unsupported config format '{suffix}'. Use .yaml, .yml, or .json.")

    if not isinstance(payload, dict):
        raise ValueError("OCR config root must be a mapping.")

    bench_cfg = OCRBenchmarkConfig.from_dict(payload.get("benchmark", {}))
    raw_models = payload.get("models", [])
    models: dict[str, OCRModelSpec] = {}

    if isinstance(raw_models, list):
        for item in raw_models:
            spec = OCRModelSpec.from_dict(item)
            models[spec.name] = spec
    elif isinstance(raw_models, dict):
        for key, item in raw_models.items():
            merged = dict(item)
            merged.setdefault("name", key)
            spec = OCRModelSpec.from_dict(merged)
            models[spec.name] = spec
    else:
        raise ValueError("Config 'models' must be a list or mapping.")

    return bench_cfg, models


_BOOLEAN_VLLM_FLAGS = frozenset({
    "--trust-remote-code",
    "--enforce-eager",
    "--disable-log-requests",
    "--enable-prefix-caching",
})


def _parse_vllm_flag_tokens(tokens: list[str]) -> list[tuple[str, str | None]]:
    """Parse CLI tokens into ordered `(flag, value | None)` pairs."""
    parsed: list[tuple[str, str | None]] = []
    i = 0
    while i < len(tokens):
        tok = str(tokens[i])
        if tok.startswith("--"):
            if tok in _BOOLEAN_VLLM_FLAGS or i + 1 >= len(tokens) or str(tokens[i + 1]).startswith("--"):
                parsed.append((tok, None))
                i += 1
            else:
                parsed.append((tok, str(tokens[i + 1])))
                i += 2
        else:
            parsed.append((tok, None))
            i += 1
    return parsed


def merge_vllm_serve_args(base_args: list[str], override_args: list[str]) -> list[str]:
    """Overlay `override_args` onto `base_args` without creating duplicate flags."""
    if not override_args:
        return list(base_args)
    entries = _parse_vllm_flag_tokens(base_args)
    index_by_flag: dict[str, int] = {}
    for idx, (flag, _) in enumerate(entries):
        if flag.startswith("--"):
            index_by_flag[flag] = idx

    for flag, val in _parse_vllm_flag_tokens(override_args):
        if flag.startswith("--") and flag in index_by_flag:
            entries[index_by_flag[flag]] = (flag, val)
        else:
            if flag.startswith("--"):
                index_by_flag[flag] = len(entries)
            entries.append((flag, val))

    out: list[str] = []
    for flag, val in entries:
        out.append(flag)
        if val is not None:
            out.append(val)
    return out


def _load_structured_config(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore

            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except ImportError as exc:
            sibling_json = path.with_suffix(".json")
            if sibling_json.exists():
                payload = json.loads(sibling_json.read_text(encoding="utf-8"))
            else:
                raise RuntimeError(
                    "PyYAML is required to load .yaml/.yml configs when no sibling .json exists."
                ) from exc
    else:
        raise ValueError(f"Unsupported config format '{suffix}'.")
    if not isinstance(payload, dict):
        raise ValueError("Hardware profiles root must be a mapping.")
    return payload


def _apply_overlay_dict(spec: OCRModelSpec, overlay: dict[str, Any]) -> OCRModelSpec:
    if not overlay:
        return spec
    updated = replace(spec)
    if overlay.get("vllm_serve_args"):
        updated.vllm_serve_args = merge_vllm_serve_args(
            updated.vllm_serve_args,
            [str(x) for x in overlay["vllm_serve_args"]],
        )
    if "max_tokens" in overlay:
        updated.max_tokens = int(overlay["max_tokens"])
    if "concurrency" in overlay:
        updated.concurrency = max(1, int(overlay["concurrency"]))
    if "request_timeout_s" in overlay:
        updated.request_timeout_s = float(overlay["request_timeout_s"])
    if "base_url" in overlay:
        updated.base_url = str(_expand_env_vars_with_defaults(overlay["base_url"])).rstrip("/")
    if isinstance(overlay.get("engine_options"), dict):
        merged_opts = dict(updated.engine_options)
        merged_opts.update(overlay["engine_options"])
        updated.engine_options = merged_opts
    return updated


def apply_hardware_profile(
    models: dict[str, OCRModelSpec],
    profile_name: str,
    profiles_path: str | Path = "configs/hardware_profiles.yaml",
) -> dict[str, OCRModelSpec]:
    """Apply a declarative hardware profile overlay onto loaded model specs."""
    if not profile_name:
        return models
    path = Path(profiles_path)
    if not path.exists():
        sibling = path.with_suffix(".json")
        if sibling.exists():
            path = sibling
        elif profile_name in {"dgx-spark", "cpu"}:
            return {k: replace(v, hardware_profile=profile_name) for k, v in models.items()}
        else:
            raise FileNotFoundError(f"Hardware profiles file not found: {profiles_path}")

    root = _load_structured_config(path)
    profiles = root.get("profiles", root)
    if profile_name not in profiles:
        raise KeyError(f"Hardware profile '{profile_name}' not found. Available: {', '.join(profiles.keys())}")
    prof = profiles[profile_name] or {}
    eng_defaults = prof.get("engine_defaults", {}) or {}
    model_overrides = prof.get("model_overrides", {}) or {}

    out: dict[str, OCRModelSpec] = {}
    for name, spec in models.items():
        cur = replace(spec, hardware_profile=profile_name)
        cur = _apply_overlay_dict(cur, eng_defaults.get(cur.engine_type) or {})
        cur = _apply_overlay_dict(cur, model_overrides.get(cur.base_model_name or cur.name) or {})
        out[name] = cur
    return out


def normalize_instance_tag(instance_tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "-", instance_tag.strip()).strip("-")


def apply_instance_tag(models: dict[str, OCRModelSpec], instance_tag: str | None) -> dict[str, OCRModelSpec]:
    """Namespace model names (`<model>@<tag>`) for cross-machine Leaderboard comparison."""
    if not instance_tag:
        return models
    clean_tag = normalize_instance_tag(instance_tag)
    if not clean_tag:
        return models

    out: dict[str, OCRModelSpec] = {}
    for _, spec in models.items():
        base = spec.base_model_name or spec.name
        tagged_name = f"{base}@{clean_tag}"
        cur = replace(
            spec,
            name=tagged_name,
            base_model_name=base,
            instance_tag=clean_tag,
            display_name=f"{spec.display_name} [@{clean_tag}]" if f"[@{clean_tag}]" not in spec.display_name else spec.display_name,
        )
        if "--served-model-name" in cur.vllm_serve_args:
            cur.vllm_serve_args = merge_vllm_serve_args(cur.vllm_serve_args, ["--served-model-name", tagged_name])
        out[tagged_name] = cur
    return out
