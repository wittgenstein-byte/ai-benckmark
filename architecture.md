# Thai Government OCR & LLM Benchmark Architecture

## 1. System Overview

This repository houses two benchmark suites sharing host/GPU telemetry (`llm_benchmark/monitor.py`):

1. **Thai Government OCR Benchmark (`ocr_benchmark/`, `run_ocr_benchmark.py`)** — Ephemeral Pull → Run → Visualize → Commit → Purge evaluation suite for 10 Thai/English OCR & Vision-Language models against stratified `human_verified` pages from `narawit16/thai-govern-test-ocr`.
2. **Synthea Clinical LLM Benchmark (`llm_benchmark/`, `run_benchmark.py`, `synthea_etl.py`)** — Throughput, latency, and bottleneck benchmark for local/OpenAI-compatible LLMs.

This document focuses on the **OCR Benchmark architecture**, including its **multi-machine decoupling**, **Two-Track accuracy evaluation**, **Single-Page Latency vs. System Throughput rules**, and **Web UI Control Center**.

---

## 2. High-Level Architecture

```mermaid
flowchart TB
  subgraph Config["Catalog & Hardware Overlays"]
    MC["configs/ocr_models.yaml (.json)\n10 Models (hf_repo_id, revision, prompts)"]
    HP["configs/hardware_profiles.yaml (.json)\ndgx-spark, a2000-12gb, vram-24gb, vram-48gb+, cpu"]
  end

  subgraph Control["Orchestration & Lifecycle"]
    CLI["run_ocr_benchmark.py"]
    UI["ocr_benchmark/ui/server.py + static/index.html"]
    PRE["ocr_benchmark/preflight.py"]
    HW["ocr_benchmark/hardware.py"]
    RUN["ocr_benchmark/runner.py"]
    LCM["ocr_benchmark/lifecycle.py"]
  end

  subgraph Engines["OCR Engine Adapters (ocr_benchmark/engines.py)"]
    VLLM["VLLMVisionEngine / OpenThaiMarkdownEngine\n(Docker ocr-vllm-spark or external --no-docker)"]
    PIPE["Local Pipelines (Subprocess Isolated)\nTesseract, AksonOCR-Lite, Docling+EasyOCR, PaddleOCR"]
  end

  subgraph Eval["Two-Track Evaluation & Visual Artifacts"]
    DS["ocr_benchmark/dataset.py\n772 -> 100 Stratified Pages"]
    TP["ocr_benchmark/table_parser.py + normalize.py"]
    MT["ocr_benchmark/metrics.py + _editdist.py\nTrack 1 (CER/WER/F1) + Track 2 (TEDS/Grid) + p95 Speed"]
    VZ["ocr_benchmark/visualizer.py + bbox_overlay.py"]
    RP["ocr_benchmark/report.py + checkpoint.py"]
  end

  subgraph MultiNode["Cross-Machine Portability"]
    MG["ocr_benchmark/merge.py\n--export-run (.tar.gz) & --merge-runs"]
  end

  MC --> CLI
  HP --> CLI
  HW --> CLI
  CLI --> PRE
  CLI --> UI
  UI --> RUN
  CLI --> RUN
  DS --> RUN
  RUN --> LCM
  LCM --> VLLM
  RUN --> PIPE
  VLLM --> TP --> MT --> VZ --> RP
  PIPE --> TP
  RP --> MG
```

---

## 3. Repository & Module Map

| Path | Responsibility |
|---|---|
| `run_ocr_benchmark.py` | Main CLI entrypoint (`--preflight`, `--serve-ui`, `--re-evaluate`, `--export-run`, `--merge-runs`, `--hardware-profile`, `--instance-tag`, `--speed-mode`). |
| `configs/ocr_models.yaml` / `.json` | Single source of truth for the 10 OCR/VLM models (`tesseract5-tha`, `akson-ocr-lite`, `openthai-ocr-md-2.0`, `openthai-ocr-md-2.1`, `openthai-ocr-md-2.2`, `typhoon-ocr-2`, `qwen36-35b-a3b-vlm`, `docling-easyocr`, `paddleocr-ppocrv5-thai`, `openthai2.0-qwen3.8-27b`). |
| `configs/hardware_profiles.yaml` / `.json` | Declarative hardware overlays (`dgx-spark`, `a2000-12gb`, `vram-24gb`, `vram-48gb+`, `cpu`) merged at runtime via `--hardware-profile`. |
| `configs/ocr_models_a2000.yaml` / `.json` | Standalone RTX A2000 12GB config for `openthai-ocr-md-2.2`. |
| `ocr_benchmark/hardware.py` | Detects CPU architecture (`arm64`/`amd64`), host RAM, NVIDIA GPU name/driver, and `memory_mode` (`unified` vs. `discrete` vs. `cpu`). |
| `ocr_benchmark/config.py` | Dataclasses (`OCRBenchmarkConfig`, `OCRModelSpec`), `${VAR:-default}` env expansion, `merge_vllm_serve_args()`, `apply_hardware_profile()`, and `apply_instance_tag()`. |
| `ocr_benchmark/preflight.py` | Non-destructive readiness checks: disk space, GPU/Unified free memory vs. `min_free_mem_gb_for_bf16`, `ocr-vllm-spark:latest` CUDA + `vllm`/`transformers`/`huggingface_hub` version bounds, local engine imports, and HF repo/revision reachability. |
| `ocr_benchmark/dataset.py` | Loads `narawit16/thai-govern-test-ocr`, filters `gt_status == "human_verified"`, performs deterministic stratified sampling (`seed=42`, 100 pages), rebases portable image paths, computes manifest SHA-256 fingerprints, and manages persistent GT overrides. |
| `ocr_benchmark/lifecycle.py` | Manages per-model ephemeral caches (`pull_model_weights`), discrete/unified GPU memory clamping (`_clamp_vllm_args_to_available_memory`), `DockerModelOrchestrator` (`ocr-bench-vllm` container + `vllm_tied_patch` plugin install), and weight purging (`purge_model_weights`). |
| `ocr_benchmark/engines.py` | Async adapters for vLLM OpenAI Vision (`VLLMVisionEngine`, `OpenThaiMarkdownEngine`), `TesseractEngine`, `AksonOCREngine`, `DoclingEasyOCREngine`, `PaddleOCREngine`, and `MockOCREngine`. |
| `ocr_benchmark/runner.py` | Executes the ephemeral model loop, checkpointing, Two-Track evaluation, speed modes (`latency` / `throughput` / `both`), optional subprocess isolation (`--isolate-local-models`), and offline `--re-evaluate` / GT re-scoring. |
| `ocr_benchmark/table_parser.py` & `normalize.py` | Thai/markup normalization plus unified LaTeX/HTML/Markdown table parser, smart cell-merged flattener, adaptive row/col order matching, multi-level grid validity, and Zhang-Shasha TEDS. |
| `ocr_benchmark/metrics.py` & `_editdist.py` | Two-Track metrics (`CER`, `Word F1`, `Thai WER`, relocation-aware `TrueDel`/`Reloc`, `TEDS`, `p95` latency, `Pages/sec`) + Paired Bootstrap 95% CI, using `rapidfuzz` when installed and pure-stdlib DP fallback otherwise. |
| `ocr_benchmark/visualizer.py` & `bbox_overlay.py` | Generates character-level HTML diffs, PNG diff cards (`all_pages/` & `worst_10/`), and document bounding-box overlays (`annotated_pages/`). |
| `ocr_benchmark/checkpoint.py` & `report.py` | Crash-safe `fsync` `predictions.jsonl` appends, `checkpoints.json`, `commits_index.json`, `leaderboard.json`, and Two-Track `benchmark_report.md`. |
| `ocr_benchmark/merge.py` | `export_run_bundle()` (`.tar.gz`) and `merge_runs()` with manifest fingerprint verification, path rebasing, and mixed-hardware provenance reporting. |
| `ocr_benchmark/ui/server.py` & `static/index.html` | FastAPI + stdlib `ThreadingHTTPServer` fallback Web UI (4 tabs: Live Ephemeral, Leaderboard, Checkpoints/Commits, Visual Diff + Interactive GT Editor) protected by `OCR_UI_TOKEN`. |
| `docker/ocr/` & `scripts/ocr/` | Spark/amd64 Dockerfiles (`Dockerfile.vllm.spark`, `Dockerfile.pipelines.spark`), `docker-compose.ocr.yml`, `setup_dgx_spark.sh`, `setup_node.sh`, `run_all_ephemeral.sh`, and `connect_ocr_tunnel.ps1`. |

---

## 4. Ephemeral Model Lifecycle & Memory Safety

Each model executes sequentially to avoid GPU/RAM contention and disk exhaustion:

```mermaid
sequenceDiagram
  participant R as Runner (runner.py)
  participant L as Lifecycle (lifecycle.py)
  participant D as Docker (ocr-bench-vllm)
  participant C as Checkpoint / Report

  R->>R: Check hw.gpu_mem_free_gb >= min_free_mem_gb_for_bf16
  R->>L: pull_model_weights() -> ephemeral_cache/<model>/model
  alt vLLM model (container_group == vllm-spark)
    L->>L: Clamp --gpu-memory-utilization (discrete VRAM vs unified RAM)
    L->>D: docker run ocr-vllm-spark:latest (loopback/bridge + VLLM_API_KEY)
    L-->>R: Wait for /v1/models 200 OK
  else Local OCR pipeline (ocr-pipelines)
    R->>R: Optional subprocess isolation (--isolate-local-models)
  end
  R->>R: Warmup (excluded from metrics)
  R->>C: Phase 1: Evaluate 100 pages + fsync predictions.jsonl + checkpoints.json
  opt --speed-mode both
    R->>R: Phase 2: Separate max-concurrency System Throughput burst
  end
  R->>C: Render PNG/HTML diffs + annotated overlays + record_model_commit()
  R->>D: stop_container() (always in finally)
  R->>L: purge_model_weights()
```

### Key Hardware & Memory Rules
- **Unified Memory (`NVIDIA GB10` / DGX Spark)**: `memory_mode == "unified"` reads `/proc/meminfo` (`MemAvailable / MemTotal`), clamping `--gpu-memory-utilization` to `ratio * 0.90` (capped at `0.88`).
- **Discrete VRAM (`NVIDIA RTX A2000 12GB` / `tensor-node01`)**: `memory_mode == "discrete"` reads free VRAM directly from `nvidia-smi`, clamping to `gpu_mem_avail_ratio * 0.92` (capped at `0.92`) so busy host system RAM never throttles an idle discrete GPU.
- **Process Isolation**: When `--isolate-local-models` is enabled (automatic in Web UI runs), `docling-easyocr`, `paddleocr-ppocrv5-thai`, `akson-ocr-lite`, and `tesseract5-tha` run in short-lived child processes (`--_worker-single-model`) so all native/CUDA allocations are reclaimed by the OS immediately after each model completes.

---

## 5. Multi-Machine Decoupling & Merge Workflow

Models can be split across heterogeneous machines without duplicating model definitions:

1. **Worker Node Setup (`scripts/ocr/setup_node.sh`)**:
   - `--role full` — Full setup (builds `ocr-vllm-spark` + `ocr-pipelines-spark`, caches dataset, starts Web UI on `127.0.0.1`).
   - `--role vllm-worker` — Builds only `ocr-vllm-spark:latest` plus a lightweight `.venv-ocr` host runner (~2 minutes).
   - `--role pipelines-worker` — Builds only `ocr-pipelines-spark:latest`.
   - `--role host-venv` — Sets up `.venv-ocr` for `--no-docker` endpoints or offline merge/reporting.
2. **Hardware Profile Overlay & Instance Tagging**:
   - `--hardware-profile auto` maps `unified` → `dgx-spark`, `discrete <= 16.5 GB` → `a2000-12gb`, `<= 32.5 GB` → `vram-24gb`, `> 32.5 GB` → `vram-48gb+`.
   - `--instance-tag <tag>` (e.g. `--instance-tag a2000`) namespaces a run as `<model>@<tag>` to compare the exact same model across different GPUs in one Leaderboard.
3. **Export & Merge (`ocr_benchmark/merge.py`)**:
   - `--export-run <bundle.tar.gz>` packages `sample_manifest_100.json`, `leaderboard.json`, `commits_index.json`, `models/<slug>/`, and `diff_images/<slug>/`.
   - `--merge-runs <sources...> --run-id <target>` validates identical dataset manifest fingerprints (`compute_manifest_fingerprint`), rebases file paths onto the local workspace, recomputes Paired Bootstrap 95% CI, and flags `mixed_hardware: true` with a `GPU / Host` column and warning banner whenever multiple distinct GPUs are present.

---

## 6. Evaluation & Speed Benchmark Rules

### Two-Track Accuracy
- **Track 1 (Text Recognition)**: Normalizes Thai Unicode (`\u0e4d\u0e32` → `ำ`, removes zero-width chars/LaTeX/HTML wrappers), flattens tables with smart Thai cell-line joining and adaptive `row_major`/`col_major` ordering, and computes Micro `CER`, `Char Accuracy (%)`, `Word F1 (%)`, `Thai WER (%)`, and relocation-aware `True Deletions` vs. `Relocated Chars`.
- **Track 2 (Table Structure)**: Parses LaTeX/HTML/Markdown tables into a unified 2D grid and reports `TEDS`, `TEDS-Struct` (when GT contains tables), `Parse%`, `Render%`, `Grid-strict%`, `RowCons%`, and `Row Overflow`.

### Speed Benchmark Modes (`--speed-mode`)
- **`latency` (Default)**: Forces `concurrency=1` for every model to measure contention-free **Single-Page `p95` Latency** (`latency_p95_ms`, `ttft_p95_ms`).
- **`both`**: Executes Phase 1 at `concurrency=1` for accuracy + Single-Page `p95` Latency, then runs a separate Phase 2 saturation burst (`throughput_bench`) at each model's max `concurrency` on the already-loaded engine to measure **System Throughput (`Pages/sec`)**.
- **`throughput`**: Runs directly at max `concurrency` to measure maximum `Pages/sec`.

---

## 7. Security & Output Layout

### Security Boundaries
- `ocr-benchmark-ui` binds strictly to `127.0.0.1:${OCR_UI_PORT:-8080}` (access remotely via SSH port-forwarding in `scripts/ocr/connect_ocr_tunnel.ps1`).
- Non-empty `OCR_UI_TOKEN` (`X-UI-Token` / Bearer auth) and `VLLM_API_KEY` are auto-generated with `chmod 600` in `.env` and excluded from Docker build contexts via `.dockerignore`.
- Containers run as non-root `HOST_UID:HOST_GID` with `--security-opt no-new-privileges:true`.

### On-Disk Output Structure (`ocr_benchmark_outputs/<run_id>/`)
```text
ocr_benchmark_outputs/<run_id>/
├── sample_manifest_100.json
├── leaderboard.json
├── benchmark_report.md
├── commits_index.json
├── models/<model_slug>/
│   ├── predictions.jsonl
│   ├── checkpoints.json
│   └── speed_telemetry.json
└── diff_images/<model_slug>/
    ├── all_pages/*.png | *.html
    ├── annotated_pages/*.png
    └── worst_10/*.png | *.html
```
