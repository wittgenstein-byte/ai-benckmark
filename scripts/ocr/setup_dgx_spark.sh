#!/usr/bin/env bash
set -euo pipefail

# Setup script for Thai OCR Benchmark (9 Models) on NVIDIA DGX Spark (aarch64)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

echo "=== [1/5] Checking Host Architecture & NVIDIA GB10 GPU ==="
uname -a
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found on host."
fi

df -h "${REPO_ROOT}"

echo ""
echo "=== [2/5] Preparing .env Configuration ==="
if [[ ! -f "${REPO_ROOT}/.env" ]]; then
  cat <<'EOF' > "${REPO_ROOT}/.env"
HF_TOKEN=
VLLM_API_KEY=EMPTY
VLLM_PORT=8000
OCR_UI_PORT=8080
VLLM_DOCKER_IMAGE=nvcr.io/nvidia/vllm:latest
EOF
  echo "Created .env template in ${REPO_ROOT}/.env (add HF_TOKEN if pulling gated Hugging Face models)."
else
  echo "Using existing ${REPO_ROOT}/.env"
fi

set -a
# shellcheck disable=SC1091
source "${REPO_ROOT}/.env"
set +a

mkdir -p ocr_benchmark_data ocr_benchmark_outputs

echo ""
echo "=== [3/5] Building DGX Spark (aarch64) Docker Images ==="
docker build -f docker/ocr/Dockerfile.vllm.spark \
  --build-arg "BASE_VLLM_IMAGE=${VLLM_DOCKER_IMAGE:-nvcr.io/nvidia/vllm:latest}" \
  -t ocr-vllm-spark:latest .

docker build -f docker/ocr/Dockerfile.pipelines.spark \
  -t ocr-pipelines-spark:latest .

echo ""
echo "=== [4/5] Caching 100 Stratified human_verified Pages ==="
docker run --rm \
  -v "${REPO_ROOT}:/workspace" \
  -w /workspace \
  --env-file "${REPO_ROOT}/.env" \
  ocr-pipelines-spark:latest \
  python3 run_ocr_benchmark.py --config configs/ocr_models.yaml --prepare-dataset-only

echo ""
echo "=== [5/5] Starting Web UI Control Center on Port ${OCR_UI_PORT:-8080} ==="
export VLLM_DOCKER_IMAGE="ocr-vllm-spark:latest"
docker compose -f docker/ocr/docker-compose.ocr.yml up -d

echo ""
echo "============================================================"
echo "OCR Benchmark UI is UP at http://localhost:${OCR_UI_PORT:-8080}"
echo "From Windows laptop, open tunnel:"
echo "  .\\scripts\\ocr\\connect_ocr_tunnel.ps1 -Target <user>@<dgx-spark-ip>"
echo "Or run all 9 models via CLI (ephemeral Pull->Run->Commit->Purge):"
echo "  ./scripts/ocr/run_all_ephemeral.sh"
echo "============================================================"
