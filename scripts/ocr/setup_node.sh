#!/usr/bin/env bash
set -euo pipefail

# Role-based multi-machine setup for Thai OCR Benchmark
# Supports: --role full | vllm-worker | pipelines-worker | host-venv

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

ROLE="full"
VENV_DIR=".venv-ocr"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --role)
      ROLE="${2:-}"
      shift 2
      ;;
    --venv-dir)
      VENV_DIR="${2:-.venv-ocr}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash ./scripts/ocr/setup_node.sh [--role full|vllm-worker|pipelines-worker|host-venv] [--venv-dir .venv-ocr]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "${ROLE}" == "full" ]]; then
  exec bash "${SCRIPT_DIR}/setup_dgx_spark.sh"
fi

if [[ "${ROLE}" != "vllm-worker" && "${ROLE}" != "pipelines-worker" && "${ROLE}" != "host-venv" ]]; then
  echo "ERROR: Invalid --role '${ROLE}'. Use: full | vllm-worker | pipelines-worker | host-venv" >&2
  exit 1
fi

HOST_ARCH="$(uname -m)"
if [[ "${HOST_ARCH}" == "aarch64" || "${HOST_ARCH}" == "arm64" ]]; then
  DOCKER_PLATFORM="linux/arm64"
  CUDA_ARCH_ARG="12.1"
else
  DOCKER_PLATFORM="linux/amd64"
  CUDA_ARCH_ARG=""
fi

echo "=== setup_node.sh | role=${ROLE} | platform=${DOCKER_PLATFORM} ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader || true
fi

ENV_FILE="${REPO_ROOT}/.env"
touch "${ENV_FILE}"
chmod 600 "${ENV_FILE}"

ensure_env() {
  local key="$1"
  local val="$2"
  if ! grep -qE "^${key}=" "${ENV_FILE}"; then
    printf "%s=%s\n" "${key}" "${val}" >> "${ENV_FILE}"
  fi
}

gen_hex() {
  python3 -c "import secrets; print(secrets.token_hex(24))" 2>/dev/null || openssl rand -hex 24
}

ensure_env "VLLM_API_KEY" "$(gen_hex)"
ensure_env "OCR_UI_TOKEN" "$(gen_hex)"
ensure_env "DOCKER_PLATFORM" "${DOCKER_PLATFORM}"
ensure_env "VLLM_DOCKER_IMAGE" "ocr-vllm-spark:latest"

setup_host_venv() {
  echo "=== Setting up lightweight Python host runner venv (${VENV_DIR}) ==="
  python3 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --upgrade pip -q
  "${VENV_DIR}/bin/pip" install -q -c requirements.txt \
    httpx datasets rapidfuzz pythainlp pyyaml Pillow "huggingface_hub>=0.23.0" psutil
  echo "Host runner ready: source ${VENV_DIR}/bin/activate"
}

if [[ "${ROLE}" == "host-venv" ]]; then
  setup_host_venv
  exit 0
fi

if [[ "${ROLE}" == "vllm-worker" ]]; then
  VLLM_BASE="${BASE_VLLM_IMAGE:-vllm/vllm-openai:v0.32.0}"
  echo "=== Building ocr-vllm-spark:latest from ${VLLM_BASE} (${DOCKER_PLATFORM}) ==="
  DOCKER_BUILDKIT=1 docker build \
    --platform "${DOCKER_PLATFORM}" \
    -f docker/ocr/Dockerfile.vllm.spark \
    --build-arg "BASE_VLLM_IMAGE=${VLLM_BASE}" \
    --build-arg "CUDA_ARCH_LIST=${CUDA_ARCH_ARG}" \
    -t ocr-vllm-spark:latest .

  echo "Verifying CUDA and runtime versions inside ocr-vllm-spark:latest..."
  docker run --rm --gpus all ocr-vllm-spark:latest python3 -c \
    "import re, torch, vllm, transformers, huggingface_hub; print('vLLM:', vllm.__version__, 'transformers:', transformers.__version__, 'hf_hub:', huggingface_hub.__version__, 'CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(); mv=tuple(int(x or 0) for x in re.match(r'^v?(\d+)\.(\d+)(?:\.(\d+))?', vllm.__version__).groups()); assert (0,25,0)<=mv<(0,33,0)"

  setup_host_venv
  echo ""
  echo "Worker ready! Example run:"
  echo "  source ${VENV_DIR}/bin/activate"
  echo "  set -a && source .env && set +a"
  echo "  python3 run_ocr_benchmark.py --config configs/ocr_models.yaml --hardware-profile auto --preflight --models openthai-ocr-md-2.2"
  echo "  python3 run_ocr_benchmark.py --config configs/ocr_models.yaml --hardware-profile auto --instance-tag worker --models openthai-ocr-md-2.2 --export-run worker_bundle.tar.gz"
  exit 0
fi

if [[ "${ROLE}" == "pipelines-worker" ]]; then
  PYTORCH_BASE="${BASE_PYTORCH_IMAGE:-nvcr.io/nvidia/pytorch:25.12-py3}"
  echo "=== Building ocr-pipelines-spark:latest from ${PYTORCH_BASE} (${DOCKER_PLATFORM}) ==="
  DOCKER_BUILDKIT=1 docker build \
    --platform "${DOCKER_PLATFORM}" \
    -f docker/ocr/Dockerfile.pipelines.spark \
    --build-arg "BASE_PYTORCH_IMAGE=${PYTORCH_BASE}" \
    -t ocr-pipelines-spark:latest .
  exit 0
fi
