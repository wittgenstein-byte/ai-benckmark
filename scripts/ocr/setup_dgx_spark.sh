#!/usr/bin/env bash
set -euo pipefail

# Hardened setup script for Thai OCR Benchmark (9 Models) on NVIDIA DGX Spark (aarch64)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

echo "=== [1/5] Checking Host Architecture & NVIDIA GB10 GPU ==="
HOST_ARCH="$(uname -m)"
uname -a
if [[ "${HOST_ARCH}" == "aarch64" || "${HOST_ARCH}" == "arm64" ]]; then
  DOCKER_PLATFORM="linux/arm64"
else
  echo "WARNING: Host arch is '${HOST_ARCH}', expected 'aarch64' for NVIDIA DGX Spark."
  DOCKER_PLATFORM="linux/amd64"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found on host."
fi

df -h "${REPO_ROOT}"

echo ""
echo "=== [2/5] Validating .dockerignore & Hardened .env Configuration ==="
if [[ ! -f "${REPO_ROOT}/.dockerignore" ]] || ! grep -qxF ".env" "${REPO_ROOT}/.dockerignore"; then
  echo "ERROR: .dockerignore must exist at repo root and exclude .env to prevent secret leakage into Docker build context." >&2
  exit 1
fi

ENV_FILE="${REPO_ROOT}/.env"
if [[ ! -f "${ENV_FILE}" ]]; then
  touch "${ENV_FILE}"
  echo "Created ${ENV_FILE}"
fi

generate_secret() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 24
  else
    python3 -c "import secrets; print(secrets.token_hex(24))"
  fi
}

ensure_env_var() {
  local key="$1"
  local default_val="$2"
  if ! grep -qE "^${key}=" "${ENV_FILE}"; then
    printf '%s=%s\n' "${key}" "${default_val}" >> "${ENV_FILE}"
  fi
}

ensure_strong_secret() {
  local key="$1"
  local current=""
  if grep -qE "^${key}=" "${ENV_FILE}"; then
    current="$(grep -E "^${key}=" "${ENV_FILE}" | tail -n1 | cut -d= -f2-)"
  fi
  if [[ -z "${current}" || "${current}" == "EMPTY" ]]; then
    local fresh
    fresh="$(generate_secret)"
    if grep -qE "^${key}=" "${ENV_FILE}"; then
      sed -i.bak "s|^${key}=.*|${key}=${fresh}|" "${ENV_FILE}" && rm -f "${ENV_FILE}.bak"
    else
      printf '%s=%s\n' "${key}" "${fresh}" >> "${ENV_FILE}"
    fi
    echo "Generated strong random secret for ${key} in .env"
  fi
}

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"
DOCKER_GID="$(stat -c '%g' /var/run/docker.sock 2>/dev/null || id -g)"

ensure_env_var "HF_TOKEN" ""
ensure_env_var "VLLM_PORT" "8000"
ensure_env_var "OCR_UI_PORT" "8080"
ensure_env_var "VLLM_DOCKER_IMAGE" "nvcr.io/nvidia/vllm:latest"
ensure_env_var "HOST_UID" "${HOST_UID}"
ensure_env_var "HOST_GID" "${HOST_GID}"
ensure_env_var "DOCKER_GID" "${DOCKER_GID}"
ensure_strong_secret "VLLM_API_KEY"
ensure_strong_secret "OCR_UI_TOKEN"

chmod 600 "${ENV_FILE}"

set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

mkdir -p ocr_benchmark_data ocr_benchmark_outputs

echo ""
echo "=== [3/5] Building DGX Spark (${DOCKER_PLATFORM}) Docker Images ==="
DOCKER_BUILDKIT=1 docker build \
  --platform "${DOCKER_PLATFORM}" \
  -f docker/ocr/Dockerfile.vllm.spark \
  --build-arg "BASE_VLLM_IMAGE=${VLLM_DOCKER_IMAGE:-nvcr.io/nvidia/vllm:latest}" \
  -t ocr-vllm-spark:latest .

DOCKER_BUILDKIT=1 docker build \
  --platform "${DOCKER_PLATFORM}" \
  -f docker/ocr/Dockerfile.pipelines.spark \
  -t ocr-pipelines-spark:latest .

echo "Built image architectures:"
docker image inspect --format '  ocr-vllm-spark:latest -> {{.Os}}/{{.Architecture}}' ocr-vllm-spark:latest
docker image inspect --format '  ocr-pipelines-spark:latest -> {{.Os}}/{{.Architecture}}' ocr-pipelines-spark:latest

echo ""
echo "=== [4/5] Caching 100 Stratified human_verified Pages (Non-Root ${HOST_UID}:${HOST_GID}) ==="
docker run --rm \
  -u "${HOST_UID}:${HOST_GID}" \
  -e HOME=/tmp \
  -e XDG_CACHE_HOME=/tmp/.cache \
  --security-opt no-new-privileges:true \
  -v "${REPO_ROOT}:/workspace" \
  -w /workspace \
  --env-file "${ENV_FILE}" \
  ocr-pipelines-spark:latest \
  python3 run_ocr_benchmark.py --config configs/ocr_models.yaml --prepare-dataset-only

echo ""
echo "=== [5/5] Starting Web UI Control Center (Bound strictly to 127.0.0.1:${OCR_UI_PORT:-8080}) ==="
export VLLM_DOCKER_IMAGE="ocr-vllm-spark:latest"
docker compose -f docker/ocr/docker-compose.ocr.yml up -d

echo ""
echo "============================================================"
echo "OCR Benchmark UI is UP at http://127.0.0.1:${OCR_UI_PORT:-8080}"
echo "Security Controls Active:"
echo "  - Web UI & vLLM ports bound strictly to 127.0.0.1 / internal bridge network"
echo "  - Non-root execution UID:GID = ${HOST_UID}:${HOST_GID}"
echo "  - API/UI Auth Tokens generated in .env (chmod 600)"
echo ""
echo "To inspect your UI Token on DGX Spark:"
echo "  grep ^OCR_UI_TOKEN .env"
echo "From Windows laptop, open SSH tunnel:"
echo "  .\\scripts\\ocr\\connect_ocr_tunnel.ps1 -Target <user>@<dgx-spark-ip>"
echo "Or run all 9 models via CLI (ephemeral Pull->Run->Commit->Purge):"
echo "  ./scripts/ocr/run_all_ephemeral.sh"
echo "============================================================"
