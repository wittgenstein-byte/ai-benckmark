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
  WANT_ARCH="arm64"
else
  echo "WARNING: Host arch is '${HOST_ARCH}', expected 'aarch64' for NVIDIA DGX Spark."
  DOCKER_PLATFORM="linux/amd64"
  WANT_ARCH="amd64"
fi

DRIVER_MAJOR=0
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d '[:space:]')"
  DRIVER_MAJOR="${DRIVER_VERSION%%.*}"
  if ! [[ "${DRIVER_MAJOR}" =~ ^[0-9]+$ ]]; then
    DRIVER_MAJOR=0
  fi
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

set_env_var() {
  local key="$1"
  local val="$2"
  if grep -qE "^${key}=" "${ENV_FILE}"; then
    sed -i.bak "s|^${key}=.*|${key}=${val}|" "${ENV_FILE}" && rm -f "${ENV_FILE}.bak"
  else
    printf '%s=%s\n' "${key}" "${val}" >> "${ENV_FILE}"
  fi
}

get_env_var() {
  local key="$1"
  if grep -qE "^${key}=" "${ENV_FILE}"; then
    grep -E "^${key}=" "${ENV_FILE}" | tail -n1 | cut -d= -f2-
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
  current="$(get_env_var "${key}" || true)"
  if [[ -z "${current}" || "${current}" == "EMPTY" ]]; then
    local fresh
    fresh="$(generate_secret)"
    set_env_var "${key}" "${fresh}"
    echo "Generated strong random secret for ${key} in .env"
  fi
}

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"
DOCKER_GID="$(stat -c '%g' /var/run/docker.sock 2>/dev/null || id -g)"

ensure_env_var "HF_TOKEN" ""
ensure_env_var "VLLM_PORT" "8000"
ensure_env_var "OCR_UI_PORT" "8082"
ensure_env_var "HOST_UID" "${HOST_UID}"
ensure_env_var "HOST_GID" "${HOST_GID}"
ensure_env_var "DOCKER_GID" "${DOCKER_GID}"
set_env_var "HOST_REPO_ROOT" "${REPO_ROOT}"
ensure_strong_secret "VLLM_API_KEY"
ensure_strong_secret "OCR_UI_TOKEN"

# Auto-migrate stale .env values where VLLM_DOCKER_IMAGE was set to upstream nvcr.io/:latest
CURRENT_VLLM_RUNTIME="$(get_env_var "VLLM_DOCKER_IMAGE" || true)"
if [[ -z "${CURRENT_VLLM_RUNTIME}" || "${CURRENT_VLLM_RUNTIME}" == nvcr.io/* ]]; then
  set_env_var "VLLM_DOCKER_IMAGE" "ocr-vllm-spark:latest"
  if [[ -n "${CURRENT_VLLM_RUNTIME}" && "${CURRENT_VLLM_RUNTIME}" != "ocr-vllm-spark:latest" ]]; then
    echo "Migrated VLLM_DOCKER_IMAGE from '${CURRENT_VLLM_RUNTIME}' -> 'ocr-vllm-spark:latest' in .env"
  fi
fi

local_vllm_image_ok() {
  local img="$1"
  docker image inspect "${img}" >/dev/null 2>&1 || return 1
  docker run --rm --gpus all --entrypoint python3 "${img}" -c '
import re, torch, vllm
if not torch.cuda.is_available():
    raise SystemExit(1)
m = re.match(r"^v?(\d+)\.(\d+)(?:\.(\d+))?", getattr(vllm, "__version__", "0.0.0"))
ver = tuple(int(x or 0) for x in m.groups()) if m else (0, 0, 0)
raise SystemExit(0 if (0, 25, 0) <= ver < (0, 33, 0) else 1)
' >/dev/null 2>&1
}

CURRENT_BASE_VLLM="$(get_env_var "BASE_VLLM_IMAGE" || true)"
if [[ "${CURRENT_BASE_VLLM}" == "nvcr.io/nvidia/vllm:latest" || "${CURRENT_BASE_VLLM}" == *:cu130-nightly || "${CURRENT_BASE_VLLM}" == *:nightly || "${CURRENT_BASE_VLLM}" == *:latest ]]; then
  echo "Clearing stale/floating BASE_VLLM_IMAGE (${CURRENT_BASE_VLLM}) in .env."
  set_env_var "BASE_VLLM_IMAGE" ""
elif [[ -n "${CURRENT_BASE_VLLM}" ]] && docker image inspect "${CURRENT_BASE_VLLM}" >/dev/null 2>&1 && ! local_vllm_image_ok "${CURRENT_BASE_VLLM}"; then
  echo "Clearing incompatible cached BASE_VLLM_IMAGE (${CURRENT_BASE_VLLM}: failed CUDA or vLLM [0.25, 0.33) check)."
  set_env_var "BASE_VLLM_IMAGE" ""
fi
CURRENT_BASE_PYTORCH="$(get_env_var "BASE_PYTORCH_IMAGE" || true)"
if (( DRIVER_MAJOR > 0 && DRIVER_MAJOR < 595 )); then
  echo "Detected NVIDIA Driver major ${DRIVER_MAJOR} (< 595); ensuring CUDA images are compatible with Driver 580+."
  if [[ "${CURRENT_BASE_VLLM}" =~ :26\.0[2-9] ]]; then
    echo "Clearing incompatible BASE_VLLM_IMAGE (${CURRENT_BASE_VLLM}) for Driver ${DRIVER_MAJOR}."
    set_env_var "BASE_VLLM_IMAGE" ""
  fi
  if [[ "${CURRENT_BASE_PYTORCH}" =~ :26\.0[2-9] ]]; then
    echo "Clearing incompatible BASE_PYTORCH_IMAGE (${CURRENT_BASE_PYTORCH}) for Driver ${DRIVER_MAJOR}."
    set_env_var "BASE_PYTORCH_IMAGE" ""
  fi
fi

chmod 600 "${ENV_FILE}"

set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

image_supports_arch() {
  local img="$1"
  local want_arch="$2"
  local local_arch=""
  local_arch="$(docker image inspect --format '{{.Architecture}}' "${img}" 2>/dev/null || true)"
  if [[ -n "${local_arch}" ]]; then
    [[ "${local_arch}" == "${want_arch}" ]]
    return $?
  fi
  local manifest=""
  manifest="$(docker manifest inspect "${img}" 2>/dev/null || true)"
  if [[ -z "${manifest}" ]]; then
    return 1
  fi
  if echo "${manifest}" | grep -qE "\"architecture\"[[:space:]]*:[[:space:]]*\"${want_arch}\""; then
    return 0
  fi
  if ! echo "${manifest}" | grep -q '"manifests"'; then
    return 0
  fi
  return 1
}

resolve_arm64_image() {
  local label="$1"
  local configured="$2"
  local local_regex="$3"
  shift 3
  local candidates=("$@")

  if [[ -n "${configured}" && "${configured}" != "nvcr.io/nvidia/vllm:latest" ]]; then
    if image_supports_arch "${configured}" "${WANT_ARCH}"; then
      echo "${configured}"
      return 0
    fi
    echo "WARNING: Configured ${label}='${configured}' was not found for ${WANT_ARCH}; auto-probing alternatives..." >&2
  fi

  local local_img=""
  while IFS= read -r local_img; do
    [[ -z "${local_img}" ]] && continue
    if [[ "${local_img}" == *":<none>" ]]; then
      continue
    fi
    if image_supports_arch "${local_img}" "${WANT_ARCH}"; then
      echo "${local_img}"
      return 0
    fi
  done < <(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E "${local_regex}" || true)

  local cand=""
  for cand in "${candidates[@]}"; do
    if image_supports_arch "${cand}" "${WANT_ARCH}"; then
      echo "${cand}"
      return 0
    fi
  done

  return 1
}

PYTORCH_TAG_REGEX='^nvcr\.io/nvidia/pytorch:2(5\.|6\.0[12])'
VLLM_CANDIDATES=(
  "vllm/vllm-openai:v0.32.0-cu130"
  "vllm/vllm-openai:v0.31.0-cu130"
  "vllm/vllm-openai:v0.30.0-cu130"
  "vllm/vllm-openai:v0.32.1"
  "vllm/vllm-openai:v0.32.0"
  "vllm/vllm-openai:v0.32.0-aarch64"
  "vllm/vllm-openai:v0.31.0"
  "vllm/vllm-openai:v0.31.0-aarch64"
  "vllm/vllm-openai:v0.30.0"
  "vllm/vllm-openai:v0.30.0-aarch64"
  "vllm/vllm-openai:v0.29.0"
  "vllm/vllm-openai:v0.28.0"
  "vllm/vllm-openai:v0.27.0"
  "vllm/vllm-openai:v0.26.0"
  "nvcr.io/nvidia/vllm:26.01-py3"
)
PYTORCH_CANDIDATES=(
  "nvcr.io/nvidia/pytorch:26.01-py3"
  "nvcr.io/nvidia/pytorch:25.12-py3"
  "nvcr.io/nvidia/pytorch:25.11-py3"
  "nvcr.io/nvidia/pytorch:25.10-py3"
  "nvcr.io/nvidia/pytorch:25.09-py3"
  "python:3.12-bookworm"
)
if (( DRIVER_MAJOR > 0 && DRIVER_MAJOR < 595 )); then
  PYTORCH_TAG_REGEX='^nvcr\.io/nvidia/pytorch:2(5\.|6\.01)'
  PYTORCH_CANDIDATES=(
    "nvcr.io/nvidia/pytorch:25.12-py3"
    "nvcr.io/nvidia/pytorch:26.01-py3"
    "nvcr.io/nvidia/pytorch:25.11-py3"
    "nvcr.io/nvidia/pytorch:25.10-py3"
    "nvcr.io/nvidia/pytorch:25.09-py3"
    "python:3.12-bookworm"
  )
fi

add_vllm_candidate() {
  local cand="$1"
  [[ -z "${cand}" ]] && return 0
  local existing
  for existing in "${VLLM_BUILD_LIST[@]:-}"; do
    [[ "${existing}" == "${cand}" ]] && return 0
  done
  if image_supports_arch "${cand}" "${WANT_ARCH}"; then
    VLLM_BUILD_LIST+=("${cand}")
  fi
}

echo "Resolving compatible ${DOCKER_PLATFORM} base images..."
VLLM_BUILD_LIST=()
if [[ -n "${BASE_VLLM_IMAGE:-}" && "${BASE_VLLM_IMAGE}" != "nvcr.io/nvidia/vllm:latest" ]]; then
  add_vllm_candidate "${BASE_VLLM_IMAGE}"
fi
while IFS= read -r local_img; do
  [[ -z "${local_img}" || "${local_img}" == *":<none>" ]] && continue
  if local_vllm_image_ok "${local_img}"; then
    add_vllm_candidate "${local_img}"
  fi
done < <(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E '^vllm/vllm-openai:v0\.(2[6-9]|3[0-2])' || true)
for cand in "${VLLM_CANDIDATES[@]}"; do
  add_vllm_candidate "${cand}"
done

if (( ${#VLLM_BUILD_LIST[@]} == 0 )); then
  echo "ERROR: Could not find any ${DOCKER_PLATFORM} vLLM base image candidate." >&2
  echo "Hint: Set BASE_VLLM_IMAGE=vllm/vllm-openai:v0.32.0 (or :v0.31.0 / :v0.30.0) in ${ENV_FILE}." >&2
  exit 1
fi

if ! RESOLVED_PYTORCH_BASE="$(resolve_arm64_image \
  "BASE_PYTORCH_IMAGE" \
  "${BASE_PYTORCH_IMAGE:-}" \
  "${PYTORCH_TAG_REGEX}" \
  "${PYTORCH_CANDIDATES[@]}")"; then
  echo "ERROR: Could not find a ${DOCKER_PLATFORM} PyTorch/Python base image." >&2
  echo "Hint: Set BASE_PYTORCH_IMAGE=<valid_tag> in ${ENV_FILE}." >&2
  exit 1
fi

set_env_var "DOCKER_PLATFORM" "${DOCKER_PLATFORM}"
set_env_var "BASE_PYTORCH_IMAGE" "${RESOLVED_PYTORCH_BASE}"
set_env_var "VLLM_DOCKER_IMAGE" "ocr-vllm-spark:latest"
chmod 600 "${ENV_FILE}"

echo "  vLLM candidates    = ${VLLM_BUILD_LIST[*]}"
echo "  BASE_PYTORCH_IMAGE = ${RESOLVED_PYTORCH_BASE}"
echo "  VLLM_DOCKER_IMAGE  = ocr-vllm-spark:latest"

mkdir -p ocr_benchmark_data ocr_benchmark_outputs

echo ""
echo "=== [3/5] Building DGX Spark (${DOCKER_PLATFORM}) Docker Images ==="
RESOLVED_VLLM_BASE=""
for cand in "${VLLM_BUILD_LIST[@]}"; do
  echo "Attempting ocr-vllm-spark:latest build with BASE_VLLM_IMAGE=${cand}..."
  if ! DOCKER_BUILDKIT=1 docker build \
    --platform "${DOCKER_PLATFORM}" \
    -f docker/ocr/Dockerfile.vllm.spark \
    --build-arg "BASE_VLLM_IMAGE=${cand}" \
    -t ocr-vllm-spark:latest .; then
    echo "WARNING: Build failed with BASE_VLLM_IMAGE=${cand}; trying next candidate..." >&2
    continue
  fi
  echo "Verifying CUDA and runtime versions inside ocr-vllm-spark:latest..."
  if docker run --rm --gpus all ocr-vllm-spark:latest python3 -c "import re, torch, vllm, transformers, huggingface_hub; print('vLLM:', vllm.__version__, 'transformers:', transformers.__version__, 'hf_hub:', huggingface_hub.__version__, 'CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(); mv=tuple(int(x or 0) for x in re.match(r'^v?(\d+)\.(\d+)(?:\.(\d+))?', vllm.__version__).groups()); assert (0,25,0)<=mv<(0,33,0)"; then
    RESOLVED_VLLM_BASE="${cand}"
    break
  fi
  echo "WARNING: Candidate ${cand} failed runtime CUDA/version verification; trying next candidate..." >&2
done

if [[ -z "${RESOLVED_VLLM_BASE}" ]]; then
  echo "ERROR: No vLLM base image succeeded CUDA + vLLM [0.25, 0.33) + transformers>=5.14.1 verification on Driver ${DRIVER_MAJOR}." >&2
  echo "Hint: Set BASE_VLLM_IMAGE=<valid_tag> in ${ENV_FILE} and re-run." >&2
  exit 1
fi
set_env_var "BASE_VLLM_IMAGE" "${RESOLVED_VLLM_BASE}"
chmod 600 "${ENV_FILE}"
echo "  Verified BASE_VLLM_IMAGE = ${RESOLVED_VLLM_BASE}"

DOCKER_BUILDKIT=1 docker build \
  --platform "${DOCKER_PLATFORM}" \
  -f docker/ocr/Dockerfile.pipelines.spark \
  --build-arg "BASE_PYTORCH_IMAGE=${RESOLVED_PYTORCH_BASE}" \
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
docker compose --env-file "${ENV_FILE}" -f docker/ocr/docker-compose.ocr.yml up -d --force-recreate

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
