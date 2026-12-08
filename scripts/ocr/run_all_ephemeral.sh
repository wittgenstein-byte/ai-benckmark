#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

ENV_FILE="${REPO_ROOT}/.env"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

HOST_UID="${HOST_UID:-$(id -u)}"
HOST_GID="${HOST_GID:-$(id -g)}"
DOCKER_GID="${DOCKER_GID:-$(stat -c '%g' /var/run/docker.sock 2>/dev/null || id -g)}"
export VLLM_DOCKER_IMAGE="${VLLM_DOCKER_IMAGE:-ocr-vllm-spark:latest}"

docker network inspect ocr-bench-net >/dev/null 2>&1 || docker network create ocr-bench-net >/dev/null

docker run --rm -it \
  -u "${HOST_UID}:${HOST_GID}" \
  --group-add "${DOCKER_GID}" \
  --security-opt no-new-privileges:true \
  --gpus all \
  --network ocr-bench-net \
  -e HOME=/tmp \
  -e USER=ocr \
  -e LOGNAME=ocr \
  -e XDG_CACHE_HOME=/tmp/.cache \
  -e OCR_DOCKER_NETWORK=ocr-bench-net \
  -e HOST_REPO_ROOT="${REPO_ROOT}" \
  --env-file "${ENV_FILE}" \
  -v "${REPO_ROOT}:/workspace" \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -w /workspace \
  ocr-pipelines-spark:latest \
  python3 run_ocr_benchmark.py \
    --config configs/ocr_models.yaml \
    --all-models \
    --sample-size 100 \
    --auto-git-commit
