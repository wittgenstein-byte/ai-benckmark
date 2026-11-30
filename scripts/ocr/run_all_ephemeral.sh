#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

export VLLM_DOCKER_IMAGE="${VLLM_DOCKER_IMAGE:-ocr-vllm-spark:latest}"

docker run --rm -it \
  --gpus all \
  --network host \
  --env-file "${REPO_ROOT}/.env" \
  -v "${REPO_ROOT}:/workspace" \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -w /workspace \
  ocr-pipelines-spark:latest \
  python3 run_ocr_benchmark.py \
    --config configs/ocr_models.yaml \
    --all-models \
    --sample-size 100 \
    --auto-git-commit
