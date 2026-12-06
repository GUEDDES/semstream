#!/usr/bin/env bash
# Cloud GPU bootstrap and Phase P5 confirmatory queue launcher for semstream-study.
# Recommended hardware: 1x 24 GB Linux GPU (RTX 4090 / L4 / A10G / A100) + 50 GB disk.
# Usage:
#   1. Create git tag (e.g. prereg-v1.0) after OSF pre-registration deposit.
#   2. Copy `.env` with TEACHER_* settings (e.g. local vLLM/LM Studio or OpenAI API).
#   3. Run inside tmux:
#        bash scripts/setup_cloud_gpu.sh prereg-v1.0
set -euo pipefail

TAG="${1:-main}"
REPO_URL="https://github.com/GUEDDES/semstream.git"
WORKDIR="${WORKDIR:-$HOME/semstream-study}"

echo "=== [1/6] Checking GPU & system prerequisites ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== [2/6] Cloning / updating repository at ref=${TAG} ==="
if [ ! -d "${WORKDIR}/.git" ]; then
  git clone "${REPO_URL}" "${WORKDIR}"
fi
cd "${WORKDIR}"
git fetch --all --tags
git checkout "${TAG}"

echo "=== [3/6] Installing Python dependencies (GPU + stats extras) ==="
uv sync --extra gpu --extra stats

echo "=== [4/6] Fetching & building SemStream-Pairs v1 (if not already present) ==="
if [ ! -f "data/built/semstream_pairs_v1/manifest.json" ]; then
  uv run semstream data fetch --source all
  uv run semstream data build
fi

echo "=== [5/6] Verifying cryptographic pre-registration lock ==="
uv run semstream prereg check

echo "=== [6/6] Dry-run queue check (128 confirmatory GPU runs) ==="
uv run semstream queue --study configs/study/confirmatory.yaml --dry-run

cat <<'EOF'

Ready to launch confirmatory Phase P5!
Before running:
  1. Ensure `data/built/semstream_pairs_v1/gold_human.jsonl` is copied to this machine
     (or run `semstream eval` offline after the GPU queue finishes).
  2. Ensure `.env` defines TEACHER_BASE_URL / TEACHER_MODEL (and API key if remote) for Arm A3.
  3. Launch resumable queue inside tmux:
       tmux new -s semstream
       uv run semstream queue --study configs/study/confirmatory.yaml

After completion:
  uv run semstream report --study configs/study/confirmatory.yaml
  uv run semstream verify-claims paper
EOF
