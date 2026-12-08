#!/usr/bin/env bash
# Set up a fresh Vast.ai box (nvidia/cuda:12.8 ubuntu24.04 image) without Docker-in-Docker.
# Creates /opt/venv-main and /opt/venv-limix like docker/Dockerfile does.
#   bash docker/box_setup.sh
set -euo pipefail
cd /workspace/tfm-interp
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git build-essential rsync curl >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12  # uv-managed Python; the base image's Python version does not matter

uv venv -q -p python3.12 /opt/venv-main
VIRTUAL_ENV=/opt/venv-main uv pip install -q torch --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=/opt/venv-main uv pip install -q -r envs/main.txt
echo "main env ready"

uv venv -q -p python3.12 /opt/venv-limix
VIRTUAL_ENV=/opt/venv-limix uv pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=/opt/venv-limix uv pip install -q -r envs/limix.txt
echo "limix env ready"
