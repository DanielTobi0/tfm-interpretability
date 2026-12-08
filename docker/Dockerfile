# One image, two virtualenvs (main, limix). Build on any CUDA 12.8 Vast.ai template:
#   docker build -f docker/Dockerfile -t tfm-interp .
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev git build-essential rsync \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/tfm-interp
COPY pyproject.toml ./
COPY tfm_interp ./tfm_interp
COPY scripts ./scripts
COPY configs ./configs
COPY envs ./envs

RUN python3.12 -m venv /opt/venv-main \
    && /opt/venv-main/bin/pip install --upgrade pip \
    && /opt/venv-main/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128 \
    && /opt/venv-main/bin/pip install -r envs/main.txt

RUN python3.12 -m venv /opt/venv-limix \
    && /opt/venv-limix/bin/pip install --upgrade pip \
    && /opt/venv-limix/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 \
    && /opt/venv-limix/bin/pip install -r envs/limix.txt

# Tokens are passed at run time, never baked in:  -e HF_TOKEN=... -e TABPFN_TOKEN=...
ENV HF_HOME=/workspace/hf_cache
CMD ["bash"]
