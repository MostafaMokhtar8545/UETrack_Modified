FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    PYTHONWARNINGS=ignore \
    UETrack_WORKDIR=/workspace \
    PYTHONPATH=/workspace:/workspace/lib/train

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        ffmpeg \
        git \
        libglib2.0-0 \
        libgl1 \
        wget \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r /tmp/requirements.txt

COPY . /workspace
COPY docker/entrypoint.sh /usr/local/bin/uetrack-entrypoint

RUN chmod +x /usr/local/bin/uetrack-entrypoint \
    && python tracking/create_default_local_file.py \
        --workspace_dir /workspace \
        --data_dir /workspace/data \
        --save_dir /workspace

ENTRYPOINT ["uetrack-entrypoint"]
CMD ["bash"]
