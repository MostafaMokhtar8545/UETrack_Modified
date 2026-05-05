#!/usr/bin/env bash
set -e

export PYTHONPATH="/workspace:/workspace/lib/train:${PYTHONPATH:-}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"

cd /workspace

python tracking/create_default_local_file.py \
  --workspace_dir /workspace \
  --data_dir /data \
  --save_dir /workspace >/tmp/uetrack_local_setup.log 2>&1 || {
    cat /tmp/uetrack_local_setup.log
    exit 1
  }

exec "$@"
