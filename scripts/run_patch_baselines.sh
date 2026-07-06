#!/bin/bash
set -euo pipefail

GPU="${1:-7}"

source /opt/conda/etc/profile.d/conda.sh
conda activate mil

python scripts/run_patch_baselines_queue.py \
  --gpu "${GPU}" \
  --log-dir baseline_logs/patch_only_queue \
  --skip-done
