#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPORT_DIR="${ROOT_DIR}/monitor/queue_reports"
INTERVAL_SECONDS="${QUEUE_REPORT_INTERVAL_SECONDS:-7200}"

mkdir -p "${REPORT_DIR}"

while true; do
  ts="$(date +%Y%m%d_%H%M%S)"
  json_path="${REPORT_DIR}/queue_report_${ts}.json"
  txt_path="${REPORT_DIR}/queue_report_latest.txt"

  /opt/conda/envs/mil/bin/python "${ROOT_DIR}/monitor/queue_status_report.py" > "${json_path}"

  {
    echo "Queue report generated at $(date '+%Y-%m-%d %H:%M:%S')"
    echo "JSON: ${json_path}"
    echo
    /opt/conda/envs/mil/bin/python - <<'PY' "${json_path}"
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text())
summary = data["summary"]
print(f"total={summary['total_experiments']} completed={summary['completed_experiments']} remaining={summary['remaining_experiments']}")
print(f"active_training={summary['active_training_processes']} active_open_logs={summary['active_tuning_logs']}")
print(f"memory={summary['memory_gib']}GiB/{summary['memory_limit_gib']}GiB")
print("gpus:")
for gpu in data["gpus"]:
    print(f"  gpu{gpu['gpu']}: {gpu['used_mib']}/{gpu['total_mib']} MiB util={gpu['util']}% temp={gpu['temp_c']}C")
print("open_logs:")
for item in data["open_logs"][:10]:
    print(f"  {item['log']}: {' | '.join(item['progress'])}")
PY
  } > "${txt_path}"

  sleep "${INTERVAL_SECONDS}"
done
