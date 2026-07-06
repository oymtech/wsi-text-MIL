#!/bin/bash
set -u

cd /workspace/PatchCaption

LOG_FILE="tuning_logs3/run_spatial_baselines_queue.out"
WAIT_LOG="tuning_logs3/run_spatial_baselines_waiter.out"
PYTHON_BIN="/opt/conda/envs/mil/bin/python"
MEMORY_LIMIT_GIB="${RECENT_BASELINE_MEMORY_LIMIT_GIB:-29}"

mkdir -p tuning_logs3

echo "Recent baseline waiter started at $(date +'%Y-%m-%d %H:%M:%S')" >> "${WAIT_LOG}"
echo "Waiting for memory.current <= ${MEMORY_LIMIT_GIB}GiB before launching queue" >> "${WAIT_LOG}"

while true; do
    current_bytes=$(cat /sys/fs/cgroup/memory.current)
    current_gib=$(( current_bytes / 1024 / 1024 / 1024 ))
    active_count=$(ps -eo pid=,ppid=,cmd= | awk '
        /\/opt\/conda\/envs\/mil\/bin\/python main.py/ {
            pid=$1; ppid=$2; seen[pid]=ppid
        }
        END {
            count=0
            for (pid in seen) {
                if (!(seen[pid] in seen)) count++
            }
            print count+0
        }
    ')

    echo "$(date +'%Y-%m-%d %H:%M:%S') memory=${current_gib}GiB active_main=${active_count}" >> "${WAIT_LOG}"

    if [ "${current_gib}" -le "${MEMORY_LIMIT_GIB}" ]; then
        break
    fi

    sleep 120
done

echo "Launching recent/spatial baseline queue at $(date +'%Y-%m-%d %H:%M:%S')" >> "${WAIT_LOG}"

exec env SPATIAL_MAX_GLOBAL_TASKS=7 SPATIAL_NUM_WORKERS=2 \
    "${PYTHON_BIN}" -u scripts/run_spatial_baselines_queue.py > "${LOG_FILE}" 2>&1
