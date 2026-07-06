import os
import subprocess
import time
from pathlib import Path


PYTHON_BIN = "/opt/conda/envs/mil/bin/python"
DATA_ROOT = "/workspace/data"
LOG_DIR = Path("tuning_logs3")
GPU_CANDIDATES = [6, 7]

MAX_GLOBAL_TASKS = int(os.environ.get("SPATIAL_MAX_GLOBAL_TASKS", "7"))
NUM_WORKERS = int(os.environ.get("SPATIAL_NUM_WORKERS", "2"))
CHECK_INTERVAL = int(os.environ.get("SPATIAL_CHECK_INTERVAL", "60"))

EXPERIMENTS = []
for cancer in ["KIRC", "LUAD", "LUSC", "LIHC"]:
    EXPERIMENTS.append(
        {"model": "PatchGCN", "cancer": cancer, "config": f"configs/{cancer}/PatchGCN.yaml"}
    )
    for model in [
        "ACMILSurv",
        "SAMMILSurv",
        "SMMILeSurv",
        "MGTransSurv",
        "MAMMOTHSurv",
        "ProtoMILSurv",
        "MHIMSurv",
        "CAMILSurv",
        "ClusterSparseMILSurv",
        "NNMILSurv",
    ]:
        EXPERIMENTS.append(
            {"model": model, "cancer": cancer, "config": f"configs/{model}.yaml"}
        )


def gpu_memory_used():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    usage = {}
    for line in output.strip().splitlines():
        idx, mem = [part.strip() for part in line.split(",")]
        usage[int(idx)] = int(mem)
    return usage


def select_best_gpu():
    usage = gpu_memory_used()
    return min(GPU_CANDIDATES, key=lambda gpu: usage.get(gpu, 10**9))


def current_memory():
    current = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
    limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    limit_text = "max" if limit == "max" else f"{int(limit) / 1024**3:.1f}GiB"
    return f"{current / 1024**3:.1f}GiB/{limit_text}"


def global_training_count():
    output = subprocess.check_output(["ps", "-eo", "pid=,ppid=,cmd="], text=True)
    matches = {}
    for line in output.splitlines():
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3:
            continue
        pid_text, ppid_text, cmd = parts
        if f"{PYTHON_BIN} main.py" not in cmd:
            continue
        matches[int(pid_text)] = int(ppid_text)
    return sum(1 for ppid in matches.values() if ppid not in matches)


def log_exists(exp):
    pattern = f"{exp['model']}_{exp['cancer']}_*.log"
    return bool(list(LOG_DIR.glob(pattern)))


def start_task(exp):
    gpu_id = select_best_gpu()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"{exp['model']}_{exp['cancer']}_spatial_GPU{gpu_id}_{timestamp}.log"

    env = os.environ.copy()
    env["PATCHCAPTION_DATA_ROOT"] = DATA_ROOT
    env["PATCHCAPTION_NUM_WORKERS"] = str(NUM_WORKERS)
    env["CUSTOM_CONFIG"] = exp["config"]

    cmd = [
        PYTHON_BIN,
        "main.py",
        "--gpu",
        str(gpu_id),
        "--cancer",
        exp["cancer"],
        "--model_name",
        exp["model"],
        "--config",
        exp["config"],
    ]

    handle = open(log_file, "w")
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env)
    return {**exp, "proc": proc, "log_file": log_file, "log_handle": handle, "gpu": gpu_id}


def main():
    LOG_DIR.mkdir(exist_ok=True)
    pending = [exp for exp in EXPERIMENTS if not log_exists(exp)]
    running = []
    completed = []

    print("=" * 40, flush=True)
    print("Spatial baseline queue", flush=True)
    print(f"Experiments: {len(pending)} pending / {len(EXPERIMENTS)} total", flush=True)
    print(
        "Models: PatchGCN ACMILSurv SAMMILSurv SMMILeSurv MGTransSurv "
        "MAMMOTHSurv ProtoMILSurv MHIMSurv CAMILSurv ClusterSparseMILSurv NNMILSurv",
        flush=True,
    )
    print(f"Max global main.py tasks: {MAX_GLOBAL_TASKS}", flush=True)
    print(f"DataLoader workers per task: {NUM_WORKERS}", flush=True)
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("=" * 40, flush=True)

    while pending or running:
        while pending and global_training_count() < MAX_GLOBAL_TASKS:
            exp = pending.pop(0)
            task = start_task(exp)
            running.append(task)
            print(
                f"START pid={task['proc'].pid} model={task['model']} cancer={task['cancer']} "
                f"gpu={task['gpu']} log={task['log_file']}",
                flush=True,
            )
            time.sleep(5)

        still_running = []
        for task in running:
            returncode = task["proc"].poll()
            if returncode is None:
                still_running.append(task)
                continue
            task["log_handle"].close()
            completed.append(task)
            print(
                f"DONE pid={task['proc'].pid} model={task['model']} cancer={task['cancer']} "
                f"returncode={returncode} log={task['log_file']}",
                flush=True,
            )

        running = still_running
        if pending or running:
            print(
                f"STATUS running={len(running)} pending={len(pending)} completed={len(completed)} "
                f"global_active={global_training_count()} memory={current_memory()}",
                flush=True,
            )
            time.sleep(CHECK_INTERVAL)

    print("=" * 40, flush=True)
    print(f"Spatial baselines finished at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"Results: grep 'Mean c-index:' {LOG_DIR}/PatchGCN_*_spatial_*.log", flush=True)
    print("=" * 40, flush=True)


if __name__ == "__main__":
    main()
