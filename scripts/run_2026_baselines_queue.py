import os
import subprocess
import time
from pathlib import Path


PYTHON_BIN = "/opt/conda/envs/mil/bin/python"
DATA_ROOT = "/workspace/data"
LOG_DIR = Path(os.environ.get("PATCHCAPTION_2026_LOG_DIR", "baseline_logs/expanded_compare_queue"))
GPU_CANDIDATES = [
    int(gpu) for gpu in os.environ.get("PATCHCAPTION_2026_GPUS", "0,1,2,3,4,7").split(",") if gpu.strip()
]
MAX_PARALLEL_TASKS = int(os.environ.get("PATCHCAPTION_2026_MAX_PARALLEL", "6"))
NUM_WORKERS = int(os.environ.get("PATCHCAPTION_NUM_WORKERS", "2"))
CHECK_INTERVAL = int(os.environ.get("PATCHCAPTION_2026_CHECK_INTERVAL", "60"))

RECENT_SHARED_CONFIG_MODELS = [
    "MAMMOTHSurv",
    "PSMILSurv",
    "ACMILSurv",
]
CLASSIC_PER_CANCER_CONFIG_MODELS = [
    "PatchGCN",
    "TransMIL",
    "RRTMIL",
    "S4MIL",
]
CANCERS = ["KIRC", "LIHC", "LUAD", "LUSC"]

EXPERIMENTS = []
for model in RECENT_SHARED_CONFIG_MODELS:
    for cancer in CANCERS:
        EXPERIMENTS.append({"model": model, "cancer": cancer, "config": f"configs/{model}.yaml"})
for model in CLASSIC_PER_CANCER_CONFIG_MODELS:
    for cancer in CANCERS:
        EXPERIMENTS.append({"model": model, "cancer": cancer, "config": f"configs/{cancer}/{model}.yaml"})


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


def select_gpu(running):
    usage = gpu_memory_used()
    running_counts = {}
    for task in running:
        running_counts[task["gpu"]] = running_counts.get(task["gpu"], 0) + 1
    return min(GPU_CANDIDATES, key=lambda gpu: (running_counts.get(gpu, 0), usage.get(gpu, 10**9)))


def has_complete_result(log_path):
    return log_path.exists() and "Mean c-index:" in log_path.read_text(errors="ignore")


def latest_log(model, cancer):
    logs = sorted(LOG_DIR.glob(f"{model}_{cancer}_*.log"))
    return logs[-1] if logs else None


def pending_experiments():
    pending = []
    for exp in EXPERIMENTS:
        existing = latest_log(exp["model"], exp["cancer"])
        if existing is not None and has_complete_result(existing):
            print(f"[skip] {exp['model']} {exp['cancer']}: {existing}", flush=True)
            continue
        pending.append(exp)
    return pending


def start_task(exp, running):
    gpu = select_gpu(running)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{exp['model']}_{exp['cancer']}_GPU{gpu}_{timestamp}.log"

    env = os.environ.copy()
    env["PATCHCAPTION_DATA_ROOT"] = DATA_ROOT
    env["PATCHCAPTION_NUM_WORKERS"] = str(NUM_WORKERS)
    env["CUSTOM_CONFIG"] = exp["config"]

    cmd = [
        PYTHON_BIN,
        "main.py",
        "--gpu",
        str(gpu),
        "--cancer",
        exp["cancer"],
        "--model_name",
        exp["model"],
        "--config",
        exp["config"],
    ]

    handle = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env)
    return {**exp, "gpu": gpu, "log_path": log_path, "handle": handle, "proc": proc}


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pending = pending_experiments()
    running = []

    print("Expanded comparison baseline queue", flush=True)
    print(f"Experiments: pending={len(pending)} total={len(EXPERIMENTS)}", flush=True)
    print(
        "Models: "
        + " ".join(RECENT_SHARED_CONFIG_MODELS + CLASSIC_PER_CANCER_CONFIG_MODELS),
        flush=True,
    )
    print(f"GPUs: {GPU_CANDIDATES} max_parallel={MAX_PARALLEL_TASKS}", flush=True)

    while pending or running:
        while pending and len(running) < MAX_PARALLEL_TASKS:
            task = start_task(pending.pop(0), running)
            running.append(task)
            print(
                f"START pid={task['proc'].pid} model={task['model']} cancer={task['cancer']} "
                f"gpu={task['gpu']} log={task['log_path']}",
                flush=True,
            )
            time.sleep(5)

        still_running = []
        for task in running:
            returncode = task["proc"].poll()
            if returncode is None:
                still_running.append(task)
                continue
            task["handle"].close()
            print(
                f"DONE pid={task['proc'].pid} model={task['model']} cancer={task['cancer']} "
                f"returncode={returncode} log={task['log_path']}",
                flush=True,
            )
        running = still_running

        if pending or running:
            print(f"STATUS running={len(running)} pending={len(pending)}", flush=True)
            time.sleep(CHECK_INTERVAL)

    print("Expanded comparison baseline queue finished", flush=True)


if __name__ == "__main__":
    main()
