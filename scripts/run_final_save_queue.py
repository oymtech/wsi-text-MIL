import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = os.environ.get("PATCHCAPTION_PYTHON", "/opt/conda/envs/mil/bin/python")
DATA_ROOT = os.environ.get("PATCHCAPTION_DATA_ROOT", "/workspace/data")
RUN_DIR = ROOT / os.environ.get("PATCHCAPTION_FINAL_SAVE_DIR", "final_weight_runs")
LOG_DIR = RUN_DIR / "logs"
CONFIG_DIR = RUN_DIR / "configs"
MANIFEST_PATH = RUN_DIR / "task_manifest.tsv"

GPU_CANDIDATES = [
    int(gpu)
    for gpu in os.environ.get("PATCHCAPTION_FINAL_GPUS", "0,1,2,3,4,5,6,7").split(",")
    if gpu.strip()
]
MAX_PARALLEL_TASKS = int(os.environ.get("PATCHCAPTION_FINAL_MAX_PARALLEL", "4"))
NUM_WORKERS = int(os.environ.get("PATCHCAPTION_NUM_WORKERS", "2"))
CHECK_INTERVAL = int(os.environ.get("PATCHCAPTION_FINAL_CHECK_INTERVAL", "60"))
GPU_FREE_MEMORY_THRESHOLD_MIB = int(
    os.environ.get("PATCHCAPTION_FINAL_GPU_FREE_THRESHOLD_MIB", "1200")
)
SKIP_COMPLETE_LOGS = os.environ.get("PATCHCAPTION_FINAL_SKIP_COMPLETE", "0") == "1"

CANCERS = ["KIRC", "LIHC", "LUAD", "LUSC"]

OUR_METHODS = [
    "MambaMILv2",
    "CaptionMambaMILv2",
    "PatchCaption",
    "PatchCaptionProtoSurv",
]

COMPARISON_METHODS = [
    "GatedABMIL",
    "DSMILSurv",
    "PatchGCN",
    "TransMIL",
    "S4MIL",
    "RRTMIL",
    "ACMILSurv",
    "LinMILSurv",
    "PTCMILSurv",
    "MoMILSurv",
    "ASMILSurv",
    "MAMMOTHSurv",
    "PSMILSurv",
]

REFERENCE_METHODS = [
    "MeanMIL",
    "MaxMIL",
]

ORDERED_MODELS = OUR_METHODS + COMPARISON_METHODS + REFERENCE_METHODS


def build_experiments():
    experiments = []
    order = 1
    for model in ORDERED_MODELS:
        for cancer in CANCERS:
            experiments.append(
                {
                    "order": order,
                    "model": model,
                    "cancer": cancer,
                    "source_config": resolve_source_config(model, cancer),
                }
            )
            order += 1
    return experiments


def resolve_source_config(model, cancer):
    cancer_config = ROOT / "configs" / cancer / f"{model}.yaml"
    shared_config = ROOT / "configs" / f"{model}.yaml"
    if cancer_config.exists():
        return cancer_config
    if shared_config.exists():
        return shared_config
    raise FileNotFoundError(f"No config found for {model} {cancer}")


def load_yaml(path):
    with path.open("r") as handle:
        return yaml.safe_load(handle)


def write_run_config(exp):
    cfg = load_yaml(exp["source_config"])
    cfg.setdefault("training", {})["save_model"] = True
    cfg["final_weight_run"] = {
        "source_config": str(exp["source_config"].relative_to(ROOT)),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "save_model": True,
        "queue_order": exp["order"],
    }

    run_config = CONFIG_DIR / f"{exp['order']:03d}_{exp['model']}_{exp['cancer']}.yaml"
    with run_config.open("w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=False)
    return run_config, cfg


def gpu_memory_used():
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception as exc:
        print(f"[warn] failed to query nvidia-smi: {exc}", flush=True)
        return {gpu: 0 for gpu in GPU_CANDIDATES}

    usage = {}
    for line in output.strip().splitlines():
        idx, mem = [part.strip() for part in line.split(",")]
        usage[int(idx)] = int(mem)
    return usage


def select_gpu(running):
    usage = gpu_memory_used()
    running_gpus = {task["gpu"] for task in running}
    free_gpus = [
        gpu
        for gpu in GPU_CANDIDATES
        if gpu not in running_gpus and usage.get(gpu, 10**9) <= GPU_FREE_MEMORY_THRESHOLD_MIB
    ]
    if free_gpus:
        return min(free_gpus, key=lambda gpu: usage.get(gpu, 10**9))

    unused_candidates = [gpu for gpu in GPU_CANDIDATES if gpu not in running_gpus]
    if unused_candidates:
        return min(unused_candidates, key=lambda gpu: usage.get(gpu, 10**9))

    return None


def has_complete_result(log_path):
    return log_path.exists() and "Mean c-index:" in log_path.read_text(errors="ignore")


def latest_log(model, cancer):
    logs = sorted(LOG_DIR.glob(f"*_{model}_{cancer}_GPU*.log"))
    return logs[-1] if logs else None


def pending_experiments(experiments):
    pending = []
    for exp in experiments:
        existing = latest_log(exp["model"], exp["cancer"])
        if SKIP_COMPLETE_LOGS and existing is not None and has_complete_result(existing):
            print(f"[skip] {exp['model']} {exp['cancer']}: {existing}", flush=True)
            continue
        pending.append(exp)
    return pending


def write_manifest(experiments):
    with MANIFEST_PATH.open("w") as handle:
        handle.write("order\tmodel\tcancer\tsource_config\n")
        for exp in experiments:
            handle.write(
                f"{exp['order']}\t{exp['model']}\t{exp['cancer']}\t"
                f"{exp['source_config'].relative_to(ROOT)}\n"
            )


def start_task(exp, running):
    gpu = select_gpu(running)
    if gpu is None:
        return None

    run_config, cfg = write_run_config(exp)
    l1_reg_weight = cfg.get("training", {}).get("l1_reg_weight", 1e-5)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / (
        f"{exp['order']:03d}_{exp['model']}_{exp['cancer']}_GPU{gpu}_{timestamp}.log"
    )

    env = os.environ.copy()
    env["PATCHCAPTION_DATA_ROOT"] = DATA_ROOT
    env["PATCHCAPTION_NUM_WORKERS"] = str(NUM_WORKERS)
    env["CUSTOM_CONFIG"] = str(run_config)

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
        str(run_config),
        "--l1_reg_weight",
        str(l1_reg_weight),
    ]

    handle = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=env,
    )
    return {
        **exp,
        "gpu": gpu,
        "run_config": run_config,
        "log_path": log_path,
        "handle": handle,
        "proc": proc,
    }


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    experiments = build_experiments()
    write_manifest(experiments)
    pending = pending_experiments(experiments)
    running = []

    print("PatchCaption final weight-saving queue", flush=True)
    print(f"Run dir: {RUN_DIR}", flush=True)
    print(f"Total experiments: {len(experiments)} pending={len(pending)}", flush=True)
    print(f"Models in order: {' '.join(ORDERED_MODELS)}", flush=True)
    print(
        f"GPUs: {GPU_CANDIDATES} max_parallel={MAX_PARALLEL_TASKS} "
        f"num_workers={NUM_WORKERS}",
        flush=True,
    )
    print("Checkpoints: saved_models/<cancer>/<model>/<fold>.pth", flush=True)

    while pending or running:
        launched = False
        while pending and len(running) < MAX_PARALLEL_TASKS:
            task = start_task(pending[0], running)
            if task is None:
                break
            pending.pop(0)
            running.append(task)
            launched = True
            print(
                f"START pid={task['proc'].pid} order={task['order']:03d} "
                f"model={task['model']} cancer={task['cancer']} gpu={task['gpu']} "
                f"log={task['log_path']}",
                flush=True,
            )
            time.sleep(3)

        still_running = []
        for task in running:
            returncode = task["proc"].poll()
            if returncode is None:
                still_running.append(task)
                continue

            task["handle"].close()
            status = "DONE" if returncode == 0 else "FAILED"
            print(
                f"{status} pid={task['proc'].pid} order={task['order']:03d} "
                f"model={task['model']} cancer={task['cancer']} returncode={returncode} "
                f"log={task['log_path']}",
                flush=True,
            )
        running = still_running

        if pending or running:
            print(f"STATUS running={len(running)} pending={len(pending)}", flush=True)
            time.sleep(3 if launched else CHECK_INTERVAL)

    print("Final weight-saving queue finished", flush=True)


if __name__ == "__main__":
    main()
