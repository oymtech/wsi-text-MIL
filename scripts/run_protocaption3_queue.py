import os
import subprocess
import time
from pathlib import Path
from copy import deepcopy

import yaml


MODEL = "PatchCaptionProtoSurv"
CANCERS = ["KIRC", "LUAD", "LUSC", "LIHC"]

PYTHON_BIN = "/opt/conda/envs/mil/bin/python"
DATA_ROOT = "/workspace/data"
LOG_DIR = Path("tuning_logs3")
GPU_CANDIDATES = [
    int(gpu.strip())
    for gpu in os.environ.get("PATCHCAPTION_GPUS", "0,1,2,3,4,5,6,7").split(",")
    if gpu.strip()
]

MAX_PARALLEL_TASKS = int(os.environ.get("PATCHCAPTION_MAX_PARALLEL", "4"))
MAX_TASKS_PER_GPU = int(os.environ.get("PATCHCAPTION_MAX_TASKS_PER_GPU", "1"))
NUM_WORKERS = int(os.environ.get("PATCHCAPTION_NUM_WORKERS", "2"))
CHECK_INTERVAL = int(os.environ.get("PATCHCAPTION_CHECK_INTERVAL", "60"))
PRESET = os.environ.get("PATCHCAPTION_QUEUE_PRESET", "defaults")
GLOBAL_SLOTS = os.environ.get("PATCHCAPTION_GLOBAL_SLOTS", "0") == "1"
SKIP_EXISTING = os.environ.get("PATCHCAPTION_SKIP_EXISTING", "1") == "1"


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


def global_training_gpus():
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,cmd="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return {}

    matches = {}
    for line in output.splitlines():
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3:
            continue
        pid_text, ppid_text, cmd = parts
        if "main.py" not in cmd or "--model_name PatchCaptionProtoSurv" not in cmd:
            continue
        tokens = cmd.split()
        if "--gpu" not in tokens:
            continue
        gpu_index = tokens.index("--gpu") + 1
        if gpu_index >= len(tokens):
            continue
        matches[int(pid_text)] = {
            "ppid": int(ppid_text),
            "gpu": int(tokens[gpu_index]),
        }

    # DataLoader workers inherit the same command line; count only top-level
    # training processes whose parent is not another matched training process.
    return {
        pid: row["gpu"]
        for pid, row in matches.items()
        if row["ppid"] not in matches
    }


def active_gpu_counts(running):
    counts = {gpu: 0 for gpu in GPU_CANDIDATES}
    global_gpus = global_training_gpus()
    for gpu in global_gpus.values():
        if gpu in counts:
            counts[gpu] += 1

    for task in running:
        if (
            task["proc"].poll() is None
            and task["proc"].pid not in global_gpus
            and task["gpu"] in counts
        ):
            counts[task["gpu"]] += 1
    return counts


def select_best_gpu(running):
    usage = gpu_memory_used()
    counts = active_gpu_counts(running)
    available = [
        gpu for gpu in GPU_CANDIDATES if counts.get(gpu, 0) < MAX_TASKS_PER_GPU
    ]
    if not available:
        return None
    return min(available, key=lambda gpu: (counts.get(gpu, 0), usage.get(gpu, 10**9)))


def config_tag(config_path):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return model_tag(cfg)


def model_tag(cfg):
    model_cfg = cfg["model"]
    return (
        f"pw{model_cfg.get('proto_weight', 'default')}_"
        f"pcw{model_cfg.get('proto_contrast_weight', 'default')}_"
        f"ps{model_cfg.get('proto_scale', 'default')}"
    )


def write_temp_config(cancer, base_config, overrides):
    with open(base_config, "r") as f:
        cfg = yaml.safe_load(f)

    cfg = deepcopy(cfg)
    cfg["model"].update(overrides)

    temp_dir = Path("configs") / cancer / "tuning_temp3"
    temp_dir.mkdir(exist_ok=True)
    tag = model_tag(cfg)
    temp_config = temp_dir / f"{MODEL}_{tag}.yaml"

    with open(temp_config, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    return str(temp_config), tag


def current_memory():
    try:
        current = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        limit_text = "max" if limit == "max" else f"{int(limit) / 1024**3:.1f}GiB"
        return f"{current / 1024**3:.1f}GiB/{limit_text}"
    except OSError:
        return "unknown"


def global_training_count():
    if not GLOBAL_SLOTS:
        return 0
    return len(global_training_gpus())


def start_task(exp, running):
    gpu_id = select_best_gpu(running)
    if gpu_id is None:
        return None

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / (
        f"{MODEL}_{exp['cancer']}_{exp['tag']}_GPU{gpu_id}_{timestamp}.log"
    )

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
        MODEL,
        "--config",
        exp["config"],
    ]

    f = open(log_file, "w")
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)

    return {
        "proc": proc,
        "log_handle": f,
        "log_file": log_file,
        "gpu": gpu_id,
        **exp,
    }


def build_default_experiments():
    experiments = []
    for cancer in CANCERS:
        config = f"configs/{cancer}/{MODEL}.yaml"
        experiments.append(
            {
                "cancer": cancer,
                "config": config,
                "tag": config_tag(config),
            }
        )
    return experiments


def build_initial_sweep_experiments():
    experiments = []

    for cancer in CANCERS:
        base_config = f"configs/{cancer}/{MODEL}.yaml"
        with open(base_config, "r") as f:
            cfg = yaml.safe_load(f)
        model_cfg = cfg["model"]

        base_pw = float(model_cfg["proto_weight"])
        base_pcw = float(model_cfg["proto_contrast_weight"])
        base_ps = float(model_cfg["proto_scale"])

        candidates = []

        # One-factor-at-a-time sweep around the previous best for the new reports.
        candidates.append({"proto_contrast_weight": 0.0 if base_pcw > 0 else 0.001})
        candidates.append({"proto_scale": 0.5 if base_ps >= 1.0 else 1.0})
        candidates.append({"proto_weight": round(base_pw * 0.5, 8)})

        for overrides in candidates:
            config, tag = write_temp_config(cancer, base_config, overrides)
            experiments.append(
                {
                    "cancer": cancer,
                    "config": config,
                    "tag": tag,
                }
            )

    return experiments


def build_experiments():
    if PRESET == "defaults":
        experiments = build_default_experiments()
    if PRESET == "initial_sweep":
        experiments = build_initial_sweep_experiments()
    elif PRESET not in {"defaults", "initial_sweep"}:
        raise ValueError(f"Unknown PATCHCAPTION_QUEUE_PRESET={PRESET}")

    if not SKIP_EXISTING:
        return experiments

    filtered = []
    for exp in experiments:
        pattern = f"{MODEL}_{exp['cancer']}_{exp['tag']}_GPU*.log"
        if list(LOG_DIR.glob(pattern)):
            continue
        filtered.append(exp)
    return filtered


def main():
    LOG_DIR.mkdir(exist_ok=True)
    experiments = build_experiments()
    pending = list(experiments)
    running = []
    completed = []

    print("=" * 40, flush=True)
    print("PatchCaptionProtoSurv queue", flush=True)
    print(f"Preset: {PRESET}", flush=True)
    print(f"Experiments: {len(experiments)}", flush=True)
    print(f"Cancers: {' '.join(CANCERS)}", flush=True)
    print(f"Python: {PYTHON_BIN}", flush=True)
    print(f"Data root: {DATA_ROOT}", flush=True)
    print(f"Log dir: {LOG_DIR}", flush=True)
    print(f"GPU candidates: {GPU_CANDIDATES}", flush=True)
    print(f"Max parallel tasks: {MAX_PARALLEL_TASKS}", flush=True)
    print(f"Max tasks per GPU: {MAX_TASKS_PER_GPU}", flush=True)
    print(f"Global slot mode: {GLOBAL_SLOTS}", flush=True)
    print(f"Skip existing logs: {SKIP_EXISTING}", flush=True)
    print(f"DataLoader workers per task: {NUM_WORKERS}", flush=True)
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("=" * 40, flush=True)

    while pending or running:
        while pending and (
            global_training_count() if GLOBAL_SLOTS else len(running)
        ) < MAX_PARALLEL_TASKS:
            exp = pending.pop(0)
            task = start_task(exp, running)
            if task is None:
                pending.insert(0, exp)
                break
            running.append(task)
            print(
                f"START pid={task['proc'].pid} cancer={task['cancer']} "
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
                f"DONE pid={task['proc'].pid} cancer={task['cancer']} "
                f"returncode={returncode} log={task['log_file']}",
                flush=True,
            )

        running = still_running
        if pending or running:
            print(
                f"STATUS running={len(running)} pending={len(pending)} "
                f"completed={len(completed)} global_active={global_training_count()} "
                f"memory={current_memory()}",
                flush=True,
            )
            time.sleep(CHECK_INTERVAL)

    print("=" * 40, flush=True)
    print(f"All experiments finished at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"Results: grep 'Mean c-index:' {LOG_DIR}/*.log", flush=True)
    print("=" * 40, flush=True)


if __name__ == "__main__":
    main()
