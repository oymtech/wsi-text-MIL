import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = os.environ.get("PATCHCAPTION_PYTHON", "/opt/conda/envs/mil/bin/python")
DATA_ROOT = os.environ.get("PATCHCAPTION_DATA_ROOT", "/workspace/data")
CONFIG_ROOT = ROOT / "configs" / "LGG315"
CONFIG_DIR = CONFIG_ROOT / "tuning_extra_dropout"
LOG_DIR = ROOT / os.environ.get("PATCHCAPTION_LGG315_EXTRA_LOG_DIR", "logs/lgg315_extra_dropout")
QUEUE_LOG = LOG_DIR / "queue.out"
CANCER = "LGG315"

GPU_CANDIDATES = [
    int(gpu)
    for gpu in os.environ.get("PATCHCAPTION_GPUS", "4,5,6,7").split(",")
    if gpu.strip()
]
MAX_PARALLEL_TASKS = int(os.environ.get("PATCHCAPTION_MAX_PARALLEL", "6"))
MAX_TASKS_PER_GPU = int(os.environ.get("PATCHCAPTION_MAX_TASKS_PER_GPU", "2"))
NUM_WORKERS = int(os.environ.get("PATCHCAPTION_NUM_WORKERS", "2"))
CHECK_INTERVAL = int(os.environ.get("PATCHCAPTION_CHECK_INTERVAL", "60"))
GPU_MEMORY_LIMIT_MIB = int(os.environ.get("PATCHCAPTION_GPU_MEMORY_LIMIT_MIB", "12000"))
STALL_MINUTES = int(os.environ.get("PATCHCAPTION_STALL_MINUTES", "90"))
CLEAN_INCOMPLETE = os.environ.get("PATCHCAPTION_CLEAN_INCOMPLETE", "0") == "1"


EXPERIMENTS = [
    {"model": "CaptionMambaMILv2", "tag": "caption_dropout0.3", "source": "CaptionMambaMILv2.yaml", "dropout": 0.3},
    {"model": "CaptionMambaMILv2", "tag": "caption_dropout0.4", "source": "CaptionMambaMILv2.yaml", "dropout": 0.4},
    {"model": "CaptionMambaMILv2", "tag": "caption_dropout0.5", "source": "CaptionMambaMILv2.yaml", "dropout": 0.5},
    {"model": "CaptionMambaMILv2", "tag": "caption_dropout0.6", "source": "CaptionMambaMILv2.yaml", "dropout": 0.6},
    {"model": "PatchCaption", "tag": "pc_do10_do20_dropout0.3", "source": "PatchCaption.yaml", "dropout": 0.3, "dropout1": 0.0, "dropout2": 0.0},
    {"model": "PatchCaption", "tag": "pc_do10_do20_dropout0.4", "source": "PatchCaption.yaml", "dropout": 0.4, "dropout1": 0.0, "dropout2": 0.0},
    {"model": "PatchCaption", "tag": "pc_do10_do20_dropout0.5", "source": "PatchCaption.yaml", "dropout": 0.5, "dropout1": 0.0, "dropout2": 0.0},
    {"model": "PatchCaption", "tag": "pc_do10_do20.3_dropout0.3", "source": "PatchCaption.yaml", "dropout": 0.3, "dropout1": 0.0, "dropout2": 0.3},
    {"model": "PatchCaption", "tag": "pc_do10_do20.3_dropout0.4", "source": "PatchCaption.yaml", "dropout": 0.4, "dropout1": 0.0, "dropout2": 0.3},
    {"model": "PatchCaption", "tag": "pc_do10_do20.3_dropout0.5", "source": "PatchCaption.yaml", "dropout": 0.5, "dropout1": 0.0, "dropout2": 0.3},
]


def log(message):
    print(message, flush=True)
    with QUEUE_LOG.open("a") as handle:
        handle.write(message + "\n")


def load_yaml(path):
    with path.open() as handle:
        return yaml.safe_load(handle)


def write_configs():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    configs = []
    for order, exp in enumerate(EXPERIMENTS, start=1):
        cfg = load_yaml(CONFIG_ROOT / exp["source"])
        cfg["model"]["dropout"] = exp["dropout"]
        cfg["training"]["save_model"] = False
        cfg["training"]["verbose"] = False
        if exp["model"] == "PatchCaption":
            cfg["model"]["dropout1"] = exp["dropout1"]
            cfg["model"]["dropout2"] = exp["dropout2"]
            cfg["model"].pop("patch_guide", None)
        cfg["lgg315_extra_dropout"] = {
            "tag": exp["tag"],
            "order": order,
            "strategy": "extra dropout sweep after caption overfitting signal",
        }
        path = CONFIG_DIR / f"{order:02d}_{exp['model']}_{exp['tag']}.yaml"
        with path.open("w") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=False)
        configs.append({**exp, "order": order, "config": path})
    return configs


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


def external_running_by_gpu():
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,cmd="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return {}

    matches = {}
    gpu_by_pid = {}
    running = {}
    for line in output.splitlines():
        if " main.py " not in line or f"--cancer {CANCER}" not in line:
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        if "--gpu" not in parts:
            continue
        idx = parts.index("--gpu")
        if idx + 1 >= len(parts):
            continue
        try:
            gpu = int(parts[idx + 1])
        except ValueError:
            continue
        matches[pid] = ppid
        gpu_by_pid[pid] = gpu

    for pid, ppid in matches.items():
        if ppid in matches:
            continue
        gpu = gpu_by_pid[pid]
        running[gpu] = running.get(gpu, 0) + 1
    return running


def external_running_configs():
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,cmd="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return set()

    matches = {}
    config_by_pid = {}
    configs = set()
    for line in output.splitlines():
        if " main.py " not in line or f"--cancer {CANCER}" not in line:
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        if "--config" not in parts:
            continue
        idx = parts.index("--config")
        if idx + 1 < len(parts):
            matches[pid] = ppid
            config_by_pid[pid] = str(Path(parts[idx + 1]).resolve())

    for pid, ppid in matches.items():
        if ppid in matches:
            continue
        configs.add(config_by_pid[pid])
    return configs


def select_gpu(running):
    usage = gpu_memory_used()
    running_by_gpu = external_running_by_gpu()
    for task in running:
        running_by_gpu[task["gpu"]] = running_by_gpu.get(task["gpu"], 0) + 1
    available = [
        gpu
        for gpu in GPU_CANDIDATES
        if usage.get(gpu, 10**9) <= GPU_MEMORY_LIMIT_MIB
        and running_by_gpu.get(gpu, 0) < MAX_TASKS_PER_GPU
    ]
    if not available:
        return None, usage, running_by_gpu
    return min(
        available,
        key=lambda gpu: (running_by_gpu.get(gpu, 0), usage.get(gpu, 10**9)),
    ), usage, running_by_gpu


def has_complete_result(log_path):
    return log_path.exists() and "Mean c-index:" in log_path.read_text(errors="ignore")


def complete_result_exists(exp):
    for log_path in LOG_DIR.glob(f"{exp['model']}_LGG315_{exp['tag']}_GPU*.log"):
        if has_complete_result(log_path):
            return log_path
    return None


def archive_incomplete_logs():
    archive_dir = LOG_DIR / f"incomplete_{time.strftime('%Y%m%d_%H%M%S')}"
    moved = []
    for log_path in LOG_DIR.glob("*_LGG315_*.log"):
        if has_complete_result(log_path):
            continue
        archive_dir.mkdir(exist_ok=True)
        target = archive_dir / log_path.name
        shutil.move(str(log_path), target)
        moved.append(target)
    return moved


def start_task(exp, gpu):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"{exp['model']}_LGG315_{exp['tag']}_GPU{gpu}_{timestamp}.log"
    env = os.environ.copy()
    env["PATCHCAPTION_DATA_ROOT"] = DATA_ROOT
    env["PATCHCAPTION_NUM_WORKERS"] = str(NUM_WORKERS)
    env["CUSTOM_CONFIG"] = str(exp["config"])
    cmd = [
        PYTHON_BIN,
        "main.py",
        "--gpu",
        str(gpu),
        "--cancer",
        CANCER,
        "--model_name",
        exp["model"],
        "--config",
        str(exp["config"]),
    ]
    handle = log_file.open("w")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, env=env)
    return {
        **exp,
        "gpu": gpu,
        "log_file": log_file,
        "log_handle": handle,
        "proc": proc,
        "last_progress_at": time.time(),
        "last_progress_marker": None,
    }


def latest_progress_marker(log_file):
    marker = None
    if not log_file.exists():
        return marker
    with log_file.open(errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith("Fold") and "Epoch" in line:
                marker = line
    return marker


def kill_task(task, reason):
    if task["proc"].poll() is None:
        log(
            f"KILL pid={task['proc'].pid} order={task['order']:02d} tag={task['tag']} "
            f"gpu={task['gpu']} reason={reason} log={task['log_file']}"
        )
        task["proc"].send_signal(signal.SIGTERM)
        try:
            task["proc"].wait(timeout=20)
        except subprocess.TimeoutExpired:
            task["proc"].kill()
            task["proc"].wait(timeout=20)
    task["log_handle"].close()


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    QUEUE_LOG.write_text("")
    archived = archive_incomplete_logs() if CLEAN_INCOMPLETE else []
    experiments = write_configs()
    running_configs = external_running_configs()
    pending = [
        exp
        for exp in experiments
        if complete_result_exists(exp) is None
        and str(exp["config"].resolve()) not in running_configs
    ]
    running = []

    log("LGG315 extra dropout queue")
    log(f"pending={len(pending)} total={len(experiments)} archived_incomplete={len(archived)}")
    log(
        f"gpus={GPU_CANDIDATES} max_parallel={MAX_PARALLEL_TASKS} "
        f"max_tasks_per_gpu={MAX_TASKS_PER_GPU} workers={NUM_WORKERS}"
    )

    try:
        while pending or running:
            for task in list(running):
                marker = latest_progress_marker(task["log_file"])
                if marker and marker != task["last_progress_marker"]:
                    task["last_progress_marker"] = marker
                    task["last_progress_at"] = time.time()

                if time.time() - task["last_progress_at"] > STALL_MINUTES * 60:
                    kill_task(task, f"stalled_{STALL_MINUTES}min")
                    running.remove(task)
                    pending.append(task)

            while pending and len(running) < MAX_PARALLEL_TASKS:
                gpu, usage, running_by_gpu = select_gpu(running)
                if gpu is None:
                    log(f"WAIT no_gpu usage={usage} running_by_gpu={running_by_gpu}")
                    break
                exp = pending.pop(0)
                task = start_task(exp, gpu)
                running.append(task)
                log(
                    f"START pid={task['proc'].pid} order={task['order']:02d} "
                    f"model={task['model']} tag={task['tag']} gpu={gpu} log={task['log_file']}"
                )
                time.sleep(5)

            still_running = []
            for task in running:
                returncode = task["proc"].poll()
                if returncode is None:
                    still_running.append(task)
                    continue
                task["log_handle"].close()
                status = "DONE" if returncode == 0 else "FAILED"
                log(
                    f"{status} pid={task['proc'].pid} order={task['order']:02d} "
                    f"model={task['model']} tag={task['tag']} returncode={returncode} "
                    f"log={task['log_file']}"
                )
                if returncode != 0:
                    pending.append(task)
            running = still_running
            if pending or running:
                time.sleep(CHECK_INTERVAL)
    except KeyboardInterrupt:
        log("STOP keyboard_interrupt")
        for task in running:
            kill_task(task, "keyboard_interrupt")
        raise

    log("ALL_DONE")


if __name__ == "__main__":
    main()
