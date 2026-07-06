import ast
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
TUNING_CONFIG_DIR = CONFIG_ROOT / "tuning_patchcaption"
LOG_DIR = ROOT / os.environ.get("PATCHCAPTION_LGG315_LOG_DIR", "logs/lgg315_tuning")
QUEUE_LOG = LOG_DIR / "queue.out"
MODEL = "PatchCaption"
CANCER = "LGG315"

GPU_CANDIDATES = [
    int(gpu)
    for gpu in os.environ.get("PATCHCAPTION_GPUS", "4,5,6").split(",")
    if gpu.strip()
]
MAX_PARALLEL_TASKS = int(os.environ.get("PATCHCAPTION_MAX_PARALLEL", "3"))
MAX_TASKS_PER_GPU = int(os.environ.get("PATCHCAPTION_MAX_TASKS_PER_GPU", "1"))
NUM_WORKERS = int(os.environ.get("PATCHCAPTION_NUM_WORKERS", "2"))
CHECK_INTERVAL = int(os.environ.get("PATCHCAPTION_CHECK_INTERVAL", "60"))
GPU_MEMORY_LIMIT_MIB = int(os.environ.get("PATCHCAPTION_GPU_MEMORY_LIMIT_MIB", "1200"))
GPU_KILL_MEMORY_MIB = int(os.environ.get("PATCHCAPTION_GPU_KILL_MEMORY_MIB", "36000"))
STALL_MINUTES = int(os.environ.get("PATCHCAPTION_STALL_MINUTES", "60"))
CLEAN_INCOMPLETE = os.environ.get("PATCHCAPTION_CLEAN_INCOMPLETE", "0") == "1"


SWEEP = [
    {"tag": "do10_do20.3", "dropout1": 0.0, "dropout2": 0.3},
    {"tag": "do10.2_do20.3", "dropout1": 0.2, "dropout2": 0.3},
    {"tag": "do10.4_do20.3", "dropout1": 0.4, "dropout2": 0.3},
    {"tag": "do10.6_do20.3", "dropout1": 0.6, "dropout2": 0.3},
    {"tag": "do10.8_do20.3", "dropout1": 0.8, "dropout2": 0.3},
    {"tag": "do10_do20", "dropout1": 0.0, "dropout2": 0.0},
    {"tag": "do10.4_do20", "dropout1": 0.4, "dropout2": 0.0},
    {"tag": "do10.8_do20", "dropout1": 0.8, "dropout2": 0.0},
    {"tag": "do10_do20.5", "dropout1": 0.0, "dropout2": 0.5},
    {"tag": "do10.4_do20.5", "dropout1": 0.4, "dropout2": 0.5},
    {"tag": "do10.8_do20.5", "dropout1": 0.8, "dropout2": 0.5},
]


def log(message):
    print(message, flush=True)
    with QUEUE_LOG.open("a") as handle:
        handle.write(message + "\n")


def load_base_config():
    with (CONFIG_ROOT / "PatchCaption.yaml").open() as handle:
        return yaml.safe_load(handle)


def write_configs():
    TUNING_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    base = load_base_config()
    configs = []
    for order, params in enumerate(SWEEP, start=1):
        cfg = yaml.safe_load(yaml.safe_dump(base))
        cfg["model"]["dropout1"] = params["dropout1"]
        cfg["model"]["dropout2"] = params["dropout2"]
        cfg["model"].pop("patch_guide", None)
        cfg["training"]["lr"] = 1e-4
        cfg["training"]["save_model"] = False
        cfg["training"]["verbose"] = False
        cfg["lgg315_tuning"] = {
            "tag": params["tag"],
            "order": order,
            "strategy": "PatchCaption sweep: fixed lr=1e-4 and default patch_guide; tune dropout1/dropout2",
        }
        path = TUNING_CONFIG_DIR / f"{order:02d}_PatchCaption_{params['tag']}.yaml"
        with path.open("w") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=False)
        configs.append({"order": order, "tag": params["tag"], "config": path})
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
        return None, usage
    return min(
        available,
        key=lambda gpu: (running_by_gpu.get(gpu, 0), usage.get(gpu, 10**9)),
    ), usage


def has_complete_result(log_path):
    return log_path.exists() and "Mean c-index:" in log_path.read_text(errors="ignore")


def complete_result_exists(exp):
    for log_path in LOG_DIR.glob(f"PatchCaption_LGG315_{exp['tag']}_GPU*.log"):
        if has_complete_result(log_path):
            return log_path
    return None


def external_running_configs():
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "pid=,cmd="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return set()

    configs = set()
    for line in output.splitlines():
        if " main.py " not in line:
            continue
        if f"--cancer {CANCER}" not in line or f"--model_name {MODEL}" not in line:
            continue
        parts = line.split()
        if "--config" not in parts:
            continue
        idx = parts.index("--config")
        if idx + 1 < len(parts):
            configs.add(str(Path(parts[idx + 1]).resolve()))
    return configs


def external_running_by_gpu():
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "pid=,cmd="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return {}

    running_by_gpu = {}
    for line in output.splitlines():
        if " main.py " not in line:
            continue
        if f"--cancer {CANCER}" not in line or f"--model_name {MODEL}" not in line:
            continue
        parts = line.split()
        if "--gpu" not in parts:
            continue
        idx = parts.index("--gpu")
        if idx + 1 >= len(parts):
            continue
        try:
            gpu = int(parts[idx + 1])
        except ValueError:
            continue
        running_by_gpu[gpu] = running_by_gpu.get(gpu, 0) + 1
    return running_by_gpu


def archive_incomplete_logs():
    archive_dir = LOG_DIR / f"incomplete_{time.strftime('%Y%m%d_%H%M%S')}"
    moved = []
    for log_path in LOG_DIR.glob("PatchCaption_LGG315_*.log"):
        if has_complete_result(log_path):
            continue
        archive_dir.mkdir(exist_ok=True)
        target = archive_dir / log_path.name
        shutil.move(str(log_path), target)
        moved.append(target)
    return moved


def config_signature_from_log(log_path):
    text = log_path.read_text(errors="ignore")
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{'model':"):
            try:
                cfg = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                return None
            model = cfg.get("model", {})
            training = cfg.get("training", {})
            return {
                "dropout1": model.get("dropout1"),
                "dropout2": model.get("dropout2"),
                "lr": training.get("lr"),
            }
    return None


def start_task(exp, gpu):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"PatchCaption_LGG315_{exp['tag']}_GPU{gpu}_{timestamp}.log"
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
        MODEL,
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
            f"KILL pid={task['proc'].pid} tag={task['tag']} gpu={task['gpu']} "
            f"reason={reason} log={task['log_file']}"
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

    log("LGG315 PatchCaption tuning queue")
    log(f"pending={len(pending)} total={len(experiments)} archived_incomplete={len(archived)}")
    log(f"gpus={GPU_CANDIDATES} max_parallel={MAX_PARALLEL_TASKS} workers={NUM_WORKERS}")

    try:
        while pending or running:
            usage = gpu_memory_used()
            for task in list(running):
                marker = latest_progress_marker(task["log_file"])
                if marker and marker != task["last_progress_marker"]:
                    task["last_progress_marker"] = marker
                    task["last_progress_at"] = time.time()

                if usage.get(task["gpu"], 0) > GPU_KILL_MEMORY_MIB:
                    kill_task(task, f"gpu_memory_{usage.get(task['gpu'])}MiB")
                    running.remove(task)
                    pending.insert(0, task)
                    continue

                if time.time() - task["last_progress_at"] > STALL_MINUTES * 60:
                    kill_task(task, f"stalled_{STALL_MINUTES}min")
                    running.remove(task)
                    pending.append(task)
                    continue

            while pending and len(running) < MAX_PARALLEL_TASKS:
                gpu, usage = select_gpu(running)
                if gpu is None:
                    log(f"WAIT no_gpu usage={usage}")
                    break
                exp = pending.pop(0)
                task = start_task(exp, gpu)
                running.append(task)
                log(
                    f"START pid={task['proc'].pid} order={task['order']:02d} "
                    f"tag={task['tag']} gpu={gpu} log={task['log_file']}"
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
                signature = config_signature_from_log(task["log_file"])
                log(
                    f"{status} pid={task['proc'].pid} order={task['order']:02d} "
                    f"tag={task['tag']} returncode={returncode} signature={signature} "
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
