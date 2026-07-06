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
CONFIG_ROOT = ROOT / "configs" / "UCEC"
CONFIG_DIR = CONFIG_ROOT / "tuning_caption_only"
LOG_DIR = ROOT / os.environ.get("PATCHCAPTION_UCEC_CAPTION_LOG_DIR", "logs/ucec_caption_tuning")
QUEUE_LOG = LOG_DIR / "queue.out"
CANCER = "UCEC"
MODEL = "CaptionMambaMILv2"

GPU_CANDIDATES = [
    int(gpu)
    for gpu in os.environ.get("PATCHCAPTION_GPUS", "4,5,6,7").split(",")
    if gpu.strip()
]
MAX_PARALLEL_TASKS = int(os.environ.get("PATCHCAPTION_MAX_PARALLEL", "4"))
MAX_TASKS_PER_GPU = int(os.environ.get("PATCHCAPTION_MAX_TASKS_PER_GPU", "1"))
NUM_WORKERS = int(os.environ.get("PATCHCAPTION_NUM_WORKERS", "2"))
CHECK_INTERVAL = int(os.environ.get("PATCHCAPTION_CHECK_INTERVAL", "60"))
GPU_MEMORY_LIMIT_MIB = int(os.environ.get("PATCHCAPTION_GPU_MEMORY_LIMIT_MIB", "36000"))
STALL_MINUTES = int(os.environ.get("PATCHCAPTION_STALL_MINUTES", "120"))
MAX_RETRIES = int(os.environ.get("PATCHCAPTION_MAX_RETRIES", "2"))
CLEAN_INCOMPLETE = os.environ.get("PATCHCAPTION_CLEAN_INCOMPLETE", "0") == "1"


SWEEP = [
    {"tag": "caption_dropout0.2", "dropout": 0.2},
    {"tag": "caption_dropout0.3", "dropout": 0.3},
    {"tag": "caption_dropout0.4", "dropout": 0.4},
    {"tag": "caption_dropout0.5", "dropout": 0.5},
    {"tag": "caption_dropout0.6", "dropout": 0.6},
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
    base = load_yaml(CONFIG_ROOT / "CaptionMambaMILv2.yaml")
    experiments = []
    for order, params in enumerate(SWEEP, start=1):
        cfg = yaml.safe_load(yaml.safe_dump(base))
        cfg["model"]["dropout"] = params["dropout"]
        cfg["training"]["save_model"] = False
        cfg["training"]["verbose"] = False
        cfg["ucec_caption_tuning"] = {
            "tag": params["tag"],
            "order": order,
            "strategy": "Caption-only dropout sweep before re-evaluating fusion",
        }
        path = CONFIG_DIR / f"{order:02d}_{MODEL}_{params['tag']}.yaml"
        with path.open("w") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=False)
        experiments.append(
            {
                "order": order,
                "tag": params["tag"],
                "model": MODEL,
                "config": path,
                "attempt": 0,
            }
        )
    return experiments


def gpu_status():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    status = {}
    for line in output.strip().splitlines():
        idx, mem_used, mem_total, util = [part.strip() for part in line.split(",")]
        status[int(idx)] = {
            "memory_used": int(mem_used),
            "memory_total": int(mem_total),
            "util": int(util),
        }
    return status


def external_running_tasks():
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,cmd="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return [], set()

    matches = []
    for line in output.splitlines():
        if " main.py " not in line or f"--cancer {CANCER}" not in line:
            continue
        parts = line.split()
        if len(parts) < 3 or "--gpu" not in parts:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            gpu = int(parts[parts.index("--gpu") + 1])
        except (ValueError, IndexError):
            continue
        config = None
        if "--config" in parts:
            idx = parts.index("--config")
            if idx + 1 < len(parts):
                config = str(Path(parts[idx + 1]).resolve())
        matches.append({"pid": pid, "ppid": ppid, "gpu": gpu, "config": config})

    pid_set = {item["pid"] for item in matches}
    roots = [item for item in matches if item["ppid"] not in pid_set]
    running_configs = {item["config"] for item in roots if item["config"]}
    return roots, running_configs


def select_gpu(running):
    status = gpu_status()
    external_tasks, _ = external_running_tasks()
    running_by_gpu = {}
    for task in external_tasks:
        running_by_gpu[task["gpu"]] = running_by_gpu.get(task["gpu"], 0) + 1
    for task in running:
        running_by_gpu[task["gpu"]] = running_by_gpu.get(task["gpu"], 0) + 1

    available = []
    for gpu in GPU_CANDIDATES:
        info = status.get(gpu)
        if info is None:
            continue
        if info["memory_used"] > GPU_MEMORY_LIMIT_MIB:
            continue
        if running_by_gpu.get(gpu, 0) >= MAX_TASKS_PER_GPU:
            continue
        available.append(gpu)

    if not available:
        return None, status, running_by_gpu

    def score(gpu):
        info = status[gpu]
        mem_ratio = info["memory_used"] / max(info["memory_total"], 1)
        return (running_by_gpu.get(gpu, 0), mem_ratio, info["util"], info["memory_used"], gpu)

    return min(available, key=score), status, running_by_gpu


def has_complete_result(log_path):
    return log_path.exists() and "Mean c-index:" in log_path.read_text(errors="ignore")


def complete_result_exists(exp):
    pattern = f"{MODEL}_{CANCER}_{exp['tag']}_GPU*.log"
    for log_path in LOG_DIR.glob(pattern):
        if has_complete_result(log_path):
            return log_path
    return None


def archive_incomplete_logs():
    archive_dir = LOG_DIR / f"incomplete_{time.strftime('%Y%m%d_%H%M%S')}"
    moved = []
    for log_path in LOG_DIR.glob(f"{MODEL}_{CANCER}_*.log"):
        if has_complete_result(log_path):
            continue
        archive_dir.mkdir(exist_ok=True)
        target = archive_dir / log_path.name
        shutil.move(str(log_path), target)
        moved.append(target)
    return moved


def start_task(exp, gpu):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"{MODEL}_{CANCER}_{exp['tag']}_GPU{gpu}_{timestamp}.log"
    env = os.environ.copy()
    env["PATCHCAPTION_DATA_ROOT"] = DATA_ROOT
    env["PATCHCAPTION_NUM_WORKERS"] = str(NUM_WORKERS)
    env["CUSTOM_CONFIG"] = str(exp["config"])
    env["PYTHONNOUSERSITE"] = "1"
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
            f"KILL pid={task['proc'].pid} tag={task['tag']} "
            f"gpu={task['gpu']} reason={reason} log={task['log_file']}"
        )
        task["proc"].send_signal(signal.SIGTERM)
        try:
            task["proc"].wait(timeout=20)
        except subprocess.TimeoutExpired:
            task["proc"].kill()
            task["proc"].wait(timeout=20)
    task["log_handle"].close()


def task_descriptor(task):
    return {
        "order": task["order"],
        "tag": task["tag"],
        "model": task["model"],
        "config": task["config"],
        "attempt": task.get("attempt", 0),
    }


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    QUEUE_LOG.write_text("")
    archived = archive_incomplete_logs() if CLEAN_INCOMPLETE else []
    experiments = write_configs()
    _, running_configs = external_running_tasks()
    pending = [
        exp
        for exp in experiments
        if complete_result_exists(exp) is None
        and str(exp["config"].resolve()) not in running_configs
    ]
    running = []

    log("UCEC caption-only tuning queue")
    log(f"pending={len(pending)} total={len(experiments)} archived_incomplete={len(archived)}")
    log(
        f"gpus={GPU_CANDIDATES} max_parallel={MAX_PARALLEL_TASKS} "
        f"workers={NUM_WORKERS} max_retries={MAX_RETRIES}"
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
                    retry_task = task_descriptor(task)
                    retry_task["attempt"] += 1
                    if retry_task["attempt"] <= MAX_RETRIES:
                        pending.append(retry_task)
                    else:
                        log(
                            f"GIVE_UP order={task['order']:02d} tag={task['tag']} "
                            f"reason=stalled attempts={retry_task['attempt']}"
                        )
                    continue

            while pending and len(running) < MAX_PARALLEL_TASKS:
                gpu, status, running_by_gpu = select_gpu(running)
                if gpu is None:
                    log(f"WAIT no_gpu status={status} running_by_gpu={running_by_gpu}")
                    break
                exp = pending.pop(0)
                task = start_task(exp, gpu)
                running.append(task)
                log(
                    f"START pid={task['proc'].pid} order={task['order']:02d} "
                    f"tag={task['tag']} attempt={task.get('attempt', 0)} gpu={gpu} log={task['log_file']}"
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
                    f"tag={task['tag']} attempt={task.get('attempt', 0)} "
                    f"returncode={returncode} log={task['log_file']}"
                )
                if returncode != 0:
                    retry_task = task_descriptor(task)
                    retry_task["attempt"] += 1
                    if retry_task["attempt"] <= MAX_RETRIES:
                        pending.append(retry_task)
                    else:
                        log(
                            f"GIVE_UP order={task['order']:02d} tag={task['tag']} "
                            f"reason=returncode_{returncode} attempts={retry_task['attempt']}"
                        )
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
