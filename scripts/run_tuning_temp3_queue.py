import os
import ast
import signal
import shutil
import subprocess
import time
from pathlib import Path

import yaml


MODEL = "PatchCaptionProtoSurv"
PYTHON_BIN = "/opt/conda/envs/mil/bin/python"
DATA_ROOT = "/workspace/data"
CONFIG_ROOT = Path("configs")
LOG_DIR = Path("tuning_logs3")

GPU_CANDIDATES = [
    int(gpu)
    for gpu in os.environ.get("PATCHCAPTION_GPUS", "0,1,2,3,4,5,6,7").split(",")
    if gpu
]
MAX_PARALLEL_TASKS = int(os.environ.get("PATCHCAPTION_MAX_PARALLEL", "3"))
MAX_TASKS_PER_GPU = int(os.environ.get("PATCHCAPTION_MAX_TASKS_PER_GPU", "1"))
NUM_WORKERS = int(os.environ.get("PATCHCAPTION_NUM_WORKERS", "2"))
CHECK_INTERVAL = int(os.environ.get("PATCHCAPTION_CHECK_INTERVAL", "60"))
GPU_MEMORY_LIMIT_MIB = int(os.environ.get("PATCHCAPTION_GPU_MEMORY_LIMIT_MIB", "30000"))
GPU_KILL_MEMORY_MIB = int(os.environ.get("PATCHCAPTION_GPU_KILL_MEMORY_MIB", "36000"))
MEMORY_LIMIT_GIB = float(os.environ.get("PATCHCAPTION_MEMORY_LIMIT_GIB", "28"))
STALL_MINUTES = int(os.environ.get("PATCHCAPTION_STALL_MINUTES", "20"))
REQUEUE_ON_KILL = os.environ.get("PATCHCAPTION_REQUEUE_ON_KILL", "1") == "1"
CLEAN_INCOMPLETE = os.environ.get("PATCHCAPTION_CLEAN_INCOMPLETE", "0") == "1"
QUEUE_TAG = os.environ.get("PATCHCAPTION_QUEUE_TAG", f"queue_{int(time.time())}")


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
    running_by_gpu = {}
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


def model_tag(config_path):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg["model"]
    return (
        f"pw{tag_value(model_cfg.get('proto_weight', 'default'))}_"
        f"pcw{tag_value(model_cfg.get('proto_contrast_weight', 'default'))}_"
        f"ps{tag_value(model_cfg.get('proto_scale', 'default'))}"
    )


def tag_value(value):
    if not isinstance(value, float):
        return value
    text = f"{value:g}"
    return text if "." in text else f"{text}.0"


def cancer_from_config(config_path):
    return config_path.parts[1]


def has_complete_result(log_path):
    if not log_path.exists():
        return False
    return "Mean c-index:" in log_path.read_text(errors="ignore")


def complete_result_exists(exp):
    return find_complete_result(exp) is not None


def normalize_scalar(value):
    if isinstance(value, float):
        return round(value, 10)
    return value


def config_signature_from_cfg(cfg):
    model_cfg = cfg["model"]
    return (
        normalize_scalar(model_cfg.get("proto_weight")),
        normalize_scalar(model_cfg.get("proto_contrast_weight")),
        normalize_scalar(model_cfg.get("proto_scale")),
    )


def config_signature_from_log(log_path):
    text = log_path.read_text(errors="ignore")
    if "Mean c-index:" not in text:
        return None
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{'model':"):
            try:
                cfg = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                return None
            return config_signature_from_cfg(cfg)
    return None


def find_complete_result(exp):
    with open(exp["config"], "r") as f:
        cfg = yaml.safe_load(f)
    target_signature = config_signature_from_cfg(cfg)
    prefix = f"{MODEL}_{exp['cancer']}_"
    for log_path in LOG_DIR.glob(f"{prefix}*.log"):
        signature = config_signature_from_log(log_path)
        if signature == target_signature:
            return log_path
    return None


def archive_incomplete_logs():
    archive_dir = LOG_DIR / f"incomplete_{time.strftime('%Y%m%d_%H%M%S')}"
    moved = []
    for log_path in LOG_DIR.glob(f"{MODEL}_*.log"):
        if has_complete_result(log_path):
            continue
        archive_dir.mkdir(exist_ok=True)
        target = archive_dir / log_path.name
        shutil.move(str(log_path), target)
        moved.append(target)
    return moved


def build_experiments():
    experiments = []
    for config_path in sorted(CONFIG_ROOT.glob("*/tuning_temp3/*.yaml")):
        experiments.append(
            {
                "cancer": cancer_from_config(config_path),
                "config": str(config_path),
                "tag": model_tag(config_path),
            }
        )
    return [exp for exp in experiments if not complete_result_exists(exp)]


def global_training_count():
    try:
        output = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,cmd="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return 0

    matches = {}
    for line in output.splitlines():
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3:
            continue
        pid_text, ppid_text, cmd = parts
        if f"{PYTHON_BIN} main.py" in cmd and f"--model_name {MODEL}" in cmd:
            matches[int(pid_text)] = int(ppid_text)

    return sum(1 for ppid in matches.values() if ppid not in matches)


def current_memory():
    try:
        current = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        limit_text = "max" if limit == "max" else f"{int(limit) / 1024**3:.1f}GiB"
        return f"{current / 1024**3:.1f}GiB/{limit_text}"
    except OSError:
        return "unknown"


def current_memory_gib():
    try:
        return int(Path("/sys/fs/cgroup/memory.current").read_text().strip()) / 1024**3
    except OSError:
        return 0.0


def start_task(exp, gpu):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"{MODEL}_{exp['cancer']}_{exp['tag']}_GPU{gpu}_{timestamp}.log"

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
        MODEL,
        "--config",
        exp["config"],
    ]
    handle = open(log_file, "w")
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env)
    return {
        "proc": proc,
        "log_handle": handle,
        "log_file": log_file,
        "gpu": gpu,
        "started_at": time.time(),
        "last_progress_at": time.time(),
        "last_progress_marker": None,
        "queue_tag": QUEUE_TAG,
        **exp,
    }


def latest_progress_marker(log_file):
    if not log_file.exists():
        return None

    marker = None
    with open(log_file, "r", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith("Fold") and "Epoch" in line:
                marker = line
    return marker


def kill_task(task, reason):
    if task["proc"].poll() is None:
        print(
            f"KILL pid={task['proc'].pid} cancer={task['cancer']} gpu={task['gpu']} "
            f"tag={task['tag']} reason={reason} log={task['log_file']}",
            flush=True,
        )
        task["proc"].send_signal(signal.SIGTERM)
        try:
            task["proc"].wait(timeout=20)
        except subprocess.TimeoutExpired:
            task["proc"].kill()
            task["proc"].wait(timeout=20)
    task["log_handle"].close()


def stop_running(running):
    for task in running:
        kill_task(task, "queue_stopping")


def main():
    LOG_DIR.mkdir(exist_ok=True)
    archived = archive_incomplete_logs() if CLEAN_INCOMPLETE else []
    pending = build_experiments()
    running = []
    completed = []
    killed = []

    print("=" * 40, flush=True)
    print("PatchCaptionProtoSurv tuning_temp3 queue", flush=True)
    print(f"Queue tag: {QUEUE_TAG}", flush=True)
    print(f"Experiments pending: {len(pending)}", flush=True)
    print(f"Archived incomplete logs: {len(archived)}", flush=True)
    print(f"GPU candidates: {GPU_CANDIDATES}", flush=True)
    print(f"GPU memory limit MiB: {GPU_MEMORY_LIMIT_MIB}", flush=True)
    print(f"GPU kill memory MiB: {GPU_KILL_MEMORY_MIB}", flush=True)
    print(f"Max parallel tasks: {MAX_PARALLEL_TASKS}", flush=True)
    print(f"Max tasks per GPU: {MAX_TASKS_PER_GPU}", flush=True)
    print(f"Memory limit GiB: {MEMORY_LIMIT_GIB}", flush=True)
    print(f"Stall minutes: {STALL_MINUTES}", flush=True)
    print(f"DataLoader workers per task: {NUM_WORKERS}", flush=True)
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("=" * 40, flush=True)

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
                    killed.append(task)
                    if REQUEUE_ON_KILL and not complete_result_exists(task):
                        pending.insert(0, task)
                    continue

                if time.time() - task["last_progress_at"] > STALL_MINUTES * 60:
                    kill_task(task, f"stalled_{STALL_MINUTES}min")
                    running.remove(task)
                    killed.append(task)
                    if REQUEUE_ON_KILL and not complete_result_exists(task):
                        pending.append(task)

            while (
                pending
                and len(running) < MAX_PARALLEL_TASKS
                and current_memory_gib() < MEMORY_LIMIT_GIB
            ):
                gpu, usage = select_gpu(running)
                if gpu is None:
                    print(
                        f"WAIT no_gpu_below_limit usage={usage} "
                        f"global_active={global_training_count()} memory={current_memory()}",
                        flush=True,
                    )
                    break

                exp = pending.pop(0)
                task = start_task(exp, gpu)
                running.append(task)
                print(
                    f"START pid={task['proc'].pid} cancer={task['cancer']} "
                    f"gpu={task['gpu']} tag={task['tag']} log={task['log_file']}",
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
                    f"gpu={task['gpu']} tag={task['tag']} returncode={returncode} "
                    f"log={task['log_file']}",
                    flush=True,
                )

            running = still_running
            if pending or running:
                print(
                    f"STATUS running={len(running)} pending={len(pending)} "
                    f"completed={len(completed)} killed={len(killed)} "
                    f"global_active={global_training_count()} "
                    f"memory={current_memory()}",
                    flush=True,
                )
                time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        print("Interrupted, stopping running children", flush=True)
        stop_running(running)
        raise

    print("=" * 40, flush=True)
    print(f"All tuning_temp3 experiments finished at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"Results: grep 'Mean c-index:' {LOG_DIR}/*.log", flush=True)
    print("=" * 40, flush=True)


if __name__ == "__main__":
    main()
