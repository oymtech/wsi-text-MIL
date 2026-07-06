import argparse
import re
import subprocess
import time
from collections import deque
from pathlib import Path


DEFAULT_TASKS = [
    ("MeanMIL", "LUAD"),
    ("MeanMIL", "LUSC"),
    ("MaxMIL", "LIHC"),
    ("MaxMIL", "LUAD"),
    ("MaxMIL", "LUSC"),
    ("GatedABMIL", "LIHC"),
    ("GatedABMIL", "LUAD"),
    ("GatedABMIL", "LUSC"),
    ("DSMILSurv", "KIRC"),
    ("DSMILSurv", "LIHC"),
    ("DSMILSurv", "LUAD"),
    ("DSMILSurv", "LUSC"),
    ("LinMILSurv", "KIRC"),
    ("LinMILSurv", "LIHC"),
    ("LinMILSurv", "LUAD"),
    ("LinMILSurv", "LUSC"),
    ("MoMILSurv", "KIRC"),
    ("MoMILSurv", "LIHC"),
    ("MoMILSurv", "LUAD"),
    ("MoMILSurv", "LUSC"),
    ("PTCMILSurv", "KIRC"),
    ("PTCMILSurv", "LIHC"),
    ("PTCMILSurv", "LUAD"),
    ("PTCMILSurv", "LUSC"),
    ("ASMILSurv", "KIRC"),
    ("ASMILSurv", "LIHC"),
    ("ASMILSurv", "LUAD"),
    ("ASMILSurv", "LUSC"),
]


def has_result(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    return "Mean c-index:" in log_path.read_text(errors="ignore")


def latest_log(log_dir: Path, model: str, cancer: str):
    logs = sorted(log_dir.glob(f"{model}_{cancer}_*.log"))
    return logs[-1] if logs else None


def parse_tasks(task_args):
    if not task_args:
        return DEFAULT_TASKS
    tasks = []
    for task in task_args:
        if ":" not in task:
            raise ValueError(f"Task must be MODEL:CANCER, got {task}")
        model, cancer = task.split(":", 1)
        tasks.append((model, cancer))
    return tasks


def launch(model, cancer, gpu, log_dir):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{model}_{cancer}_GPU{gpu}_{stamp}.log"
    cmd = (
        "cd /workspace/PatchCaption && "
        "source /opt/conda/etc/profile.d/conda.sh && "
        "conda activate mil && "
        f"python main.py --gpu {gpu} --cancer {cancer} --model_name {model}"
    )
    with log_path.open("w") as out:
        proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    print(f"[run] pid={proc.pid} gpu={gpu} {model} {cancer} -> {log_path}", flush=True)
    return proc, log_path


def existing_main_jobs(known_pids):
    jobs = {}
    try:
        output = subprocess.check_output(["ps", "-eo", "pid=,ppid=,args="], text=True)
    except subprocess.SubprocessError:
        return jobs

    candidates = []
    for line in output.splitlines():
        if "python main.py" not in line or "--gpu" not in line:
            continue
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3:
            continue
        pid = int(parts[0])
        ppid = int(parts[1])
        if pid in known_pids:
            continue
        candidates.append((pid, ppid, parts[2]))

    candidate_pids = {pid for pid, _, _ in candidates}
    for pid, ppid, cmd in candidates:
        if ppid in candidate_pids:
            continue
        match = re.search(r"--gpu\s+(\d+)", cmd)
        if match:
            jobs[pid] = int(match.group(1))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", nargs="+", type=int, default=[7, 6, 1, 2])
    parser.add_argument("--log-dir", default="baseline_logs/patch_only_queue")
    parser.add_argument("--tasks", nargs="*", help="Optional MODEL:CANCER task list.")
    parser.add_argument("--skip-done", action="store_true")
    parser.add_argument("--max-running", type=int, default=4)
    parser.add_argument("--respect-existing-main", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    queue = deque()
    for model, cancer in parse_tasks(args.tasks):
        existing = latest_log(log_dir, model, cancer)
        if args.skip_done and existing is not None and has_result(existing):
            print(f"[skip] {model} {cancer}: {existing}", flush=True)
            continue
        queue.append((model, cancer))

    running = {}
    while queue or running:
        own_gpus = {job["gpu"] for job in running.values()}
        existing_jobs = existing_main_jobs(set(running)) if args.respect_existing_main else {}
        occupied_gpus = own_gpus | set(existing_jobs.values())
        running_count = len(running) + len(existing_jobs)
        available_gpus = deque(gpu for gpu in args.gpus if gpu not in occupied_gpus)

        while queue and available_gpus and running_count < args.max_running:
            gpu = available_gpus.popleft()
            model, cancer = queue.popleft()
            proc, log_path = launch(model, cancer, gpu, log_dir)
            running[proc.pid] = {"proc": proc, "gpu": gpu, "model": model, "cancer": cancer, "log": log_path}
            running_count += 1

        time.sleep(args.poll_seconds)

        for pid, job in list(running.items()):
            ret = job["proc"].poll()
            if ret is None:
                continue
            status = "done" if ret == 0 else f"failed exit={ret}"
            print(
                f"[{status}] pid={pid} gpu={job['gpu']} {job['model']} {job['cancer']} log={job['log']}",
                flush=True,
            )
            del running[pid]


if __name__ == "__main__":
    main()
