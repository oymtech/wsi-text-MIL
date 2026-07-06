#!/usr/bin/env python3
import json
import os
import re
import subprocess
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "tuning_logs3"
CONFIG_ROOT = ROOT / "configs"
MODEL = "PatchCaptionProtoSurv"


def run(cmd):
    return subprocess.check_output(cmd, text=True, cwd=ROOT)


def gpu_usage():
    output = run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    rows = []
    for line in output.strip().splitlines():
        idx, used, total, util, temp = [part.strip() for part in line.split(",")]
        rows.append(
            {
                "gpu": int(idx),
                "used_mib": int(used),
                "total_mib": int(total),
                "util": int(util),
                "temp_c": int(temp),
            }
        )
    return rows


def memory_gib():
    current = int((Path("/sys/fs/cgroup/memory.current")).read_text().strip())
    maximum = int((Path("/sys/fs/cgroup/memory.max")).read_text().strip())
    return current / 1024**3, maximum / 1024**3


def parse_training_processes():
    output = run(["ps", "-eo", "pid=,ppid=,etime=,cmd="])
    rows = []
    pattern = re.compile(
        r"^(?P<pid>\d+)\s+(?P<ppid>\d+)\s+(?P<etime>\S+)\s+.*main\.py --gpu (?P<gpu>\d+) "
        r"--cancer (?P<cancer>\S+) --model_name PatchCaptionProtoSurv --config (?P<config>\S+)"
    )
    for line in output.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        rows.append(match.groupdict())
    return rows


def parse_queue_processes():
    output = run(["ps", "-eo", "pid=,ppid=,etime=,cmd="])
    rows = []
    for line in output.splitlines():
        if "run_tuning_temp3_queue.py" in line or "run_protocaption3_queue.py" in line:
            rows.append(line.strip())
    return rows


def config_signature_from_cfg(cfg):
    model_cfg = cfg["model"]
    return (
        round(float(model_cfg.get("proto_weight", 0.0)), 10),
        round(float(model_cfg.get("proto_contrast_weight", 0.0)), 10),
        round(float(model_cfg.get("proto_scale", 0.0)), 10),
    )


def log_signature(log_path):
    text = log_path.read_text(errors="ignore")
    if "Mean c-index:" not in text:
        return None
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{'model':"):
            cfg = eval(stripped, {"__builtins__": {}}, {})
            return config_signature_from_cfg(cfg)
    return None


def completed_signatures():
    done = {}
    for log_path in LOG_DIR.glob(f"{MODEL}_*.log"):
        sig = log_signature(log_path)
        if sig is None:
            continue
        done[log_path.name] = sig
    return done


def experiment_plan():
    experiments = []
    for config_path in sorted(CONFIG_ROOT.glob("*/tuning_temp3/*.yaml")):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        experiments.append(
            {
                "cancer": config_path.parts[-3],
                "config": str(config_path.relative_to(ROOT)),
                "signature": config_signature_from_cfg(cfg),
            }
        )
    return experiments


def latest_progress(log_path):
    text = log_path.read_text(errors="ignore")
    matches = re.findall(r"(Fold\d+ Epoch \d+/150|Mean c-index: [0-9.]+|Test c-index: [0-9.]+)", text)
    return matches[-4:]


def build_report():
    done = completed_signatures()
    experiments = experiment_plan()
    done_sigs = set(done.values())
    completed = [exp for exp in experiments if exp["signature"] in done_sigs]
    pending = [exp for exp in experiments if exp["signature"] not in done_sigs]

    active_logs = sorted(LOG_DIR.glob(f"{MODEL}_*.log"))
    active_open = [log for log in active_logs if "Mean c-index:" not in log.read_text(errors="ignore")]

    mem_used, mem_max = memory_gib()
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total_experiments": len(experiments),
            "completed_experiments": len(completed),
            "remaining_experiments": len(pending),
            "active_training_processes": len(parse_training_processes()),
            "active_tuning_logs": len(active_open),
            "memory_gib": round(mem_used, 2),
            "memory_limit_gib": round(mem_max, 2),
        },
        "queues": parse_queue_processes(),
        "gpus": gpu_usage(),
        "training_processes": parse_training_processes(),
        "completed": completed,
        "remaining": pending,
        "open_logs": [
            {
                "log": str(log.relative_to(ROOT)),
                "progress": latest_progress(log),
            }
            for log in active_open
        ],
    }
    return report


def main():
    report = build_report()
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
