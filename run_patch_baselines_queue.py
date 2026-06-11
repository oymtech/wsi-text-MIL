import argparse
import os
import subprocess
import time
from pathlib import Path


DEFAULT_MODELS = [
    "MeanMIL",
    "MaxMIL",
    "ABMIL",
    "GatedABMIL",
    "DSMILSurv",
    "MambaMILv2",
    "TransMIL",
    "RRTMIL",
    "S4MIL",
]
DEFAULT_CANCERS = ["KIRC", "LIHC", "LUAD", "LUSC"]


def has_result(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    text = log_path.read_text(errors="ignore")
    return "Mean c-index:" in text


def latest_log(log_dir: Path, model: str, cancer: str):
    logs = sorted(log_dir.glob(f"{model}_{cancer}_*.log"))
    return logs[-1] if logs else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--cancers", nargs="+", default=DEFAULT_CANCERS)
    parser.add_argument("--log-dir", default="baseline_logs/patch_only_queue")
    parser.add_argument("--skip-done", action="store_true")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    for model in args.models:
        for cancer in args.cancers:
            existing = latest_log(log_dir, model, cancer)
            if args.skip_done and existing is not None and has_result(existing):
                print(f"[skip] {model} {cancer}: {existing}", flush=True)
                continue

            stamp = time.strftime("%Y%m%d_%H%M%S")
            log_path = log_dir / f"{model}_{cancer}_GPU{args.gpu}_{stamp}.log"
            cmd = [
                "bash",
                "-lc",
                (
                    "source /opt/conda/etc/profile.d/conda.sh && "
                    "conda activate mil && "
                    f"python main.py --gpu {args.gpu} --cancer {cancer} --model_name {model}"
                ),
            ]

            print(f"[run] {model} {cancer} -> {log_path}", flush=True)
            with log_path.open("w") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)

            if proc.returncode != 0:
                print(f"[failed] {model} {cancer}: exit {proc.returncode}", flush=True)
            else:
                print(f"[done] {model} {cancer}", flush=True)


if __name__ == "__main__":
    main()
