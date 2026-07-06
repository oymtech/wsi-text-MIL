import argparse
import ast
import csv
import re
from pathlib import Path


RESULT_RE = re.compile(r"Model\s+(\S+)\s+c-index:\s+(\[.*\])")
MEAN_RE = re.compile(r"Mean c-index:\s+([0-9.]+)")


def parse_log(path: Path):
    text = path.read_text(errors="ignore")
    result_match = RESULT_RE.search(text)
    mean_match = MEAN_RE.search(text)
    if result_match is None or mean_match is None:
        return None

    model = result_match.group(1)
    fold_values = ast.literal_eval(result_match.group(2))
    fold_values = [float(v) for v in fold_values]

    name = path.stem
    parts = name.split("_")
    cancer = parts[1] if len(parts) > 1 else "unknown"

    return {
        "model": model,
        "cancer": cancer,
        "mean_cindex": float(mean_match.group(1)),
        "fold_cindex": fold_values,
        "log": str(path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", default="baseline_logs/patch_only_queue")
    parser.add_argument("--out", default="baseline_logs/patch_only_results.csv")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.log_dir).glob("*.log")):
        row = parse_log(path)
        if row is not None:
            rows.append(row)

    rows.sort(key=lambda r: (r["cancer"], r["model"], r["log"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["cancer", "model", "mean_cindex", "fold_cindex", "log"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
