import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


RUN_GROUPS = {
    "caption_weight": ROOT / "logs" / "lgg315_caption_weight",
    "extra_dropout": ROOT / "logs" / "lgg315_extra_dropout",
    "patch_caption_tuning": ROOT / "logs" / "lgg315_tuning",
    "caption": ROOT / "logs" / "lgg315_caption",
    "p_then_pc": ROOT / "logs" / "lgg315_experiments",
}


def parse_log(path):
    text = path.read_text(errors="ignore")
    cindex_matches = re.findall(r"Model ([^ ]+) c-index: \[(.*?)\]", text)
    mean_matches = re.findall(r"Mean c-index: ([0-9.]+)", text)
    if not cindex_matches or not mean_matches:
        return None

    model, fold_text = cindex_matches[-1]
    folds = [float(value.strip().strip("'\"")) for value in fold_text.split(",")]
    mean = float(mean_matches[-1])

    cfg = None
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and "'model':" in stripped:
            try:
                cfg = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                cfg = None
            break

    model_cfg = (cfg or {}).get("model", {})
    training_cfg = (cfg or {}).get("training", {})
    tuning_cfg = (cfg or {}).get("lgg315_tuning", {})
    extra_cfg = (cfg or {}).get("lgg315_extra_dropout", {})
    caption_weight_cfg = (cfg or {}).get("lgg315_caption_weight", {})
    return {
        "model": model,
        "mean": mean,
        "folds": folds,
        "dropout1": model_cfg.get("dropout1"),
        "dropout2": model_cfg.get("dropout2"),
        "dropout": model_cfg.get("dropout"),
        "caption_weight": model_cfg.get("caption_weight"),
        "lr": training_cfg.get("lr"),
        "tag": caption_weight_cfg.get("tag", tuning_cfg.get("tag", extra_cfg.get("tag", path.stem))),
        "path": path,
    }


def main():
    rows = []
    for group, log_dir in RUN_GROUPS.items():
        if not log_dir.exists():
            continue
        for path in sorted(log_dir.glob("*.log")):
            parsed = parse_log(path)
            if parsed is None:
                continue
            parsed["group"] = group
            rows.append(parsed)

    rows.sort(key=lambda row: row["mean"], reverse=True)

    print("group\tmodel\ttag\tmean\tfolds\tdropout\tdropout1\tdropout2\tcaption_weight\tlr\tlog")
    for row in rows:
        folds = ",".join(f"{value:.3f}" for value in row["folds"])
        print(
            f"{row['group']}\t{row['model']}\t{row['tag']}\t{row['mean']:.3f}\t"
            f"{folds}\t{row['dropout']}\t{row['dropout1']}\t{row['dropout2']}\t"
            f"{row['caption_weight']}\t{row['lr']}\t"
            f"{row['path'].relative_to(ROOT)}"
        )


if __name__ == "__main__":
    main()
