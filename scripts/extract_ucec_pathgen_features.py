#!/usr/bin/env python3
import argparse
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, local
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import h5py
import pandas as pd
import torch
from tqdm import tqdm

import open_clip
import openslide


DEFAULT_WSI_DIR = Path("/mnt/lwx/pyworkspace/multi-sur/data/TCGA-UCEC/img")
DEFAULT_PATHGEN_JSON = Path("/mnt/ougy/PenGen/PathGen-1.6M.json")
DEFAULT_CLIP_CKPT = Path("/mnt/ougy/OpenModelWeight/PathGen/pathgenclip.pt")
DEFAULT_OUTPUT_ROOT = Path("/workspace/data/UCEC")
GDC_CASES_URL = "https://api.gdc.cancer.gov/cases"


def first_non_null(values):
    for value in values:
        if value is not None:
            return value
    return None


def chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def normalize_status(value):
    if pd.isna(value):
        return pd.NA
    value_norm = str(value).strip().lower()
    if value_norm in {"dead", "deceased", "1", "true"}:
        return 1
    if value_norm in {"alive", "living", "0", "false"}:
        return 0
    return pd.NA


def slide_to_case_id(slide_id):
    parts = slide_id.split("-")
    if len(parts) < 3:
        return None
    return "-".join(parts[:3])


def load_wsi_slides(wsi_dir):
    slide_rows = {}
    case_to_slides = defaultdict(list)
    for wsi_path in sorted(wsi_dir.glob("*.svs")):
        slide_id = wsi_path.stem
        case_id = slide_to_case_id(slide_id)
        if case_id is None:
            continue
        row = {
            "slide_id": slide_id,
            "case_id": case_id,
            "wsi_path": str(wsi_path),
        }
        slide_rows[slide_id] = row
        case_to_slides[case_id].append(slide_id)
    return slide_rows, case_to_slides


def fetch_ucec_survival_labels(case_ids):
    fields = [
        "submitter_id",
        "project.project_id",
        "demographic.vital_status",
        "demographic.days_to_death",
        "diagnoses.days_to_last_follow_up",
        "diagnoses.primary_diagnosis",
        "diagnoses.tumor_grade",
        "diagnoses.ajcc_pathologic_stage",
        "diagnoses.figo_stage",
    ]
    records = {}
    for batch in chunks(sorted(case_ids), 80):
        filters = {
            "op": "in",
            "content": {
                "field": "submitter_id",
                "value": batch,
            },
        }
        params = urlencode(
            {
                "filters": json.dumps(filters),
                "fields": ",".join(fields),
                "format": "JSON",
                "size": str(len(batch)),
            }
        )
        req = Request(
            f"{GDC_CASES_URL}?{params}",
            headers={"User-Agent": "patchcaption-ucec-pathgen/1.0"},
        )
        with urlopen(req, timeout=60) as resp:
            hits = json.load(resp).get("data", {}).get("hits", [])

        for hit in hits:
            if hit.get("project", {}).get("project_id") != "TCGA-UCEC":
                continue
            diagnoses = hit.get("diagnoses") or []
            demographic = hit.get("demographic") or {}
            days_to_death = demographic.get("days_to_death")
            days_to_last_follow_up = first_non_null(
                diag.get("days_to_last_follow_up") for diag in diagnoses
            )
            observation_time = (
                days_to_death if days_to_death is not None else days_to_last_follow_up
            )
            primary_diag = first_non_null(
                diag.get("primary_diagnosis") for diag in diagnoses
            )
            tumor_grade = first_non_null(diag.get("tumor_grade") for diag in diagnoses)
            stage = first_non_null(
                (
                    diag.get("ajcc_pathologic_stage") or diag.get("figo_stage")
                    for diag in diagnoses
                )
            )
            records[hit["submitter_id"]] = {
                "case_submitter_id": hit["submitter_id"],
                "days_to_last_follow_up": observation_time,
                "days_to_last_follow_up_norm": None,
                "vital_status": normalize_status(demographic.get("vital_status")),
                "project_id": "TCGA-UCEC",
                "cohort_label": "UCEC",
                "days_to_death": days_to_death,
                "raw_days_to_last_follow_up": days_to_last_follow_up,
                "gdc_vital_status": demographic.get("vital_status"),
                "primary_diagnosis": primary_diag,
                "tumor_grade": tumor_grade,
                "stage": stage,
            }
    return records


def collect_pathgen_ucec_items(pathgen_json, slide_rows, cache_path=None, refresh_cache=False):
    if cache_path is not None and cache_path.exists() and not refresh_cache:
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        return defaultdict(list, cached)

    by_case = defaultdict(list)
    with open(pathgen_json, "r", encoding="utf-8") as f:
        pathgen_items = json.load(f)

    for item in tqdm(pathgen_items, desc="Scanning PathGen JSON"):
        raw_slide_id = str(item.get("wsi_id", ""))
        slide_id = raw_slide_id.split(".")[0]
        row = slide_rows.get(slide_id)
        if row is None:
            continue
        position = item.get("position")
        if position is None or len(position) != 2:
            continue
        by_case[row["case_id"]].append(
            {
                "slide_id": slide_id,
                "wsi_path": row["wsi_path"],
                "position": [int(position[0]), int(position[1])],
                "caption": item.get("caption", ""),
            }
        )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(by_case, f)
    return by_case


def read_patch(slide_cache, wsi_path, position, patch_size):
    slide = slide_cache.get(wsi_path)
    if slide is None:
        if not os.path.exists(wsi_path):
            raise FileNotFoundError(wsi_path)
        slide = openslide.OpenSlide(wsi_path)
        slide_cache[wsi_path] = slide
    return slide.read_region(tuple(position), 0, (patch_size, patch_size)).convert("RGB")


def encode_batch(model, tokenizer, preprocess, device, patches, captions):
    image_input = torch.stack([preprocess(patch) for patch in patches], dim=0).to(device)
    text_input = tokenizer(captions).to(device)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return image_features.float().cpu(), text_features.float().cpu()


def atomic_save_h5(output_file, image_features, text_features, coords):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_file.parent,
        prefix=f".{output_file.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with h5py.File(tmp_path, "w") as h5:
            h5.create_dataset("image_features", data=image_features.numpy())
            h5.create_dataset("text_features", data=text_features.numpy())
            h5.create_dataset("coords", data=coords.numpy())
        tmp_path.replace(output_file)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def process_case(case_id, items, model, tokenizer, preprocess, device, output_file, args):
    if output_file.exists() and not args.force:
        return "exists", len(items)

    image_chunks = []
    text_chunks = []
    coord_chunks = []
    serial_slide_cache = {}
    slide_handles = []
    slide_lock = Lock()
    thread_state = local()

    def read_item(item):
        if args.num_workers <= 1:
            return read_patch(
                serial_slide_cache,
                item["wsi_path"],
                item["position"],
                args.patch_size,
            )

        slide_cache = getattr(thread_state, "slide_cache", None)
        if slide_cache is None:
            slide_cache = {}
            thread_state.slide_cache = slide_cache

        slide = slide_cache.get(item["wsi_path"])
        if slide is None:
            if not os.path.exists(item["wsi_path"]):
                raise FileNotFoundError(item["wsi_path"])
            slide = openslide.OpenSlide(item["wsi_path"])
            slide_cache[item["wsi_path"]] = slide
            with slide_lock:
                slide_handles.append(slide)
        return slide.read_region(
            tuple(item["position"]),
            0,
            (args.patch_size, args.patch_size),
        ).convert("RGB")

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as executor:
            for start in range(0, len(items), args.batch_size):
                batch = items[start : start + args.batch_size]
                if args.num_workers > 1:
                    patches = list(executor.map(read_item, batch))
                else:
                    patches = [read_item(item) for item in batch]
                captions = [item["caption"] for item in batch]
                image_features, text_features = encode_batch(
                    model, tokenizer, preprocess, device, patches, captions
                )
                coords = torch.tensor(
                    [item["position"] for item in batch],
                    dtype=torch.long,
                )
                image_chunks.append(image_features)
                text_chunks.append(text_features)
                coord_chunks.append(coords)
    finally:
        for slide in serial_slide_cache.values():
            slide.close()
        for slide in slide_handles:
            slide.close()

    atomic_save_h5(
        output_file,
        torch.cat(image_chunks, dim=0),
        torch.cat(text_chunks, dim=0),
        torch.cat(coord_chunks, dim=0),
    )
    return "written", len(items)


def write_label_map(output_root, labels, processed_case_ids, output_name="label_modality_map.csv"):
    rows = []
    for case_id in sorted(processed_case_ids):
        row = labels.get(case_id)
        if row is None:
            continue
        if pd.isna(row["vital_status"]) or pd.isna(row["days_to_last_follow_up"]):
            continue
        if float(row["days_to_last_follow_up"]) < 0:
            continue
        rows.append(row)
    label = pd.DataFrame(rows)
    if len(label) == 0:
        raise RuntimeError("No processed UCEC cases have valid survival labels")
    max_time = label["days_to_last_follow_up"].astype(float).max()
    label["days_to_last_follow_up_norm"] = (
        label["days_to_last_follow_up"].astype(float) / max_time
    )
    main_cols = [
        "case_submitter_id",
        "days_to_last_follow_up",
        "days_to_last_follow_up_norm",
        "vital_status",
    ]
    extra_cols = [col for col in label.columns if col not in main_cols]
    label = label[main_cols + extra_cols]
    output_file = output_root / output_name
    label.to_csv(output_file, index=False)
    return label


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract TCGA-UCEC PathGenCLIP image/text features into PatchCaption format."
    )
    parser.add_argument("--wsi-dir", type=Path, default=DEFAULT_WSI_DIR)
    parser.add_argument("--pathgen-json", type=Path, default=DEFAULT_PATHGEN_JSON)
    parser.add_argument("--clip-ckpt", type=Path, default=DEFAULT_CLIP_CKPT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Threads for reading WSI patches before GPU encoding. Use 1 for serial reads.",
    )
    parser.add_argument("--patch-size", type=int, default=672)
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="PathGen UCEC item cache. Defaults to <output-root>/pathgen_ucec_items.json.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")

    slide_rows, case_to_slides = load_wsi_slides(args.wsi_dir)
    print(f"TCGA-UCEC local WSI cases: {len(case_to_slides)}")
    print(f"TCGA-UCEC local WSI slides: {len(slide_rows)}")

    by_case = collect_pathgen_ucec_items(
        args.pathgen_json,
        slide_rows,
        cache_path=args.cache_path or args.output_root / "pathgen_ucec_items.json",
        refresh_cache=args.refresh_cache,
    )
    case_ids = sorted(by_case)
    if args.limit_cases is not None:
        case_ids = case_ids[: args.limit_cases]
    print(f"PathGen-matched UCEC cases: {len(by_case)}")
    print(f"Cases selected for this run: {len(case_ids)}")
    print(f"Patch/caption entries selected: {sum(len(by_case[c]) for c in case_ids)}")

    labels = fetch_ucec_survival_labels(case_ids)
    valid_label_ids = {
        case_id
        for case_id, row in labels.items()
        if not pd.isna(row["vital_status"])
        and not pd.isna(row["days_to_last_follow_up"])
        and float(row["days_to_last_follow_up"]) >= 0
    }
    case_ids = [case_id for case_id in case_ids if case_id in valid_label_ids]
    if args.num_shards > 1:
        case_ids = [
            case_id
            for idx, case_id in enumerate(case_ids)
            if idx % args.num_shards == args.shard_index
        ]
        print(
            f"Shard {args.shard_index}/{args.num_shards}: "
            f"{len(case_ids)} cases selected after label filtering"
        )
    print(f"Selected cases with valid survival labels: {len(case_ids)}")
    label_status = pd.Series(
        [int(labels[case_id]["vital_status"]) for case_id in case_ids],
        name="vital_status",
    )
    print("Selected survival label distribution:")
    print(label_status.value_counts(dropna=False).sort_index())

    if args.dry_run:
        return

    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    )
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16",
        pretrained=str(args.clip_ckpt),
    )
    model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-16")

    img_dir = args.output_root / "img"
    processed = set()
    for case_id in tqdm(case_ids, desc="Extracting UCEC cases"):
        status, n_items = process_case(
            case_id,
            by_case[case_id],
            model,
            tokenizer,
            preprocess,
            device,
            img_dir / f"{case_id}.h5",
            args,
        )
        if status in {"exists", "written"}:
            processed.add(case_id)
        tqdm.write(f"{case_id}: {status} ({n_items} patches)")

    label_name = "label_modality_map.csv"
    if args.num_shards > 1:
        label_name = f"label_modality_map.shard{args.shard_index}_of_{args.num_shards}.csv"
    label = write_label_map(args.output_root, labels, processed, label_name)
    print(f"Wrote {args.output_root / label_name}")
    print(f"Processed cases with labels: {len(label)}")
    print(label["vital_status"].value_counts(dropna=False).sort_index())


if __name__ == "__main__":
    main()
