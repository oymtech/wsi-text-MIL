import argparse
import csv
import json
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index


DEFAULT_PROJECTS = ["TCGA-BRCA", "TCGA-THCA", "TCGA-UCEC", "TCGA-HNSC", "TCGA-COAD"]
GDC_CASES_URL = "https://api.gdc.cancer.gov/cases"


def patient_from_wsi(wsi_id):
    parts = str(wsi_id).split("-")
    if len(parts) < 3 or parts[0] != "TCGA":
        return None
    return "-".join(parts[:3])


def read_patient_cache(path):
    if not path.exists():
        return None
    rows = {}
    with path.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows[row["patient"]] = {
                "patches": int(row["patches"]),
                "wsis": int(row["wsis"]),
            }
    return rows


def scan_pathgen_patients(pathgen_json, out_path):
    pattern = re.compile(rb'"wsi_id"\s*:\s*"([^"]+)"')
    patch_by_patient = Counter()
    wsi_by_patient = defaultdict(set)

    with pathgen_json.open("rb") as f:
        tail = b""
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            buf = tail + chunk
            cutoff = max(0, len(buf) - 1024)
            for match in pattern.finditer(buf):
                if match.start() >= cutoff:
                    continue
                wsi_id = match.group(1).decode("utf-8", "ignore")
                patient = patient_from_wsi(wsi_id)
                if patient is None:
                    continue
                patch_by_patient[patient] += 1
                wsi_by_patient[patient].add(wsi_id)
            tail = buf[cutoff:]

    for match in pattern.finditer(tail):
        wsi_id = match.group(1).decode("utf-8", "ignore")
        patient = patient_from_wsi(wsi_id)
        if patient is None:
            continue
        patch_by_patient[patient] += 1
        wsi_by_patient[patient].add(wsi_id)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write("patient\tpatches\twsis\n")
        for patient in sorted(patch_by_patient):
            f.write(f"{patient}\t{patch_by_patient[patient]}\t{len(wsi_by_patient[patient])}\n")

    return read_patient_cache(out_path)


def post_gdc_cases(patients, fields, batch_size=400):
    rows = []
    for start in range(0, len(patients), batch_size):
        batch = patients[start : start + batch_size]
        filters = {"op": "in", "content": {"field": "submitter_id", "value": batch}}
        params = {
            "filters": json.dumps(filters),
            "fields": ",".join(fields),
            "expand": "diagnoses,demographic,project",
            "format": "JSON",
            "size": str(len(batch)),
        }
        data = urllib.parse.urlencode(params).encode()
        request = urllib.request.Request(GDC_CASES_URL, data=data, method="POST")
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.load(response)
        rows.extend(payload["data"]["hits"])
        time.sleep(0.05)
    return rows


def choose_primary_diagnosis(diagnoses):
    if not diagnoses:
        return {}
    for diagnosis in diagnoses:
        if diagnosis.get("diagnosis_is_primary_disease") is True:
            return diagnosis
    for diagnosis in diagnoses:
        if str(diagnosis.get("classification_of_tumor", "")).lower() == "primary":
            return diagnosis
    return diagnoses[0]


def first_number(*values):
    for value in values:
        if value in (None, "", "Not Reported", "not reported", "--"):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number) and number > 0:
            return number
    return np.nan


def normalize_vital_status(value):
    text = str(value or "").strip().lower()
    if text == "dead":
        return 1
    if text == "alive":
        return 0
    return None


def build_clinical_table(patient_stats, projects, out_path):
    fields = [
        "submitter_id",
        "project.project_id",
        "demographic.vital_status",
        "demographic.days_to_death",
        "diagnoses.days_to_death",
        "diagnoses.days_to_last_follow_up",
        "diagnoses.vital_status",
        "diagnoses.primary_diagnosis",
        "diagnoses.tumor_grade",
        "diagnoses.ajcc_pathologic_stage",
        "diagnoses.figo_stage",
    ]
    patients = sorted(patient_stats)
    hits = post_gdc_cases(patients, fields)

    rows = []
    for hit in hits:
        project_id = hit.get("project", {}).get("project_id")
        if project_id not in projects:
            continue
        patient = hit.get("submitter_id")
        diagnosis = choose_primary_diagnosis(hit.get("diagnoses") or [])
        demographic = hit.get("demographic") or {}
        event = normalize_vital_status(demographic.get("vital_status"))
        if event is None:
            event = normalize_vital_status(diagnosis.get("vital_status"))
        if event is None:
            continue

        days_to_death = first_number(
            demographic.get("days_to_death"),
            diagnosis.get("days_to_death"),
        )
        days_to_last_follow_up = first_number(diagnosis.get("days_to_last_follow_up"))
        duration = days_to_death if event == 1 else days_to_last_follow_up
        if not np.isfinite(duration) or duration <= 0:
            continue

        stats = patient_stats[patient]
        rows.append(
            {
                "patient": patient,
                "project_id": project_id,
                "event": event,
                "duration_days": duration,
                "vital_status": demographic.get("vital_status") or diagnosis.get("vital_status"),
                "days_to_death": days_to_death,
                "days_to_last_follow_up": days_to_last_follow_up,
                "pathgen_patches": stats["patches"],
                "pathgen_wsis": stats["wsis"],
                "primary_diagnosis": diagnosis.get("primary_diagnosis"),
                "tumor_grade": diagnosis.get("tumor_grade"),
                "stage": diagnosis.get("ajcc_pathologic_stage") or diagnosis.get("figo_stage"),
            }
        )

    df = pd.DataFrame(rows).sort_values(["project_id", "patient"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def aggregate_captions(pathgen_json, patients, max_captions, out_path, seed=2026):
    rng_by_patient = {patient: random.Random(seed + idx) for idx, patient in enumerate(sorted(patients))}
    seen = Counter()
    sampled = {patient: [] for patient in patients}

    with pathgen_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data:
        patient = patient_from_wsi(item.get("wsi_id"))
        if patient not in sampled:
            continue
        caption = str(item.get("caption") or "").strip()
        if not caption:
            continue
        seen[patient] += 1
        captions = sampled[patient]
        if len(captions) < max_captions:
            captions.append(caption)
            continue
        replace_idx = rng_by_patient[patient].randint(0, seen[patient] - 1)
        if replace_idx < max_captions:
            captions[replace_idx] = caption

    rows = []
    for patient, captions in sampled.items():
        rows.append(
            {
                "patient": patient,
                "caption_count_used": len(captions),
                "caption_count_seen": seen[patient],
                "text": " ".join(captions),
            }
        )
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def cross_val_caption_cox(project_df, n_splits=3, seed=2026):
    n_events = int(project_df["event"].sum())
    n_samples = len(project_df)
    if n_samples < 40 or n_events < 10:
        return None

    splits = min(n_splits, n_events, n_samples - n_events)
    if splits < 3:
        return None

    docs = project_df["text"].fillna("").to_numpy()
    events = project_df["event"].astype(bool).to_numpy()
    times = project_df["duration_days"].astype(float).to_numpy()
    splitter = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)

    fold_scores = []
    for train_idx, test_idx in splitter.split(docs, events.astype(int)):
        max_components = min(32, len(train_idx) - 2)
        pipeline = make_pipeline(
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                min_df=2,
                max_df=0.95,
                max_features=12000,
                ngram_range=(1, 2),
            ),
            TruncatedSVD(n_components=max_components, random_state=seed),
            StandardScaler(),
        )
        x_train = pipeline.fit_transform(docs[train_idx])
        x_test = pipeline.transform(docs[test_idx])

        train_frame = pd.DataFrame(x_train, columns=[f"z{i}" for i in range(x_train.shape[1])])
        train_frame["duration"] = times[train_idx]
        train_frame["event"] = events[train_idx].astype(int)

        model = CoxPHFitter(penalizer=5.0)
        model.fit(train_frame, duration_col="duration", event_col="event", show_progress=False)
        test_frame = pd.DataFrame(x_test, columns=[f"z{i}" for i in range(x_test.shape[1])])
        risk = model.predict_partial_hazard(test_frame).to_numpy().reshape(-1)
        score = concordance_index(times[test_idx], -risk, events[test_idx].astype(int))
        fold_scores.append(float(score))

    return fold_scores


def summarize_and_screen(clinical_df, caption_df, out_path, seed, folds):
    merged = clinical_df.merge(caption_df, on="patient", how="inner")
    rows = []
    for project_id, project_df in merged.groupby("project_id"):
        print(f"Screening {project_id} ({len(project_df)} patients before filtering)...", flush=True)
        project_df = project_df[
            (project_df["duration_days"] > 0)
            & project_df["event"].isin([0, 1])
            & project_df["text"].fillna("").str.len().gt(0)
        ].copy()
        fold_scores = cross_val_caption_cox(project_df, n_splits=folds, seed=seed)
        events = int(project_df["event"].sum())
        samples = len(project_df)
        row = {
            "project_id": project_id,
            "samples": samples,
            "events": events,
            "event_rate": events / samples if samples else np.nan,
            "median_followup_or_death_days": float(project_df["duration_days"].median()) if samples else np.nan,
            "pathgen_patches": int(project_df["pathgen_patches"].sum()) if samples else 0,
            "caption_seen": int(project_df["caption_count_seen"].sum()) if samples else 0,
            "caption_used": int(project_df["caption_count_used"].sum()) if samples else 0,
            "mean_cindex": np.nan,
            "fold_cindex": "",
            "screen_decision": "skip: insufficient labels",
        }
        if fold_scores:
            mean_score = float(np.mean(fold_scores))
            row["mean_cindex"] = mean_score
            row["fold_cindex"] = ",".join(f"{score:.3f}" for score in fold_scores)
            if events >= 100 and mean_score >= 0.62:
                row["screen_decision"] = "high priority"
            elif events >= 80 and mean_score >= 0.60:
                row["screen_decision"] = "possible"
            else:
                row["screen_decision"] = "low priority"
        rows.append(row)

    result = pd.DataFrame(rows).sort_values(["mean_cindex", "events"], ascending=[False, False])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pathgen-json", default="/mnt/ougy/PenGen/PathGen-1.6M.json")
    parser.add_argument("--out-dir", default="outputs/pathgen_caption_screen")
    parser.add_argument("--projects", nargs="+", default=DEFAULT_PROJECTS)
    parser.add_argument("--max-captions-per-patient", type=int, default=128)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    pathgen_json = Path(args.pathgen_json)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patient_cache_path = out_dir / "pathgen_patients.tsv"
    patient_stats = read_patient_cache(patient_cache_path)
    if patient_stats is None:
        patient_stats = scan_pathgen_patients(pathgen_json, patient_cache_path)

    clinical_path = out_dir / "clinical_labels.csv"
    if clinical_path.exists():
        clinical_df = pd.read_csv(clinical_path)
        clinical_df = clinical_df[clinical_df["project_id"].isin(args.projects)].copy()
    else:
        clinical_df = build_clinical_table(patient_stats, set(args.projects), clinical_path)
    target_patients = set(clinical_df["patient"])

    caption_path = out_dir / "patient_captions.csv"
    if caption_path.exists():
        caption_df = pd.read_csv(caption_path)
        caption_df = caption_df[caption_df["patient"].isin(target_patients)].copy()
    else:
        caption_df = aggregate_captions(
            pathgen_json,
            target_patients,
            args.max_captions_per_patient,
            caption_path,
            seed=args.seed,
        )

    result_path = out_dir / "caption_screen_results.csv"
    result = summarize_and_screen(clinical_df, caption_df, result_path, args.seed, args.folds)

    print(result.to_string(index=False))
    print(f"\nSaved clinical labels: {clinical_path}")
    print(f"Saved sampled captions: {caption_path}")
    print(f"Saved results: {result_path}")


if __name__ == "__main__":
    main()
