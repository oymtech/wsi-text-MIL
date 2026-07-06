#!/usr/bin/env python3
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


ROOT = Path("/mnt/MRI_WSI/tcga_tcia_glioma_paired")
INPUT = ROOT / "metadata" / "tcga_wsi_brats_mri_intersection_labels.tsv"
OUTPUT = ROOT / "metadata" / "tcga_wsi_brats_mri_intersection_labels_survival.tsv"
GDC_CASES_URL = "https://api.gdc.cancer.gov/cases"


def chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def first_non_null(items):
    for item in items:
        if item is not None:
            return item
    return None


def fetch_cases(submitter_ids):
    fields = [
        "submitter_id",
        "project.project_id",
        "demographic.vital_status",
        "demographic.days_to_death",
        "diagnoses.days_to_death",
        "diagnoses.days_to_last_follow_up",
        "diagnoses.primary_diagnosis",
        "diagnoses.tumor_grade",
    ]
    records = {}
    for batch in chunks(submitter_ids, 80):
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
            headers={"User-Agent": "patchcaption-glioma-label-builder/1.0"},
        )
        with urlopen(req, timeout=60) as resp:
            data = json.load(resp)

        for hit in data.get("data", {}).get("hits", []):
            diagnoses = hit.get("diagnoses") or []
            demographic = hit.get("demographic") or {}
            records[hit["submitter_id"]] = {
                "gdc_vital_status": demographic.get("vital_status"),
                "gdc_days_to_death": first_non_null(
                    [demographic.get("days_to_death")]
                    + [diag.get("days_to_death") for diag in diagnoses]
                ),
                "gdc_days_to_last_follow_up": first_non_null(
                    diag.get("days_to_last_follow_up") for diag in diagnoses
                ),
            }
    return records


def normalize_vital_status(value):
    if pd.isna(value):
        return pd.NA
    value_norm = str(value).strip().lower()
    if value_norm in {"dead", "deceased", "1", "true"}:
        return 1
    if value_norm in {"alive", "living", "0", "false"}:
        return 0
    return pd.NA


def main():
    label = pd.read_csv(INPUT, sep="\t")
    submitter_ids = label["submitter_id"].astype(str).tolist()
    gdc = fetch_cases(submitter_ids)

    label["gdc_vital_status"] = label["submitter_id"].map(
        lambda case_id: gdc.get(case_id, {}).get("gdc_vital_status")
    )
    label["gdc_days_to_death"] = label["submitter_id"].map(
        lambda case_id: gdc.get(case_id, {}).get("gdc_days_to_death")
    )
    label["gdc_days_to_last_follow_up"] = label["submitter_id"].map(
        lambda case_id: gdc.get(case_id, {}).get("gdc_days_to_last_follow_up")
    )

    label["vital_status"] = label["vital_status"].combine_first(
        label["gdc_vital_status"].map(normalize_vital_status)
    )
    label["days_to_death"] = label["days_to_death"].combine_first(label["gdc_days_to_death"])
    label["days_to_last_follow_up"] = label["days_to_death"].combine_first(
        label["days_to_last_follow_up"].combine_first(label["gdc_days_to_last_follow_up"])
    )

    label.to_csv(OUTPUT, sep="\t", index=False)

    print(f"Wrote {OUTPUT}")
    print(f"Rows: {len(label)}")
    print("Non-null survival fields:")
    print(label[["days_to_death", "days_to_last_follow_up", "vital_status"]].notna().sum())
    print("Vital status counts:")
    print(label["vital_status"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
