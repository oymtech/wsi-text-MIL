#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


DEFAULT_REPORTS = Path("/mnt/ougy/ClinicalReport/TCGA_Reports.csv")
DEFAULT_MANIFEST = Path(
    "/mnt/MRI_WSI/tcga_tcia_glioma_paired/metadata/gdc_open_wsi_manifest.tsv"
)
DEFAULT_OUTPUT = Path("/mnt/ougy/ClinicalReport/TCGA-LGG.csv")
DEFAULT_DATA_OUTPUT = Path("/workspace/data/LGG/TCGA-LGG.csv")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract TCGA-LGG pathology reports from the pan-TCGA report CSV."
    )
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-output", type=Path, default=DEFAULT_DATA_OUTPUT)
    parser.add_argument(
        "--case-list",
        type=Path,
        default=None,
        help="Optional newline-delimited case list. If omitted, all TCGA-LGG WSI manifest cases are used.",
    )
    return parser.parse_args()


def load_case_ids(args):
    if args.case_list is not None:
        with open(args.case_list) as f:
            return {line.strip() for line in f if line.strip()}

    manifest = pd.read_csv(args.manifest, sep="\t")
    return set(
        manifest.loc[manifest["project_id"].eq("TCGA-LGG"), "submitter_id"].astype(str)
    )


def main():
    args = parse_args()
    case_ids = load_case_ids(args)

    reports = pd.read_csv(args.reports, usecols=["patient_filename", "text"])
    reports["case_submitter_id"] = reports["patient_filename"].astype(str).str[:12]
    lgg = reports[reports["case_submitter_id"].isin(case_ids)].copy()
    lgg = lgg.sort_values("case_submitter_id").reset_index(drop=True)

    cols = ["patient_filename", "case_submitter_id", "text"]
    for output in [args.output, args.data_output]:
        if output is None:
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        lgg[cols].to_csv(output, index=False)
        print(f"Wrote {output}")

    matched = set(lgg["case_submitter_id"])
    print(f"Requested LGG cases: {len(case_ids)}")
    print(f"Matched report rows: {len(lgg)}")
    print(f"Matched unique cases: {lgg['case_submitter_id'].nunique()}")
    print(f"Duplicate report cases: {lgg['case_submitter_id'].duplicated().sum()}")
    print(f"Missing report cases: {len(case_ids - matched)}")


if __name__ == "__main__":
    main()
