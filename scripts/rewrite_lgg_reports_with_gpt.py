#!/usr/bin/env python3
import argparse
import os
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm


DEFAULT_INPUT = Path("/mnt/ougy/ClinicalReport/TCGA-LGG-PathGen.csv")
DEFAULT_OUTPUT = Path("/mnt/ougy/ClinicalReport/GPTClean/LGG3/TCGA-LGG-PathGen-clean.csv")
DEFAULT_DATA_OUTPUT = Path("/workspace/data/LGG/TCGA-LGG-PathGen-clean.csv")


SYSTEM_PROMPT = (
    "You rewrite pathology reports for cancer research. Return exactly one plain "
    "English paragraph and nothing else. Do not invent information that is not "
    "supported by the report."
)


USER_PROMPT_TEMPLATE = """这是{cancer}的report。请结合{cancer}的癌症背景知识，把下面的病理报告重写成一段英文。

要求：
1. 重点描述癌症情况和病人相关病理情况，例如诊断、组织学类型、WHO grade、肿瘤部位、切除/活检情况、坏死、微血管增生、浸润、复发、分子或免疫组化信息等。
2. 可以省略无关的标本处理、签名、编号、染色流程、重复模板和过细的报告格式信息。
3. 只能使用报告中明确支持的信息；如果报告信息很少，就简短说明病理报告可用但细节有限。
4. 只返回一段纯英文文本，不要标题、列表、JSON、Markdown 或任何额外说明。

Report:
{report}"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rewrite raw TCGA-LGG pathology reports into clean English paragraphs with GPT."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-output", type=Path, default=DEFAULT_DATA_OUTPUT)
    parser.add_argument("--cancer", default="lower-grade glioma (TCGA-LGG)")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalize_report(text):
    if pd.isna(text):
        return ""
    text = str(text).replace("\r", " ").replace("\n", " ")
    return " ".join(text.split())


def build_prompt(report, cancer):
    return USER_PROMPT_TEMPLATE.format(cancer=cancer, report=report)


def is_finished(text, retry_errors):
    if pd.isna(text):
        return False
    text = str(text).strip()
    if not text:
        return False
    if retry_errors:
        return not text.startswith("ERROR:")
    return True


def load_existing(output_path, retry_errors):
    if not output_path.exists():
        return pd.DataFrame(columns=["patient_filename", "text"]), set()
    existing = pd.read_csv(output_path)
    if "patient_filename" not in existing.columns or "text" not in existing.columns:
        raise ValueError(f"Existing output has unexpected columns: {output_path}")
    done = {
        row["patient_filename"]
        for _, row in existing.iterrows()
        if is_finished(row["text"], retry_errors)
    }
    existing = existing[existing["patient_filename"].isin(done)].copy()
    return existing, done


def rewrite_report(client, args, report):
    if len(report) < 10:
        return "A pathology report is available for this lower-grade glioma case, but the report contains limited specific diagnostic details."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(report, args.cancer)},
    ]
    last_error = None
    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            last_error = exc
            time.sleep(min(30, 2 ** attempt))
    return f"ERROR: {last_error}"


def save_outputs(df, output_path, data_output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    if data_output_path is not None:
        data_output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_output_path, index=False)


def main():
    args = parse_args()
    source = pd.read_csv(args.input)
    if "patient_filename" not in source.columns or "text" not in source.columns:
        raise ValueError(f"Input must contain patient_filename and text columns: {args.input}")

    source = source[["patient_filename", "text"]].copy()
    source["patient_filename"] = source["patient_filename"].astype(str)
    source["text"] = source["text"].apply(normalize_report)
    source = source.drop_duplicates(subset=["patient_filename"], keep="first")

    if args.limit is not None:
        source = source.head(args.limit).copy()

    if args.dry_run:
        row = source.iloc[0]
        print(f"Input: {args.input}")
        print(f"Output: {args.output}")
        print(f"Rows: {len(source)}")
        print(f"Model: {args.model}")
        print("\n--- Prompt preview ---")
        print(build_prompt(row["text"][:3000], args.cancer))
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is not installed in this Python environment. "
            "Install it or run this script from an environment that has openai."
        ) from exc

    existing, done = load_existing(args.output, args.retry_errors)
    to_process = source[~source["patient_filename"].isin(done)].copy()
    print(f"Input rows: {len(source)}")
    print(f"Existing finished rows: {len(done)}")
    print(f"Rows to process: {len(to_process)}")

    client = OpenAI()
    results = existing.to_dict("records")
    for _, row in tqdm(to_process.iterrows(), total=len(to_process), desc="Rewriting LGG reports"):
        rewritten = rewrite_report(client, args, row["text"])
        results.append({"patient_filename": row["patient_filename"], "text": rewritten})
        final_df = pd.DataFrame(results).drop_duplicates("patient_filename", keep="last")
        final_df = final_df.sort_values("patient_filename").reset_index(drop=True)
        save_outputs(final_df, args.output, args.data_output)
        time.sleep(args.sleep)

    print(f"Wrote {args.output}")
    if args.data_output is not None:
        print(f"Wrote {args.data_output}")
    print(f"Total rows: {len(pd.DataFrame(results).drop_duplicates('patient_filename'))}")


if __name__ == "__main__":
    main()
