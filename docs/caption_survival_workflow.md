# Caption Survival Workflow

This note explains how the `caption_survival` explainability pipeline works, where the final outputs live, and how to rerun or refine the analysis without re-reading old chat history.

## Goal

The purpose of this workflow is to explain which caption semantics contribute most to survival risk in `PatchCaption`.

There are two layers:

1. `Concept attribution`
   - Uses a fixed pathology concept lexicon.
   - Output is stable and easy to summarize.
   - Output path:
     - `/workspace/PatchCaption/visualization_results/explainability/caption_survival/<CANCER>/model_attribution/PatchCaption/`

2. `Raw phrase attribution`
   - Uses the top survival-attributed patch captions directly, without mapping them to a fixed concept list.
   - Better for showing cancer-specific wording, but noisier.
   - Final output path:
     - `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/`

## Main Inputs

### Per-cancer attribution inputs

For each cancer, the raw phrase visualization reads:

- `top_attributed_caption_patches.csv`
  - Example:
    - `/workspace/PatchCaption/visualization_results/explainability/caption_survival/KIRC/model_attribution/PatchCaption/top_attributed_caption_patches.csv`

These files contain:

- `case_id`
- `patch_index`
- `caption_attribution`
- `top_concept`
- `caption`

### UCEC note

`UCEC` was not originally present in `caption_survival`.

It was later generated with:

```bash
rtk bash -lc 'cd /workspace/PatchCaption && /opt/conda/envs/mil/bin/python scripts/generate_caption_gradient_attribution.py --cancer UCEC --model_name PatchCaption --config /workspace/PatchCaption/configs/UCEC/PatchCaption.yaml --data_root /workspace/data --gpu 6'
```

Current UCEC outputs live at:

- `/workspace/PatchCaption/visualization_results/explainability/caption_survival/UCEC/model_attribution/PatchCaption/`

## Scripts

### 1. Gradient attribution

Script:

- [generate_caption_gradient_attribution.py](/workspace/PatchCaption/scripts/generate_caption_gradient_attribution.py)

What it does:

- Loads a trained `PatchCaption` model.
- Computes positive `Gradient x Input` on the caption branch.
- Aggregates high-attribution caption patches.
- Saves:
  - `model_attributed_caption_concepts.csv`
  - `model_attributed_caption_concepts.png`
  - `top_attributed_caption_patches.csv`
  - `summary.md`

### 2. Raw phrase visualization

Script:

- [visualize_caption_keywords.py](/workspace/PatchCaption/scripts/visualize_caption_keywords.py)

What it does:

- Reads each cancer's `top_attributed_caption_patches.csv`.
- Extracts 2-gram and 3-gram candidate phrases.
- Removes stopwords and weak template fragments.
- Canonicalizes some semantically duplicated phrases.
  - Example:
    - `lung cancer -> lung carcinoma`
    - `round to oval -> oval nuclei`
    - `carcinoma rcc -> renal cell carcinoma`
- Removes some manual noise phrases.
- Removes some substring-style duplicates.
- Produces the final panel plot and CSV.

## Final Output

Keep only this directory for the final raw phrase figure:

- `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/`

Files:

- `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/top_caption_phrases_by_cancer.png`
- `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/top_caption_phrases_by_cancer.csv`
- `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/KIRC_top_caption_phrases.png`
- `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/LIHC_top_caption_phrases.png`
- `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/LUAD_top_caption_phrases.png`
- `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/LUSC_top_caption_phrases.png`
- `/workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz/UCEC_top_caption_phrases.png`

Older versioned directories such as `caption_survival_keyword_viz_v2`, `v3`, `v4`, `v5`, `v6`, and `*_final` were intermediate work and were intentionally removed.

## Current Visualization Rules

The current final figure uses these rules:

1. Only one saved final directory.
2. No `hits` labels on the bars.
3. Small x-axes use scientific notation when appropriate.
4. All cancers use the same red palette family.
5. Within each panel:
   - longer bars are darker
   - shorter bars are lighter
6. Duplicate or containment-like phrases are reduced.
7. The script saves both:
   - one combined five-cancer panel
   - one single-cancer subfigure per cancer

## Important Caveats

### 1. Raw phrase attribution is noisy

These phrases are not gold-standard pathology labels.

They are best interpreted as:

- survival-relevant caption semantics
- not guaranteed diagnostic truth

This matters most for `LUSC`, where caption noise is still relatively high.

### 2. Same-caption double counting was fixed

An earlier issue caused conceptually identical phrases inside the same caption to be counted multiple times after canonicalization.

This especially inflated:

- `LIHC / hepatocellular carcinoma`

The current script now deduplicates canonical phrases within each caption before aggregation.

### 3. Some terms are still only moderately interpretable

Examples:

- `smooth muscle`
- `size shape`
- `pink amorphous`

These may reflect useful morphology, but they should be described cautiously in a paper.

## Recommended Interpretation by Cancer

### Stronger panels

- `LIHC`
  - `hepatocellular carcinoma`
  - `central veins`
  - `trabecular patterns`
- `UCEC`
  - `endometrial carcinoma`
  - `endometrial hyperplasia`
  - `crowded glandular`
- `LUAD`
  - `lung carcinoma`
  - `lung adenocarcinoma`
  - `invasive tumor`

### More cautious panels

- `KIRC`
  - mostly interpretable, but some spindle / smooth-muscle-like wording may reflect caption phrasing rather than strict pathology ontology
- `LUSC`
  - should be framed as tissue damage / stromal / inflammatory semantics rather than clean squamous-specific biological markers

## Rerun Commands

### Rebuild the final raw phrase panel

```bash
rtk bash -lc 'cd /workspace/PatchCaption && /opt/conda/envs/mil/bin/python scripts/visualize_caption_keywords.py --output_dir /workspace/PatchCaption/visualization_results/explainability/caption_survival_keyword_viz'
```

### Regenerate one cancer's attribution CSVs first

Template:

```bash
rtk bash -lc 'cd /workspace/PatchCaption && /opt/conda/envs/mil/bin/python scripts/generate_caption_gradient_attribution.py --cancer <CANCER> --model_name PatchCaption --config /workspace/PatchCaption/configs/<CANCER>/PatchCaption.yaml --data_root /workspace/data --gpu <GPU_ID>'
```

## If A Future Agent Picks This Up

Do these checks first:

1. Verify `top_attributed_caption_patches.csv` exists for every cancer you want to plot.
2. Regenerate the raw phrase panel with `visualize_caption_keywords.py`.
3. Confirm that no versioned output directories are being used as the final result.
4. Be conservative with `LUSC` interpretation.
5. If a top phrase looks suspiciously large, check whether canonicalization merged multiple near-identical phrases from the same caption.
