# Explainability Visualization Suite

## Overview

This project should avoid describing ABMIL attention as the explanation signal. The current models are Mamba-based patch/caption fusion models, and `PatchCaptionProtoSurv` uses report-derived prototype regularization. The recommended explanation package is:

- Patch heatmap: patch-level risk contribution from occlusion.
- Caption-patch correspondence: PathGen caption text aligned to the same patch coordinates.
- Caption model attribution: caption concepts attributed to the trained survival-risk prediction by Gradient x Input.
- Report guidance: alignment between report prototype assignments and patch-caption prototype assignments.
- KM plot: high/low risk survival separation.

## 1. Patch Heatmap

Script:

```bash
scripts/generate_pathology_heatmap.py
```

Recommended method:

```bash
--method occlusion
```

Interpretation:

For each patch, remove it from the bag and measure the change in predicted risk. High score means the patch contributes more to the high-risk prediction.

## 2. Caption-Patch-Risk Correspondence

Script:

```bash
scripts/generate_caption_patch_explainability.py
```

Without model weights, it still produces patch-caption correspondence and image/text feature similarity:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python scripts/generate_caption_patch_explainability.py \
  --case_id TCGA-2E-A9G8 \
  --cancer UCEC \
  --save_dir visualization_results/explainability/caption_patch
```

With model weights, it adds risk contribution:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python scripts/generate_caption_patch_explainability.py \
  --case_id TCGA-2E-A9G8 \
  --cancer UCEC \
  --model_name PatchCaption \
  --config configs/UCEC/heatmap/PatchCaption_best_pc_save.yaml \
  --weight saved_models/UCEC/PatchCaption/0.pth \
  --gpu 4 \
  --method occlusion
```

Outputs:

- `patch_caption_scores.csv`: coordinates, captions, feature cosine, optional risk contribution.
- `importance_score_scatter.png` or `image_text_cosine_scatter.png`.
- `top_patch_caption_panel.png`.
- `top_patch_captions.md`.

This directly supports figures showing that each caption is tied to the same WSI coordinate as the patch.

## 3. Caption Model Attribution

Script:

```bash
scripts/generate_caption_gradient_attribution.py
```

Gradient x Input mode with saved model weights:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python scripts/generate_caption_gradient_attribution.py \
  --cancer KIRC \
  --model_name PatchCaption \
  --fold all \
  --split test \
  --gpu 0
```

Outputs:

- `model_attributed_caption_concepts.csv`.
- `model_attributed_caption_concepts.png`.
- `top_attributed_caption_patches.csv`.
- `summary.md`.

Use this to show which caption-derived pathology concepts the trained model uses when predicting higher survival risk. This replaces label-surrogate or vocabulary-enrichment plots.

## 4. Report Guidance

Script:

```bash
scripts/generate_report_guidance_explainability.py
```

Example after saving `PatchCaptionProtoSurv` checkpoints:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python scripts/generate_report_guidance_explainability.py \
  --cancer UCEC \
  --model_name PatchCaptionProtoSurv \
  --config <best_pcr_config.yaml> \
  --weight saved_models/UCEC/PatchCaptionProtoSurv/0.pth \
  --fold 0 \
  --split test \
  --gpu 4
```

Outputs:

- `report_guidance_scores.csv`: per-case KL, cosine, entropy, top prototype match.
- `prototype_assignments.npz`.
- `mean_prototype_assignment.png`.
- `alignment_scatter.png`.
- `top_prototype_counts.png`.
- `summary.md`.

Important wording:

`PatchCaptionProtoSurv` uses reports as a semantic teacher during training. At inference, predictions are made from patch-caption features and learned report prototypes. Therefore, report guidance should be visualized as prototype alignment, not as direct report attention.

## 5. KM Plot

Script:

```bash
scripts/generate_km_plot.py
```

After checkpoints are saved:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python scripts/generate_km_plot.py \
  --cancer UCEC \
  --model_name PatchCaption \
  --config configs/UCEC/heatmap/PatchCaption_best_pc_save.yaml \
  --weight_template 'saved_models/{cancer}/{model}/{fold}.pth' \
  --fold all \
  --split test \
  --gpu 4 \
  --save_csv
```

## Checkpoint Dependency

Most UCEC tuning jobs were run with `save_model=false`, so explainability methods that require model predictions need a saved checkpoint. The prepared config for the current best UCEC p+c run is:

```bash
configs/UCEC/heatmap/PatchCaption_best_pc_save.yaml
```

Run it once with `save_model=true`, then generate heatmaps, KM plots, and caption-risk visualizations from the saved weights.
