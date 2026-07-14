# Pathology Heatmap Notes

## Why not ABMIL attention

The old `/mnt/ougy/old_118_backup/LDP-VAE/` visualization code can be reused for WSI coordinate rendering, thumbnail overlay, smoothing, and top-patch panels. Its attention score, however, comes from an ABMIL-like attention module, so it is not the right explanation signal for the current PatchCaption experiments.

For this project, the preferred score is model-derived patch importance:

- `occlusion`: remove one patch at a time and measure the risk change. This is architecture-agnostic and is the safest choice for the paper.
- `intrinsic`: use the current model's own pooling weights. This is fast, but should be described as an internal pooling score, not ABMIL attention.

## Current Script

Script:

```bash
scripts/generate_pathology_heatmap.py
```

Outputs:

- `<case_id>_scores.npz`: coordinates, raw scores, normalized scores, base risk.
- `<case_id>_coord_heatmap.png`: coordinate-only heatmap, works without SVS.
- `<case_id>_wsi_overlay.png`: heatmap over WSI thumbnail, if SVS is found.
- `<case_id>_top_patches.png`: top scored pathology patches.
- `<case_id>_paper_panel.png`: optional paper-style panel with WSI thumbnail, heatmap, and Top-K patches when `--save_panel` is used.

## Dense Heatmap Rule

For paper figures, prefer dense WSI features instead of the sparse training features in `/workspace/data/{cancer}/img`.

The older LDP-VAE workflow in `/mnt/ougy/old_118_backup/LDP-VAE/PATHOLOGY_HEATMAP_WORKFLOW_CN.md` makes the key point clearly: training-time sparse MIL features may cover only hundreds to around one thousand patches, so direct heatmaps can look incomplete and blocky. The better workflow is:

1. Re-sample dense tissue patches from the original WSI.
2. Extract dense PathGen image features.
3. Compute patch-level scores with the trained model's pathology branch.
4. Map those scores back to the WSI thumbnail with percentile normalization, overlap averaging, normalized smoothing, and alpha blending.

In this project, dense KIRC features already exist at:

```text
/mnt/ougy/WSI/KIRC/img_dense
```

These dense H5 files currently contain `image_features`, `coords`, and `tissue_ratio`, but not `text_features`. Therefore, for `PatchCaption` dense pathology heatmaps, use `--method intrinsic --score_source image`. This visualizes the pathology/image branch score from the trained PatchCaption model, not ABMIL attention and not caption-guided occlusion.

## KIRC Dense Example

The following command has been tested and generates a full WSI overlay plus a paper-style panel:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python scripts/generate_pathology_heatmap.py \
  --case_id TCGA-BP-4983 \
  --cancer KIRC \
  --model_name PatchCaption \
  --config configs/KIRC/PatchCaption.yaml \
  --weight saved_models/KIRC/PatchCaption/0.pth \
  --gpu 1 \
  --method intrinsic \
  --score_source image \
  --feature_dir /mnt/ougy/WSI/{cancer}/img_dense \
  --min_patches 2000 \
  --level 2 \
  --top_k 5 \
  --alpha 0.55 \
  --cmap coolwarm \
  --smooth 0.25 \
  --save_panel
```

Generated files:

```text
visualization_results/pathology_heatmaps/KIRC/PatchCaption/dense_intrinsic/TCGA-BP-4983_wsi_overlay.png
visualization_results/pathology_heatmaps/KIRC/PatchCaption/dense_intrinsic/TCGA-BP-4983_top_patches.png
visualization_results/pathology_heatmaps/KIRC/PatchCaption/dense_intrinsic/TCGA-BP-4983_paper_panel.png
visualization_results/pathology_heatmaps/KIRC/PatchCaption/dense_intrinsic/TCGA-BP-4983_coord_heatmap.png
visualization_results/pathology_heatmaps/KIRC/PatchCaption/dense_intrinsic/TCGA-BP-4983_scores.npz
```

## UCEC p+c Heatmap Flow

The completed best UCEC `p+c` run used `dropout=0.5, dropout1=0.0, dropout2=0.0`, but the tuning run did not save checkpoints. Re-run this one config once to save fold weights:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
PATCHCAPTION_NUM_WORKERS=2 \
/opt/conda/envs/mil/bin/python main.py \
  --gpu 4 \
  --cancer UCEC \
  --model_name PatchCaption \
  --config configs/UCEC/heatmap/PatchCaption_best_pc_save.yaml
```

Then draw a heatmap for a case and fold:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python scripts/generate_pathology_heatmap.py \
  --case_id TCGA-2E-A9G8 \
  --cancer UCEC \
  --model_name PatchCaption \
  --config configs/UCEC/heatmap/PatchCaption_best_pc_save.yaml \
  --weight saved_models/UCEC/PatchCaption/0.pth \
  --gpu 4 \
  --method occlusion
```

Fast internal pooling version:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python scripts/generate_pathology_heatmap.py \
  --case_id TCGA-2E-A9G8 \
  --cancer UCEC \
  --model_name PatchCaption \
  --config configs/UCEC/heatmap/PatchCaption_best_pc_save.yaml \
  --weight saved_models/UCEC/PatchCaption/0.pth \
  --gpu 4 \
  --method intrinsic
```

## UCEC p+c+r

For `p+c+r`, use the same script with `PatchCaptionProtoSurv` after the p+c+r sweep identifies the best configuration and a checkpoint is saved:

```bash
/opt/conda/envs/mil/bin/python scripts/generate_pathology_heatmap.py \
  --case_id TCGA-2E-A9G8 \
  --cancer UCEC \
  --model_name PatchCaptionProtoSurv \
  --config <best_pcr_config.yaml> \
  --weight saved_models/UCEC/PatchCaptionProtoSurv/0.pth \
  --gpu 4 \
  --method occlusion
```

## KM Plot

KM visualization script:

```bash
scripts/generate_km_plot.py
```

After checkpoints are available, draw a 5-fold test-set KM plot from model-predicted risk:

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
  --time_unit days \
  --save_csv
```

The script also accepts a prediction CSV with columns `case_id,time,event,risk`:

```bash
/opt/conda/envs/mil/bin/python scripts/generate_km_plot.py \
  --prediction_csv path/to/risk_scores.csv \
  --save_dir visualization_results/km_plots \
  --save_csv
```
