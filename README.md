# PatchCaption

PatchCaption is a multiple-instance learning (MIL) framework for whole-slide image
(WSI) survival prediction. The project compares patch-only MIL baselines with
multi-modal models that use patch image features, patch-level text/caption
features, and clinical report embeddings.

The current main method is `PatchCaptionProtoSurv`: it fuses patch image and
patch caption features with Mamba blocks and gated cross attention, then uses
report-derived prototypes to regularize the fused patch-caption representation
for discrete-time survival prediction.

## What This Repo Contains

- `main.py`: training and evaluation entry point.
- `train.py`: train/eval loops, survival risk calculation, c-index evaluation,
  and optional prototype auxiliary loss.
- `dataloader.py`: loads WSI feature bags, report features, coordinates, and
  survival labels.
- `data_adapter.py`: converts one dataset sample into the input format required
  by each model, such as patch-only, report-only, patch+text, or patch+text+report.
- `models/`: model implementations and adapted MIL baselines.
- `configs/`: YAML configs for each cancer type and model.
- `final_result_logs/`: selected final logs for our methods.
- `docs/`: comparison tables, baseline survey, monitoring notes, and final-log manifest.
- `scripts/`: GPU-aware queue scripts and result collection utilities.

## Data Layout

By default, data is read from `/workspace/data`. You can override this with the
`PATCHCAPTION_DATA_ROOT` environment variable or `data.root` in a config file.

Expected layout:

```text
/workspace/data/
  KIRC/
    label_modality_map.csv
    img/
      <case_submitter_id>.h5
    report/
      <case_submitter_id>.pt
  LIHC/
  LUAD/
  LUSC/
```

Each `img/<case_id>.h5` file is expected to contain:

- `image_features`: patch image feature bag.
- `text_features`: patch-level text/caption feature bag.
- `coords`: patch coordinates.

Each `report/<case_id>.pt` file stores the clinical report embedding. The current
experiment notes indicate these report features are extracted with medical BERT.

`label_modality_map.csv` must contain at least:

- `case_submitter_id`
- `days_to_last_follow_up`
- `vital_status`

## Installation

The project is usually run in the existing MIL conda environment:

```bash
/opt/conda/envs/mil/bin/python main.py --help
```

For a fresh environment, install the listed dependencies:

```bash
pip install -r requirements.txt
```

Note: `utils/surv_utils.py` imports `sksurv.metrics.concordance_index_censored`,
so `scikit-survival` must also be available in the runtime environment if it is
not already installed.

## Quick Start

Train the default `PatchCaptionProtoSurv` config on KIRC:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python main.py \
  --gpu 0 \
  --cancer KIRC \
  --model_name PatchCaptionProtoSurv
```

Use a custom config:

```bash
PATCHCAPTION_DATA_ROOT=/workspace/data \
/opt/conda/envs/mil/bin/python main.py \
  --gpu 0 \
  --cancer KIRC \
  --model_name PatchCaptionProtoSurv \
  --config configs/KIRC/PatchCaptionProtoSurv.yaml
```

Evaluate a saved model instead of training:

```bash
/opt/conda/envs/mil/bin/python main.py \
  --gpu 0 \
  --cancer KIRC \
  --model_name PatchCaptionProtoSurv \
  --no-training
```

Checkpoints are saved under:

```text
saved_models/<cancer>/<model_name>/<fold>.pth
```

when `training.save_model: true` is set in the YAML config.

## Config Structure

Configs are organized by cancer type:

```text
configs/
  KIRC/
    PatchCaptionProtoSurv.yaml
    GatedABMIL.yaml
    ReportMLP.yaml
    ...
  LIHC/
  LUAD/
  LUSC/
```

Common sections:

```yaml
model:
  name: PatchCaptionProtoSurv
  input_dim: 512
  report_input_dim: 512
  hidden_dims: [256, 64]
  time_bins: 4
  loss: nll

training:
  batch_size: 1
  epoch: 150
  lr: 0.0001
  fold: 5
  warmup: 5
  patience: 25
  save_model: true

data:
  adaptor: patch_text_report
```

The `data.adaptor` field controls which modalities are passed to the model:

- `patch`: image feature bag only.
- `text`: patch caption/text feature bag only.
- `report`: report embedding only.
- `patch_text`: image features plus patch caption features.
- `patch_report`: image features plus report embedding.
- `patch_text_report`: image features, patch caption features, and report embedding.
- `patch_graph`: image features plus a k-nearest-neighbor graph from coordinates.
- `patch_coords`: image features plus raw coordinates.

## Main Models

Models are registered in `utils/model_config.py`.

Project methods:

- `PatchCaption`: patch image + patch caption fusion.
- `PatchCaptionGuided`: guided patch-caption fusion variant.
- `PatchCaptionProtoSurv`: patch-caption fusion with report prototype supervision.
- `ReportMLP`: report-only survival baseline.
- `CaptionMambaMILv2`: caption/text-only Mamba MIL variant.
- `MambaMILv2`: patch-only Mamba MIL variant.

Patch-only and comparison baselines include:

- `MeanMIL`, `MaxMIL`, `GatedABMIL`, `DSMILSurv`
- `LinMILSurv`, `MoMILSurv`, `PTCMILSurv`, `ASMILSurv`
- `PatchGCN`, `TransMIL`, `RRTMIL`, `S4MIL`
- `PSMILSurv`, `ACMILSurv`, `MAMMOTHSurv`, and other recent MIL adapters

## PatchCaptionProtoSurv

`PatchCaptionProtoSurv` is implemented in `models/PatchCaption.py`.

High-level flow:

1. Process `image_features` and `text_features` with separate Mamba encoders.
2. Fuse the two streams using gated cross attention.
3. Pool the fused bag representation for slide-level survival prediction.
4. Project the patch-caption representation into a semantic space.
5. Project the report embedding into the same hidden dimension.
6. Assign both patch-caption and report representations to report prototypes.
7. Align the two prototype distributions with an auxiliary KL loss.
8. Optionally use a queue-based soft contrastive loss between patch-caption and
   report semantic embeddings.
9. Retrieve prototype memory and add it back to the survival representation.

Important config fields:

- `proto_weight`: weight for report-prototype assignment alignment.
- `proto_div_weight`: prototype diversity regularization.
- `proto_contrast_weight`: queue contrastive loss weight.
- `proto_scale`: strength of prototype memory added to the survival feature.
- `proto_queue_min_len`: minimum queue size before contrastive loss starts.
- `soft_contrast_tau`, `soft_pos_weight`, `soft_sim_threshold`: soft contrastive
  target construction parameters.

## Running Experiment Queues

Run the default or initial sweep for `PatchCaptionProtoSurv`:

```bash
PATCHCAPTION_GPUS=0,1,2,3 \
PATCHCAPTION_MAX_PARALLEL=4 \
PATCHCAPTION_QUEUE_PRESET=defaults \
/opt/conda/envs/mil/bin/python scripts/run_protocaption3_queue.py
```

Run custom sweep configs under `configs/*/tuning_temp3/*.yaml` if you create them:

```bash
PATCHCAPTION_GPUS=0,1,2,3 \
PATCHCAPTION_MAX_PARALLEL=3 \
/opt/conda/envs/mil/bin/python scripts/run_tuning_temp3_queue.py
```

Run expanded baseline comparisons:

```bash
PATCHCAPTION_2026_GPUS=0,1,2,3,4,7 \
PATCHCAPTION_2026_MAX_PARALLEL=6 \
/opt/conda/envs/mil/bin/python scripts/run_2026_baselines_queue.py
```

Useful queue environment variables:

- `PATCHCAPTION_GPUS`: comma-separated GPU list.
- `PATCHCAPTION_MAX_PARALLEL`: maximum concurrent training jobs.
- `PATCHCAPTION_MAX_TASKS_PER_GPU`: maximum jobs per GPU.
- `PATCHCAPTION_NUM_WORKERS`: DataLoader workers per job.
- `PATCHCAPTION_DATA_ROOT`: dataset root.

## Logs and Results

Training logs end with lines like:

```text
Model PatchCaptionProtoSurv c-index: ['0.655', '0.723', '0.755', '0.679', '0.843']
Mean c-index: 0.731
```

Collect baseline results into CSV:

```bash
/opt/conda/envs/mil/bin/python scripts/collect_baseline_results.py \
  --log-dir baseline_logs/patch_only_queue \
  --out baseline_logs/patch_only_results.csv
```

Quickly inspect completed logs:

```bash
grep -R "Mean c-index:" baseline_logs model_logs2 tuning_logs3
```

## Project Notes

- `docs/baseline_method_survey.md` summarizes candidate WSI/MIL comparison methods
  and reproduction status.
- `docs/compare.md` tracks selected comparison methods and their current run status.
- `docs/final_result_logs.md` records the selected final logs and synchronized configs.
- `docs/tuning_info.md` notes the report-feature direction: use medical BERT
  report features and tune the prototype model.

## Reproducibility Notes

- The default seed is fixed to `42` in `main.py`.
- Splits use shuffled k-fold cross validation with a fixed random seed.
- Each fold uses an inner validation split from the training fold.
- Early stopping monitors validation c-index by default, unless
  `training.early_stop_monitor: loss` is configured.
- Batch size is usually `1`, because each WSI is a variable-sized feature bag.
