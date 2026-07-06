# Final Result Logs

This directory stores the selected final logs for our methods. The logs are kept
at this directory level directly, without an extra `ours/` subdirectory.

The authoritative run configuration is the config dictionary printed near the end
of each log. The corresponding YAML files under `configs/<cancer>/<model>.yaml`
have been synchronized to these selected runs, with an extra `final_result`
metadata block that records the source log, GPU, fold c-index values, mean, and
standard deviation.

## Selected Results

| Method | Cancer | Log | Fold c-index | Mean ± std | Key run config |
|---|---|---|---|---|---|
| Patch | KIRC | `patch_KIRC_MambaMILv2_mean0.688.log` | 0.653, 0.715, 0.647, 0.659, 0.767 | 0.688 ± 0.052 | `dropout=0.2`, `l1_reg_weight=1e-5` |
| Patch | LIHC | `patch_LIHC_MambaMILv2_mean0.648.log` | 0.590, 0.683, 0.610, 0.612, 0.746 | 0.648 ± 0.065 | `dropout=0.4`, `l1_reg_weight=1e-5` |
| Patch | LUAD | `patch_LUAD_MambaMILv2_mean0.550.log` | 0.608, 0.513, 0.551, 0.545, 0.535 | 0.550 ± 0.035 | `dropout=0.2`, `l1_reg_weight=1e-5` |
| Patch | LUSC | `patch_LUSC_MambaMILv2_mean0.518.log` | 0.560, 0.485, 0.534, 0.541, 0.469 | 0.518 ± 0.039 | `dropout=0.4`, `l1_reg_weight=1e-5` |
| Caption | KIRC | `caption_KIRC_CaptionMambaMILv2_mean0.674.log` | 0.607, 0.633, 0.725, 0.638, 0.767 | 0.674 ± 0.068 | `dropout=0.2`, `l1_reg_weight=1e-5` |
| Caption | LIHC | `caption_LIHC_CaptionMambaMILv2_mean0.595.log` | 0.561, 0.702, 0.519, 0.557, 0.636 | 0.595 ± 0.073 | `dropout=0.6`, `l1_reg_weight=1e-5` |
| Caption | LUAD | `caption_LUAD_CaptionMambaMILv2_mean0.559.log` | 0.526, 0.572, 0.578, 0.563, 0.556 | 0.559 ± 0.020 | `dropout=0.2`, `l1_reg_weight=1e-5` |
| Caption | LUSC | `caption_LUSC_CaptionMambaMILv2_mean0.549.log` | 0.526, 0.516, 0.600, 0.579, 0.521 | 0.549 ± 0.038 | `dropout=0.5`, `l1_reg_weight=1e-5` |
| Patch + Caption | KIRC | `patch_caption_KIRC_PatchCaption_mean0.732.log` | 0.645, 0.709, 0.766, 0.676, 0.864 | 0.732 ± 0.086 | `dropout1=0`, `dropout2=0.3`, `report_input_dim=768`, `l1_reg_weight=1e-5` |
| Patch + Caption | LIHC | `patch_caption_LIHC_PatchCaption_mean0.660.log` | 0.639, 0.721, 0.679, 0.540, 0.722 | 0.660 ± 0.075 | `dropout1=0.8`, `dropout2=0.3`, `report_input_dim=768`, `l1_reg_weight=1e-5` |
| Patch + Caption | LUAD | `patch_caption_LUAD_PatchCaption_mean0.626.log` | 0.679, 0.606, 0.551, 0.653, 0.639 | 0.626 ± 0.049 | `dropout1=0`, `dropout2=0.3`, `report_input_dim=768`, `l1_reg_weight=1e-5` |
| Patch + Caption | LUSC | `patch_caption_LUSC_PatchCaption_mean0.539.log` | 0.594, 0.504, 0.525, 0.503, 0.569 | 0.539 ± 0.041 | `dropout1=0.7`, `dropout2=0.3`, `report_input_dim=768`, `l1_reg_weight=1e-5` |
| Patch + Caption + Report | KIRC | `patch_caption_report_KIRC_PatchCaptionProtoSurv_mean0.740.log` | 0.665, 0.714, 0.768, 0.687, 0.868 | 0.740 ± 0.081 | `report_input_dim=768`, `proto_weight=0.05`, `proto_contrast_weight=0`, `proto_scale=default(1.0)`, `dropout1=0` |
| Patch + Caption + Report | LIHC | `patch_caption_report_LIHC_PatchCaptionProtoSurv_mean0.687.log` | 0.679, 0.704, 0.636, 0.637, 0.777 | 0.687 ± 0.058 | `report_input_dim=768`, `proto_weight=0.05`, `proto_contrast_weight=0`, `proto_scale=default(1.0)`, `dropout1=0.8` |
| Patch + Caption + Report | LUAD | `patch_caption_report_LUAD_PatchCaptionProtoSurv_mean0.627.log` | 0.710, 0.592, 0.534, 0.667, 0.633 | 0.627 ± 0.068 | `report_input_dim=768`, `proto_weight=0.0005`, `proto_contrast_weight=0.001`, `proto_scale=1`, `dropout1=0` |
| Patch + Caption + Report | LUSC | `patch_caption_report_LUSC_PatchCaptionProtoSurv_mean0.551.log` | 0.586, 0.507, 0.563, 0.531, 0.567 | 0.551 ± 0.031 | `report_input_dim=768`, `proto_weight=0.01`, `proto_contrast_weight=0.001`, `proto_scale=default(1.0)`, `dropout1=0.7` |

## Config Notes

The corresponding `configs/` files now match these selected final logs in their
`model`, `training`, and `data` sections. The changes preserve sweep-specific
settings that are easy to lose when editing configs by hand:

- `PatchCaptionProtoSurv` final report runs use `report_input_dim=768`.
- KIRC `PatchCaptionProtoSurv` final run uses `proto_contrast_weight=0`.
- LUAD `PatchCaptionProtoSurv` final run uses `proto_weight=0.0005`.
- LUSC `PatchCaptionProtoSurv` final run uses `proto_contrast_weight=0.001`.
- Some best non-report runs depend on cancer-specific dropout settings, such as
  LIHC `PatchCaption` with `dropout1=0.8` and LUSC `PatchCaption` with
  `dropout1=0.7`.

For exact reproduction, use the synchronized YAML files or the config dictionary
printed near the end of each log. The `final_result.gpu` field records the GPU
used by the selected run.
