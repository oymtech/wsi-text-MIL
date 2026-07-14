# Comparison Methods

统计口径：以完整日志中最终打印的 `Mean c-index` 为准。经典/近期 patch-only 对比主要来自 `baseline_logs/patch_only_queue/` 和 `baseline_logs/expanded_compare_queue/`；我们的方法采用筛选后的最佳日志，已复制到 `final_result_logs/`。表格按论文时间从早到晚排序；同一年内按会议/公开时间的大致先后排序。KIRC、LIHC、LUAD、LUSC、UCEC 均尽量写为 5-fold c-index 的 `mean ± std`。`Our Methods` 和 `Main Comparison Methods` 现都已加入 `UCEC`，平均列统一按五癌种 mean 的平均值计算。文中结果表统一使用：`加粗 = 当前表内该列最优`，`下划线 = 当前表内该列次优`。目前是把 `UCEC external baselines` 并入主对比表，而 `UCEC` 上我们自己的补充实验、消融和 `p+c+r` 调参仍放在本文档后半部分；截至 `2026-07-13`，UCEC baseline、`p+c+r` 调参和机制消融的已跑部分都已完整结束，因此这里只记录已经完整结束的结果。

## Our Methods

| 方法 | 代码名 | 模态 | 日志来源 | KIRC | LIHC | LUAD | LUSC | UCEC | 五癌种平均 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Patch | `MambaMILv2` | patch image features | `model_logs2` | 0.688 ± 0.052 | 0.648 ± 0.065 | 0.550 ± 0.035 | 0.518 ± 0.039 | 0.674 ± 0.028 | 0.616 |
| Caption | `CaptionMambaMILv2` | patch caption/text features | `model_logs2` | 0.674 ± 0.068 | 0.595 ± 0.073 | 0.559 ± 0.020 | <u>0.549 ± 0.038</u> | 0.588 ± 0.076 | 0.593 |
| Patch + Caption | `PatchCaption` | patch image + patch caption/text features | `model_logs2` | <u>0.732 ± 0.086</u> | <u>0.660 ± 0.075</u> | <u>0.626 ± 0.049</u> | 0.539 ± 0.041 | **0.711 ± 0.040** | <u>0.646</u> |
| Patch + Caption + Report | `PatchCaptionProtoSurv` | patch image + patch caption/text + report prototypes | `tuning_logs`, `tuning_logs2` | **0.740 ± 0.081** | **0.687 ± 0.058** | **0.627 ± 0.068** | **0.551 ± 0.031** | <u>0.698 ± 0.033</u> | **0.661** |

最终采用日志已复制到：

```text
final_result_logs/
```

## Main Comparison Methods

| 简写 | 代码名 | 论文 | 年份 | 发表会议/期刊 | 运行状态 | KIRC | LIHC | LUAD | LUSC | UCEC | 五癌种平均 |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| ABMIL | `GatedABMIL` | Attention-based Deep Multiple Instance Learning | 2018 | ICML 2018 | 已完成 5/5 癌种 | 0.715 ± 0.069 | 0.636 ± 0.071 | 0.599 ± 0.068 | 0.489 ± 0.042 | 0.657 ± 0.059 | 0.619 |
| DSMIL | `DSMILSurv` | Dual-Stream Multiple Instance Learning Network for Whole Slide Image Classification with Self-supervised Contrastive Learning | 2021 | CVPR 2021 | 已完成 5/5 癌种 | 0.725 ± 0.071 | 0.579 ± 0.090 | 0.553 ± 0.070 | 0.486 ± 0.043 | 0.657 ± 0.047 | 0.600 |
| PatchGCN | `PatchGCN` | Patch-GCN: A Graph Convolutional Network for Patch-based Survival Analysis | 2021 | MICCAI 2021 | 已完成 5/5 癌种 | 0.718 ± 0.050 | 0.607 ± 0.054 | 0.584 ± 0.075 | 0.517 ± 0.043 | 0.637 ± 0.043 | 0.613 |
| TransMIL | `TransMIL` | TransMIL: Transformer based Correlated Multiple Instance Learning for Whole Slide Image Classification | 2021 | NeurIPS 2021 | 已完成 5/5 癌种 | 0.672 ± 0.043 | 0.575 ± 0.100 | 0.588 ± 0.037 | 0.489 ± 0.055 | 0.633 ± 0.068 | 0.591 |
| S4MIL | `S4MIL` | Structured State Space Models for Multiple Instance Learning in Digital Pathology | 2023 | MICCAI 2023 | 已完成 5/5 癌种 | 0.721 ± 0.049 | 0.642 ± 0.093 | 0.588 ± 0.071 | 0.507 ± 0.050 | 0.671 ± 0.072 | 0.626 |
| RRT-MIL | `RRTMIL` | Rethinking Transformer-based Multiple Instance Learning for Whole Slide Image Classification | 2023 | ICCV 2023 | 已完成 5/5 癌种 | 0.701 ± 0.060 | 0.565 ± 0.082 | **0.612 ± 0.046** | <u>0.531 ± 0.046</u> | 0.669 ± 0.088 | 0.615 |
| ACMIL | `ACMILSurv` | Attention-Challenging Multiple Instance Learning for Whole Slide Image Classification | 2024 | ECCV 2024 | 已完成 5/5 癌种 | 0.709 ± 0.067 | 0.645 ± 0.062 | 0.602 ± 0.072 | 0.515 ± 0.041 | **0.692 ± 0.080** | <u>0.633</u> |
| Lin-MIL | `LinMILSurv` | Linear Attention-based Multiple Instance Learning for Computational Pathology | 2025 | COMPAYL@MICCAI 2025 | 已完成 5/5 癌种 | **0.731 ± 0.087** | <u>0.649 ± 0.050</u> | 0.598 ± 0.077 | **0.532 ± 0.061** | <u>0.691 ± 0.064</u> | **0.641** |
| PTCMIL | `PTCMILSurv` | PTCMIL: Multiple Instance Learning via Prompt Token Clustering for Whole Slide Image Analysis | 2025 | MICCAI 2025 | 已完成 5/5 癌种 | <u>0.728 ± 0.091</u> | 0.637 ± 0.094 | <u>0.604 ± 0.075</u> | 0.528 ± 0.062 | 0.612 ± 0.061 | 0.622 |
| MoMIL | `MoMILSurv` | MoMIL: Multi-order Enhanced Multiple Instance Learning for Computational Pathology | 2026 | Image and Vision Computing | 已完成 5/5 癌种 | 0.703 ± 0.071 | **0.675 ± 0.091** | 0.569 ± 0.070 | **0.532 ± 0.040** | 0.631 ± 0.080 | 0.622 |
| ASMIL | `ASMILSurv` | ASMIL: Attention-Stabilized Multiple Instance Learning for Whole-Slide Imaging | 2026 | ICLR 2026 | 已完成 5/5 癌种 | 0.699 ± 0.071 | 0.631 ± 0.068 | 0.585 ± 0.065 | 0.527 ± 0.029 | 0.684 ± 0.071 | 0.626 |
| MAMMOTH | `MAMMOTHSurv` | Mixture of Mini Experts: Overcoming the Linear Layer Bottleneck in Multiple Instance Learning | 2026 | ICLR 2026 | 已完成 5/5 癌种 | 0.714 ± 0.072 | 0.644 ± 0.057 | 0.596 ± 0.066 | 0.485 ± 0.039 | 0.675 ± 0.069 | 0.623 |
| PSMIL | `PSMILSurv` | Prioritized Scanning: Combining Spatial Information Multiple Instance Learning for Computational Pathology | 2026 | Pattern Recognition | 已完成 5/5 癌种 | 0.724 ± 0.064 | 0.636 ± 0.061 | <u>0.604 ± 0.070</u> | 0.503 ± 0.028 | 0.676 ± 0.085 | 0.629 |

## Reference-Only Baselines

Mean pooling 和 max pooling 在较早的 MIL/WSI 论文中常作为传统 pooling baseline 出现，但近年的 WSI 方法论文通常更关注 ABMIL、DSMIL、CLAM、TransMIL 及更新的 MIL 聚合器。因此这里保留为 sanity check / 下界参考，不建议放进论文主对比表。

| 简写 | 代码名 | 论文 | 年份 | 发表会议/期刊 | 运行状态 | KIRC | LIHC | LUAD | LUSC | 平均 |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| MeanMIL | `MeanMIL` | Mean pooling MIL baseline | - | 工程 baseline / 无对应论文 | 已完成 4/4 癌种 | <u>0.715 ± 0.070</u> | **0.637 ± 0.072** | **0.593 ± 0.057** | <u>0.484 ± 0.041</u> | **0.607** |
| MaxMIL | `MaxMIL` | Max pooling MIL baseline | - | 工程 baseline / 无对应论文 | 已完成 4/4 癌种 | **0.722 ± 0.070** | <u>0.615 ± 0.064</u> | <u>0.548 ± 0.070</u> | **0.496 ± 0.032** | <u>0.595</u> |
