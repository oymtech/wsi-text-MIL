# MIL / WSI Baseline Method Survey

整理日期：2026-06-10  
日期口径：优先使用论文公开/发表日期；若只能确认会议/期刊年份，则写会议/期刊年份。`仓库状态` 只用于判断是否可复现，不作为论文日期。

| 方法名字 | 论文名字 | 日期 | GitHub 链接 |
|---|---|---:|---|
| ASMIL | ASMIL: Attention-Stabilized Multiple Instance Learning for Whole-Slide Imaging | 2026-01-26 / ICLR 2026 | https://github.com/Linfeng-Ye/ASMIL |
| MoMIL | MoMIL: Multi-order enhanced multiple instance learning for computational pathology | 2026-01 / Image and Vision Computing | https://github.com/YuqiZhang-Buaa/MoMIL |
| PSMIL | Prioritized scanning: Combining spatial information multiple instance learning for computational pathology | 2026-08 / Pattern Recognition | https://github.com/YuqiZhang-Buaa/PSMIL |
| AGDR-MIL | AGDR-MIL: Attention-graded and de-redundant multiple instance learning for whole-slide image classification | 2026-05 / Biomedical Signal Processing and Control | https://github.com/shuiguoc/AGDR-MIL |
| E2E-ViT | Turning Pre-Trained Vision Transformers into End-to-End Histopathology Whole Slide Image Models for Survival Prediction | 2026 / CVPR 2026 | https://github.com/WonderLandxD/E2E-ViT |
| PTCMIL | PTCMIL: Multiple Instance Learning via Prompt Token Clustering for Whole Slide Image Analysis | 2025-07-24 arXiv / MICCAI 2025 | https://github.com/ubc-tea/PTCMIL |
| Lin-MIL | Linear Attention-based Multiple Instance Learning for Computational Pathology | 2025-07-22 / MICCAI 2025 COMPAYL | https://github.com/charlotterchtr/Lin-MIL |

## 复现状态

| 方法名字 | 当前判断 |
|---|---|
| ASMIL | 已克隆，有代码；我已按当前项目接口移植为 `ASMILSurv`。 |
| MoMIL | 已克隆，有 survival 相关代码；我已按当前项目接口移植为 `MoMILSurv`。 |
| PSMIL | 已克隆，有代码；依赖 patch 坐标，当前项目暂缺空间信息，暂不直接跑。 |
| AGDR-MIL | 仓库目前只有占位 README，写明论文发表后公开代码；当前不可复现。 |
| E2E-ViT | 已克隆，有 survival 代码；需要原始 patch 图像与坐标命名，不适合当前仅 feature bag 设置。 |
| PTCMIL | 已克隆，有 survival 代码；我已按当前项目接口移植为 `PTCMILSurv`。 |
| Lin-MIL | 已克隆，feature bag 输入；我已按当前项目接口移植为 `LinMILSurv`。 |

## 信息来源

- ASMIL OpenReview: https://openreview.net/forum?id=CYmjrbQRyM
- ASMIL GitHub: https://github.com/Linfeng-Ye/ASMIL
- MoMIL GitHub: https://github.com/YuqiZhang-Buaa/MoMIL
- MoMIL publication record: https://dblp.org/rec/journals/pr/ZhangWLYWT26
- PSMIL GitHub: https://github.com/YuqiZhang-Buaa/PSMIL
- PSMIL publication record: https://research.buaa.edu.cn/zh/publications/prioritized-scanning-combining-spatial-information-multiple-insta/
- AGDR-MIL GitHub: https://github.com/shuiguoc/AGDR-MIL
- AGDR-MIL publication record: https://dblp.org/rec/journals/bspc/SunYMZJXW26
- E2E-ViT GitHub: https://github.com/WonderLandxD/E2E-ViT
- E2E-ViT CVPR paper: https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Turning_Pre-Trained_Vision_Transformers_into_End-to-End_Histopathology_Whole_Slide_Image_CVPR_2026_paper.pdf
- PTCMIL MICCAI page: https://papers.miccai.org/miccai-2025/0735-Paper3145.html
- PTCMIL GitHub: https://github.com/ubc-tea/PTCMIL
- Lin-MIL OpenReview: https://openreview.net/forum?id=Cbzq1wDu2v
- Lin-MIL GitHub: https://github.com/charlotterchtr/Lin-MIL
