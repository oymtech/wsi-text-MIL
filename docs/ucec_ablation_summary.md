# UCEC Ablation Summary

当前文档只保留论文主线需要的两组核心消融，并与最终保留的配置保持一致。

| group | tag | question | log | mean_cindex | fold_cindex |
| --- | --- | --- | --- | ---: | --- |
| reference | `pc_best` | Best `PatchCaption` setting | `logs/ucec_queue/PatchCaption_UCEC_pc_do10_do20_dropout0.5_GPU4_20260704_002320.log` | 0.711 | 0.717, 0.652, 0.764, 0.682, 0.741 |
| ablation | `pc_no_cross_attn` | Remove cross-attention and pool caption features directly | `logs/ucec_ablation_queue/PatchCaption_UCEC_pc_no_cross_attn_GPU4_20260707_101529.log` | 0.676 | 0.730, 0.674, 0.624, 0.623, 0.729 |
| reference | `pcr_best` | Best `PatchCaptionProtoSurv` setting | `logs/ucec_pcr_queue/PatchCaptionProtoSurv_UCEC_pcr_pw0.01_pcw0.001_ps1_div0.005_GPU5_20260707_042053.log` | 0.698 | 0.725, 0.701, 0.642, 0.685, 0.737 |
| ablation | `pcr_w_o_prototype` | Remove prototype-based report guidance while keeping the base multimodal backbone | `logs/proto_guide_baseline_queue/PatchCaptionProtoSurv_UCEC_w_o_prototype_GPU6_20260713_131023.log` | 0.662 | 0.736, 0.591, 0.592, 0.698, 0.694 |

## Notes

- `PatchCaption w/o Cross-Attn` 用来验证提升不只是因为多了一路 caption 特征，而是跨模态交互本身有效。
- `PatchCaptionProtoSurv w/o Prototype` 用来验证 report guidance 的核心增益来自 prototype 机制，而不只是普通 report 引导。
- 这两项也是当前 `configs/*/ablation/` 中唯一保留的消融配置。
