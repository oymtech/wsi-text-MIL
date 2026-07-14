# UCEC Ablation Plan

当前只保留两组论文主线核心消融：

1. `PatchCaption w/o Cross-Attn`
2. `PatchCaptionProtoSurv w/o Prototype`

其余早期尝试过的 `caption_weight`、`caption_off`、`reverse_guide`、`no_report_all`、`no_proto_div` 等机制消融，当前不再作为主线配置保留。

## Core References

| Role | Setting | Mean c-index | Log |
| --- | --- | ---: | --- |
| `PatchCaption` best | `dropout=0.5, dropout1=0.0, dropout2=0.0` | 0.711 | `logs/ucec_queue/PatchCaption_UCEC_pc_do10_do20_dropout0.5_GPU4_20260704_002320.log` |
| `PatchCaption` ablation | `w/o Cross-Attn` | 0.676 | `logs/ucec_ablation_queue/PatchCaption_UCEC_pc_no_cross_attn_GPU4_20260707_101529.log` |
| `PatchCaptionProtoSurv` best | `proto_weight=0.01, proto_contrast_weight=0.001` | 0.698 | `logs/ucec_pcr_queue/PatchCaptionProtoSurv_UCEC_pcr_pw0.01_pcw0.001_ps1_div0.005_GPU5_20260707_042053.log` |
| `PatchCaptionProtoSurv` ablation | `w/o Prototype` | 0.662 | `logs/proto_guide_baseline_queue/PatchCaptionProtoSurv_UCEC_w_o_prototype_GPU6_20260713_131023.log` |

## Retained Configs

当前仓库中只保留以下消融配置：

```text
configs/UCEC/ablation/05_PatchCaption_pc_no_cross_attn.yaml
configs/UCEC/ablation/PatchCaptionProtoSurv_w_o_prototype.yaml
```

其它癌种也遵循同样规则，每个 `configs/<cancer>/ablation/` 目录只保留这两类核心消融配置。
