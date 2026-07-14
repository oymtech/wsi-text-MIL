# UCEC Experiment Report

更新日期：`2026-07-06`

## Dataset

- 数据根目录：`/workspace/data/UCEC`
- 样本数：`456`
- 生存标签分布：`379` censored / `77` event
- 当前已完成主实验：`24 / 24`
- `CaptionMambaMILv2` 的独立 dropout sweep 尚未完成，不计入本报告

## Main Results

| Group | Setting | Mean c-index | Folds |
|---|---|---:|---|
| baseline | `p` / `MambaMILv2` | `0.674` | `0.699, 0.705, 0.655, 0.630, 0.682` |
| baseline | `c` / `CaptionMambaMILv2` | `0.588` | `0.621, 0.501, 0.672, 0.652, 0.492` |
| baseline | default `p+c` / `PatchCaption` | `0.675` | `0.765, 0.523, 0.712, 0.661, 0.712` |
| tuned `p+c` | `dropout=0.5, dropout1=0.0, dropout2=0.0` | `0.711` | `0.717, 0.652, 0.764, 0.682, 0.741` |
| tuned `p+c` | `dropout1=0.0, dropout2=0.5` | `0.693` | `0.770, 0.616, 0.670, 0.673, 0.737` |
| tuned `p+c` | `dropout=0.3, dropout1=0.0, dropout2=0.0` | `0.691` | `0.710, 0.658, 0.643, 0.706, 0.738` |
| tuned `p+c` | `dropout1=0.0, dropout2=0.3` | `0.690` | `0.684, 0.611, 0.725, 0.702, 0.727` |
| tuned `p+c` | `dropout1=0.4, dropout2=0.5` | `0.689` | `0.679, 0.595, 0.776, 0.688, 0.705` |

## Caption Weight Sweep

| Setting | Mean c-index | Folds |
|---|---:|---|
| `caption_weight=0.50` | `0.655` | `0.687, 0.592, 0.694, 0.622, 0.678` |
| `caption_weight=0.75` | `0.701` | `0.666, 0.651, 0.739, 0.727, 0.723` |
| `caption_weight=1.25` | `0.627` | `0.682, 0.594, 0.615, 0.618, 0.624` |
| `caption_weight=1.50` | `0.659` | `0.687, 0.590, 0.690, 0.659, 0.670` |

## Takeaways

- `c` 单模态当前明显弱于 `p`，baseline `0.588`，暂时不能单独承担预测。
- 默认 `p+c` 基本只和 `p` 持平，说明简单融合不够。
- UCEC 和 LGG 不一样：`p+c` 调参后有稳定增益，最佳从 `0.674` 提升到 `0.711`。
- `caption_weight` 里最好的是 `0.75`，说明 caption 作为辅助模态有效，但权重过大反而会拖累结果。
- 下一步应先完成 `CaptionMambaMILv2` 的独立调参，再决定是否基于更强的 `c` 重做一轮融合。

## Best Logs

- best overall: `logs/ucec_queue/PatchCaption_UCEC_pc_do10_do20_dropout0.5_GPU4_20260704_002320.log`
- best caption-weight: `logs/ucec_queue/PatchCaption_UCEC_pc_caption_weight0.75_GPU6_20260705_152453.log`
- patch baseline: `logs/ucec_queue/MambaMILv2_UCEC_patch_GPU4_20260703_095106.log`
- caption baseline: `logs/ucec_queue/CaptionMambaMILv2_UCEC_caption_GPU6_20260703_095111.log`
