# PathGen Caption-Only 预筛结果

## 目的

为了避免先下载 WSI 再发现 caption 没效果，这里只使用：

```text
/mnt/ougy/PenGen/PathGen-1.6M.json
```

和 GDC 临床生存标签，做一轮轻量 caption-only 预筛。

当前已跑过的数据集没有重复筛：

```text
KIRC, LUSC, LUAD, LIHC, LGG
```

本轮筛选了 PathGen 全量里比较靠前、但当前项目还没正式跑过的项目：

```text
BRCA, THCA, UCEC, HNSC, COAD, BLCA, PRAD
```

## 方法

流程：

1. 从 PathGen 全量 JSON 提取 `wsi_id`。
2. 从 `wsi_id` 解析 TCGA patient barcode。
3. 用 GDC API 下载对应 patient 的临床生存标签。
4. 每个 patient 最多抽样 128 条 PathGen caption。
5. 将 patient-level caption 拼成文本。
6. 使用 `TF-IDF -> TruncatedSVD(32) -> CoxPH` 做 3-fold caption-only 生存预测。
7. 用 c-index 作为预筛指标。

输出文件：

```text
outputs/pathgen_caption_screen/clinical_labels.csv
outputs/pathgen_caption_screen/patient_captions.csv
outputs/pathgen_caption_screen/combined_caption_screen_results.csv
outputs/pathgen_caption_screen_extra/clinical_labels.csv
outputs/pathgen_caption_screen_extra/patient_captions.csv
```

注意：这是快速预筛，不是正式深度模型实验。它的作用是判断“caption 模态是否值得下载 WSI 后继续做 p+c”，不是给最终论文结果。

## 结果

按 caption-only mean c-index 排序：

| Project | Samples | Events | Event rate | PathGen patches | Caption-only c-index | Fold c-index | 判断 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| TCGA-UCEC | 455 | 76 | 16.7% | 104,104 | 0.648 | 0.643, 0.589, 0.713 | 有文本信号，但 event 偏少 |
| TCGA-THCA | 474 | 16 | 3.4% | 110,438 | 0.589 | 0.633, 0.533, 0.602 | event 太少，不建议 |
| TCGA-BLCA | 319 | 144 | 45.1% | 77,490 | 0.570 | 0.586, 0.609, 0.514 | event 好，但文本信号弱 |
| TCGA-HNSC | 419 | 198 | 47.3% | 99,001 | 0.561 | 0.508, 0.597, 0.579 | event 好，但文本信号弱 |
| TCGA-BRCA | 913 | 133 | 14.6% | 213,561 | 0.530 | 0.545, 0.504, 0.540 | 样本大，但 caption 生存信号弱 |
| TCGA-COAD | 377 | 71 | 18.8% | 77,525 | 0.528 | 0.467, 0.491, 0.625 | 不稳定，不建议优先 |
| TCGA-PRAD | 351 | 7 | 2.0% | 81,376 | NA | NA | event 太少，无法筛 |

## 解读

这轮没有筛出一个“强烈建议马上下载 WSI”的数据集。

相对最好的是 **TCGA-UCEC**：

- caption-only c-index 最高，mean 0.648。
- 但是 event 只有 76，event rate 16.7%，正式 5-fold 后每折事件数会偏少。
- 这个结果可能说明 caption 有一些生存相关信号，但稳定性要谨慎看。

**TCGA-BLCA 和 TCGA-HNSC** 的生存标签更健康：

- BLCA：144 events，event rate 45.1%。
- HNSC：198 events，event rate 47.3%。

但它们 caption-only c-index 只有 0.57 和 0.56，说明 PathGen caption 本身对生存排序帮助不强。如果下载 WSI，p+c 未必会比 p 有明显提升。

**TCGA-BRCA** 虽然 PathGen 规模最大，但 caption-only 只有 0.53，暂时不值得因为它大就优先下载。

**TCGA-THCA / PRAD** 主要问题是 event 太少。THCA 只有 16 个 event，PRAD 只有 7 个 event，即使 PathGen 样本量不小，也不适合当前生存任务。

## 建议

按“是否值得下载 WSI 做正式 p+c 实验”排序：

| 优先级 | Project | 建议 |
| ---: | --- | --- |
| 1 | TCGA-UCEC | 唯一 caption-only 明显过 0.60 的候选；但 event 偏少，建议先查是否能补到更完整临床标签 |
| 2 | TCGA-BLCA | event 分布好，但 caption 信号弱；除非想找标签更健康的数据集，否则不优先 |
| 3 | TCGA-HNSC | event 分布最好之一，但 caption 信号弱；可作为备选 |
| 4 | TCGA-COAD | c-index 低且 fold 波动大，不建议优先 |
| 5 | TCGA-BRCA | 样本大但 caption-only 接近随机，不建议优先 |
| 6 | TCGA-THCA | event 太少，不建议 |
| 7 | TCGA-PRAD | event 太少，不建议 |

我的判断：

```text
如果目标是找 caption 能明显增益的数据集，这一轮没有特别理想的新增候选。
```

可以考虑 **UCEC** 作为唯一值得继续查的对象，但最好先不要直接下载 WSI。下一步更稳妥的是：

1. 重新核对 UCEC 临床标签是否能补全更多 death/event。
2. 看 UCEC 的 caption 预测信号来自哪些词或病理概念。
3. 如果 UCEC 的文本信号不是由随访时间、阶段字段间接泄露造成，再考虑下载 WSI。

如果只想选一个新增数据集继续推进，我会选 UCEC；如果想要稳健展示 caption 增益，目前看还是应该优先依赖已经跑过且链路成熟的数据集，而不是盲目扩新数据。
