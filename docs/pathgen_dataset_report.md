# PathGen-1.6M 全量数据集分布与 LGG 适配性

## 结论

这次统计只针对全量文件：

```text
/mnt/ougy/PenGen/PathGen-1.6M.json
```

按这个文件本身看，LGG **不是 PathGen 里特别小众的数据集**。它在 31 个 TCGA project 里：

- patient / WSI 数：318，排名第 11/31
- patch caption 数：55,221
- 平均每个 patient 约 173.7 个 patch caption

所以 LGG 当前效果不好，不能简单归因于“PathGen 里 LGG 太小众”。更合理的解释是：LGG 的生存预测本身更依赖分子分型和临床因素，PathGen caption 描述的局部形态信息对生存排序帮助有限；再加上我们当前 LGG315 的 event 数只有 85，验证会比较抖。

如果只从 PathGen 全量规模看，比较大的数据集优先是：

```text
BRCA, KIRC, THCA, UCEC, LUSC, HNSC, LUAD, COAD
```

其中更适合我们现有病理生存任务继续尝试的，我会优先看：

```text
KIRC, LUSC, LUAD, COAD, HNSC, BLCA
```

BRCA、THCA、UCEC 虽然在 PathGen 里很大，但是否适合当前项目，还要看生存标签、基因数据、预处理链路是否齐。

## 统计方法

`PathGen-1.6M.json` 的每条数据包含：

```text
wsi_id, position, caption, file_id
```

文件本身没有直接给 `project_id`。我先从 `wsi_id` 提取 TCGA patient barcode，例如：

```text
TCGA-AA-3844
```

然后用 GDC case metadata 将 patient 映射到 TCGA project，例如：

```text
TCGA-AA-3844 -> TCGA-COAD
```

本次统计结果：

| 项目 | 数量 |
| --- | ---: |
| patch caption 条目 | 1,620,876 |
| WSI 数 | 7,272 |
| patient 数 | 7,272 |
| 映射到 GDC project 的 patient 数 | 7,272 |
| 未映射 patient 数 | 0 |

## 全量 PathGen Project 分布

按 patient 数排序：

| Rank | Project | Patient/WSI | Patch caption | Patch/Patient | Primary site | Disease type |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | TCGA-BRCA | 930 | 217,103 | 233.4 | Breast | Ductal and Lobular Neoplasms |
| 2 | TCGA-KIRC | 495 | 107,529 | 217.2 | Kidney | Adenomas and Adenocarcinomas |
| 3 | TCGA-THCA | 475 | 110,703 | 233.1 | Thyroid gland | Adenomas and Adenocarcinomas |
| 4 | TCGA-UCEC | 457 | 104,570 | 228.8 | Corpus uteri | Adenomas and Adenocarcinomas |
| 5 | TCGA-LUSC | 429 | 101,578 | 236.8 | Bronchus and lung | Squamous Cell Neoplasms |
| 6 | TCGA-HNSC | 420 | 99,229 | 236.3 | Other and unspecified parts of tongue | Squamous Cell Neoplasms |
| 7 | TCGA-LUAD | 416 | 94,894 | 228.1 | Bronchus and lung | Adenomas and Adenocarcinomas |
| 8 | TCGA-COAD | 397 | 81,535 | 205.4 | Colon | Adenomas and Adenocarcinomas |
| 9 | TCGA-PRAD | 351 | 81,376 | 231.8 | Prostate gland | Adenomas and Adenocarcinomas |
| 10 | TCGA-BLCA | 324 | 78,681 | 242.8 | Bladder | Transitional Cell Papillomas and Carcinomas |
| 11 | TCGA-LGG | 318 | 55,221 | 173.7 | Brain | Gliomas |
| 12 | TCGA-LIHC | 312 | 65,469 | 209.8 | Liver and intrahepatic bile ducts | Adenomas and Adenocarcinomas |
| 13 | TCGA-KIRP | 252 | 56,200 | 223.0 | Kidney | Adenomas and Adenocarcinomas |
| 14 | TCGA-CESC | 241 | 50,595 | 209.9 | Cervix uteri | Squamous Cell Neoplasms |
| 15 | TCGA-PAAD | 161 | 38,368 | 238.3 | Pancreas | Ductal and Lobular Neoplasms |
| 16 | TCGA-PCPG | 153 | 32,124 | 210.0 | Adrenal gland | Paragangliomas and Glomus Tumors |
| 17 | TCGA-READ | 152 | 31,072 | 204.4 | Rectum | Adenomas and Adenocarcinomas |
| 18 | TCGA-SARC | 121 | 25,243 | 208.6 | Retroperitoneum and peritoneum | Myomatous Neoplasms |
| 19 | TCGA-STAD | 114 | 25,332 | 222.2 | Stomach | Adenomas and Adenocarcinomas |
| 20 | TCGA-ESCA | 111 | 25,729 | 231.8 | Esophagus | Adenomas and Adenocarcinomas |
| 21 | TCGA-THYM | 108 | 22,105 | 204.7 | Thymus | Thymic Epithelial Neoplasms |
| 22 | TCGA-SKCM | 92 | 20,788 | 226.0 | Skin | Nevi and Melanomas |
| 23 | TCGA-KICH | 91 | 18,115 | 199.1 | Kidney | Adenomas and Adenocarcinomas |
| 24 | TCGA-TGCT | 68 | 14,605 | 214.8 | Testis | Germ Cell Neoplasms |
| 25 | TCGA-UVM | 65 | 15,006 | 230.9 | Eye and adnexa | Nevi and Melanomas |
| 26 | TCGA-OV | 61 | 14,267 | 233.9 | Ovary | Cystic, Mucinous and Serous Neoplasms |
| 27 | TCGA-MESO | 60 | 11,942 | 199.0 | Heart, mediastinum, and pleura | Mesothelial Neoplasms |
| 28 | TCGA-CHOL | 34 | 7,667 | 225.5 | Liver and intrahepatic bile ducts | Adenomas and Adenocarcinomas |
| 29 | TCGA-UCS | 29 | 7,003 | 241.5 | Corpus uteri | Complex Mixed and Stromal Neoplasms |
| 30 | TCGA-DLBC | 25 | 4,605 | 184.2 | Lymph nodes | Mature B-Cell Lymphomas |
| 31 | TCGA-ACC | 10 | 2,222 | 222.2 | Adrenal gland | Adenomas and Adenocarcinomas |

## LGG 是否偏小众

按全量 PathGen 的 patient 数看：**不算特别小众**。

LGG 排名第 11，和 LIHC 接近，低于 KIRC/LUSC/LUAD/COAD/BLCA 这些更大的项目，但明显高于 PAAD、READ、STAD、ESCA、SKCM、OV 等项目。

不过 LGG 的 patch 数相对少：

| Project | Patient | Patch caption | Patch/Patient |
| --- | ---: | ---: | ---: |
| LUSC | 429 | 101,578 | 236.8 |
| LUAD | 416 | 94,894 | 228.1 |
| COAD | 397 | 81,535 | 205.4 |
| BLCA | 324 | 78,681 | 242.8 |
| LGG | 318 | 55,221 | 173.7 |
| LIHC | 312 | 65,469 | 209.8 |

也就是说，LGG 的 patient 数不是很少，但每个 patient 的 patch caption 数偏少，整体 caption 量比同等 patient 规模的数据集少一些。

## 为什么 LGG 效果仍然不好

LGG 当前实验结果：

| 模态/模型 | mean c-index | 说明 |
| --- | ---: | --- |
| p / MambaMILv2 | 0.728 | 当前最强基线 |
| p+c / PatchCaption，默认 | 0.685 | caption 加入后拖累 |
| p+c / PatchCaption，调 dropout 后 | 0.726 | 接近 p，但没有超过 |
| c / CaptionMambaMILv2，调 dropout 后 | 0.600 | caption-only 明显弱 |

这更像是 caption 模态本身对 LGG 生存任务不够有用，而不是 PathGen 里 LGG 太少。

主要原因：

1. LGG 预后高度依赖分子分型  
   IDH、1p/19q、MGMT、ATRX、TERT 等因素对生存影响很强。PathGen caption 主要描述局部形态，难以直接表达这些关键信息。

2. LGG 的形态 caption 对生存排序不一定敏感  
   caption 常见描述是 cellularity、nuclear atypia、hyperchromasia、inflammation、vascular change 等。这些对诊断有帮助，但未必能稳定区分生存风险。

3. 当前 LGG315 的 event 数少  
   LGG315 有 315 个样本，但 event/dead 只有 85。5-fold 后每折有效事件更少，模型很容易训练集 c-index 很高、验证集泛化不稳。

4. LGG 内部异质性强  
   LGG 包含 astrocytoma、oligodendroglioma 等不同亚型和 grade。caption 如果没有稳定捕获亚型/grade/坏死/微血管增生等关键差异，融合时容易变成噪声。

## 更值得优先尝试的数据集

只从 PathGen 全量规模看，第一梯队是：

| Project | Patient | Patch caption | 简评 |
| --- | ---: | ---: | --- |
| TCGA-BRCA | 930 | 217,103 | 最大，但需要确认生存标签和当前任务适配性 |
| TCGA-KIRC | 495 | 107,529 | 已在当前项目里常用，适合继续做主实验 |
| TCGA-THCA | 475 | 110,703 | 很大，但甲状腺癌生存事件可能偏少，需要先看标签 |
| TCGA-UCEC | 457 | 104,570 | 很大，但当前项目里未完整整理 |
| TCGA-LUSC | 429 | 101,578 | 规模大，事件比例通常比 LGG 友好 |
| TCGA-HNSC | 420 | 99,229 | 规模大，可以考虑新增 |
| TCGA-LUAD | 416 | 94,894 | 规模大，已有项目基础 |
| TCGA-COAD | 397 | 81,535 | 规模较大，可以考虑新增 |

结合当前项目可落地性，我建议优先级：

1. KIRC  
   样本多，当前链路成熟，最适合稳定对比。

2. LUSC / LUAD  
   PathGen 规模都比 LGG 大，肺癌病理 caption 的形态描述也可能更贴近风险差异。

3. COAD / HNSC / BLCA  
   PathGen 规模不错，如果能补齐生存标签、基因数据和特征文件，值得扩展。

4. BRCA / THCA / UCEC  
   PathGen 很大，但要先确认 event 分布。特别是 THCA 这类癌种可能样本多但死亡事件少，不一定适合生存预测。

## 最终判断

LGG 在 `PathGen-1.6M.json` 里不是偏小众；它是中等规模项目。当前 caption 效果不好，更可能来自 LGG 生存任务本身：

```text
分子分型主导预后 + event 数偏少 + PathGen caption 局部形态信息有限
```

因此，如果目标是证明 caption 模态带来收益，不建议把 LGG 当主力数据集。更合理的做法是继续保留 LGG 作为讨论案例，同时把精力转向 KIRC、LUSC、LUAD、COAD、HNSC、BLCA 这些 PathGen 全量里更大的项目。
