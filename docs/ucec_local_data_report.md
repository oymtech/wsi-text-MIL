# UCEC 本地数据情况

## 结论

你记得没错，本地确实有 UCEC 数据，但它目前不是 PatchCaption 项目标准格式。

现在能确认的情况：

| 模态/文件 | 状态 | 说明 |
| --- | --- | --- |
| 旧多模态 pkl | 有 | `/mnt/ougy/LDP-VAE data/TCGA-UCEC.pkl`，497 样本 |
| pathology feature | 有 | 在 pkl 中，shape `(497, 1000, 768)` |
| gene feature | 有 | 在 pkl 中，shape `(497, 2951, 1)` |
| clinical feature | 有 | 在 pkl 中，shape `(497, 3)` |
| survival label | 有 | pkl 内 497 样本，81 event；GDC 新拉标签 455 样本，76 event |
| PathGen caption | 有 | 全量 `PathGen-1.6M.json` 里有 UCEC：457 patients，104,570 patch captions |
| 单独 UCEC PathGen json | 空 | `/mnt/ougy/PenGen/UCEC.json` 只有 2 bytes |
| WSI 原始目录 | 基本空 | `/mnt/ougy/WSI/UCEC` 只有空的 `cache` 目录 |
| report | 没找到 | `/mnt/ougy/ClinicalReport` 下没查到 UCEC report |
| 当前 PatchCaption 标准目录 | 没有 | `/workspace/data/UCEC` 目前不存在 |
| UCEC PathGenCLIP smoke test | 已通过 | `/workspace/data/UCEC_smoke/img/TCGA-2E-A9G8.h5` |

所以：**UCEC 可以做，但需要一次数据格式迁移/重建；不是“只缺 report”这么简单。**

## 2026-07-02 重新检查结果

`/mnt/ougy/WSI/UCEC` 本身几乎是空目录，只有：

```text
/mnt/ougy/WSI/UCEC/cache
```

但真正的 UCEC 原始 svs 在：

```text
/mnt/lwx/pyworkspace/multi-sur/data/TCGA-UCEC/img
```

该目录情况：

| 项目 | 数量 |
| --- | ---: |
| svs slides | 565 |
| patients | 504 |
| 占用空间 | 799G |

旧 CLAM/feature 目录也在：

```text
/mnt/lwx/pyworkspace/multi-sur/ClamCut/UCEC
/mnt/lwx/pyworkspace/multi-sur/TCGA_Feature/UCEC
```

其中：

| 路径 | 内容 | 数量/大小 |
| --- | --- | ---: |
| `ClamCut/UCEC/patches` | CLAM patch 坐标 h5 | 1697 files |
| `TCGA_Feature/UCEC/pt_files` | 旧 pathology feature | 1131 files / 18G |

但旧 pathology feature 是 1024 维，来自旧 pipeline，不是 PathGenCLIP 的 512 维 patch-caption 对。因此为了和 LGG 当前特征一致，建议不要直接复用旧 `.pt`，而是从 svs + PathGen position 重新提 PathGenCLIP image/text feature。

## UCEC PathGenCLIP 可处理性

已新增脚本：

```text
scripts/extract_ucec_pathgen_features.py
```

这个脚本沿用 LGG 的处理方式：

1. 从 `/mnt/lwx/pyworkspace/multi-sur/data/TCGA-UCEC/img/*.svs` 建立 slide 映射。
2. 扫描 `/mnt/ougy/PenGen/PathGen-1.6M.json`。
3. 将 PathGen `wsi_id` 去掉 UUID 后缀，与本地 svs 文件名匹配。
4. 从 svs 直接读取 PathGen 坐标处的 672x672 patch。
5. 用 PathGenCLIP 同时编码 image 和 caption。
6. 输出 PatchCaption 标准 h5：

```text
image_features: (N, 512)
text_features:  (N, 512)
coords:         (N, 2)
```

dry-run 结果：

| 项目 | 数量 |
| --- | ---: |
| local WSI cases | 504 |
| local WSI slides | 565 |
| PathGen matched cases | 456 |
| PathGen matched patch-caption | 104,345 |
| cases with valid survival labels | 456 |
| alive/censored | 379 |
| dead/event | 77 |

smoke test 已通过：

```text
/workspace/data/UCEC_smoke/img/TCGA-2E-A9G8.h5
```

该 h5 结构：

| key | shape | dtype |
| --- | --- | --- |
| `coords` | `(185, 2)` | int64 |
| `image_features` | `(185, 512)` | float32 |
| `text_features` | `(185, 512)` | float32 |

和 LGG 的 h5 格式一致。

## 当前主要难题

1. **GPU 当前没有真正空闲**

   当前 0-7 号 GPU 都有较高显存占用，4-7 号还能放下 PathGenCLIP，但会抢算力。正式提取 104k patch-caption 预计是数小时级任务，建议等有空闲 GPU 再跑。

2. **`/mnt/ougy/WSI/UCEC` 不是有效输入**

   这个目录现在基本为空。正式输入应该用：

   ```text
   /mnt/lwx/pyworkspace/multi-sur/data/TCGA-UCEC/img
   ```

3. **report 仍然缺失，但不是硬阻塞**

   当前 PatchCaption 的 dataloader 如果没有 report 目录，会用零向量补 report。跑 p、c、p+c 都可以。

4. **gene 对齐仍需单独处理**

   旧 pkl 中有 gene feature，但没有真实 patient order；如果后续要做 gene 模态或多模态完整实验，需要另外找 gene 的 case 映射。仅做 p/c/p+c 不受这个影响。

## 正式提取命令

建议等 GPU 空闲后运行：

```bash
rtk /opt/conda/envs/mil/bin/python scripts/extract_ucec_pathgen_features.py \
  --output-root /workspace/data/UCEC \
  --gpu 7 \
  --batch-size 64 \
  --num-workers 4
```

如果中断，脚本会跳过已存在的 h5，不需要从头来。

## 已有 pkl 数据

文件：

```text
/mnt/ougy/LDP-VAE data/TCGA-UCEC.pkl
```

大小约 3.4G。旧 compare 项目会直接读这个文件：

```text
/workspace/compare/dataset/dataloader.py
```

pkl 结构：

| index | 内容 | shape |
| ---: | --- | --- |
| 0 | survival time，已归一化 | `(497,)` |
| 1 | vital status | `(497,)` |
| 2 | clinical feature | `(497, 3)` |
| 3 | pathology feature | `(497, 1000, 768)` |
| 4 | image adjacency | `(497, 1000, 1000)` |
| 5 | image group | `(497, 1000, 6)` |
| 6 | 空 list，旧 loader 会 pop 掉 | `[]` |
| 7 | gene feature | `(497, 2951, 1)` |
| 8 | gene adjacency | `(2951, 2951)` |
| 9 | gene group | `(2951, 8)` |

标签分布：

| 项目 | 数量 |
| --- | ---: |
| 样本数 | 497 |
| event/dead | 81 |
| censored/alive | 416 |
| event rate | 16.3% |

问题是这个 pkl **没有真实 case_submitter_id 列表**。旧 loader 里 sample id 是伪造的：

```python
pid=f"TCGA-{idx}"
```

这会导致它很难直接和 PathGen caption 按病人 ID 对齐。

## PathGen UCEC Caption

全量文件：

```text
/mnt/ougy/PenGen/PathGen-1.6M.json
```

里面 UCEC 分布：

| 项目 | 数量 |
| --- | ---: |
| UCEC patients / WSI | 457 |
| UCEC patch captions | 104,570 |
| patch/patient | 228.8 |

但单独拆出来的文件：

```text
/mnt/ougy/PenGen/UCEC.json
```

是空的，只有 2 bytes。因此如果要用 UCEC caption，需要重新从全量 PathGen 里按 `TCGA-UCEC` patient 抽取。

我已经在预筛时生成过 patient-level caption：

```text
outputs/pathgen_caption_screen/patient_captions.csv
```

其中包含 UCEC 的 455 个有生存标签的 patient。

## 新拉 GDC 生存标签

预筛阶段从 GDC 重新拉到的 UCEC 标签：

```text
outputs/pathgen_caption_screen/clinical_labels.csv
```

UCEC 部分：

| 项目 | 数量 |
| --- | ---: |
| samples | 455 |
| event/dead | 76 |
| censored/alive | 379 |
| event rate | 16.7% |
| median follow-up/death days | 894 |

这和旧 pkl 的 497 样本、81 event 很接近，说明旧 pkl 大概率也是 UCEC 完整数据的一版预处理结果。

## 旧实验结果

compare 项目里 UCEC 已经跑过一些 baseline。官方多模态 baseline 结果：

| Model | UCEC mean c-index |
| --- | ---: |
| PIBD_Official | 0.655 |
| MCAT_Official | 0.620 |
| MOTCat_Official | 0.582 |

caption-only 预筛：

| 输入 | mean c-index | folds |
| --- | ---: | --- |
| PathGen caption only | 0.648 | 0.643, 0.589, 0.713 |

这个结果挺有意思：UCEC caption-only 预筛已经接近 PIBD_Official 的旧多模态结果。不过要注意，预筛只是 TF-IDF/SVD/Cox 的轻量筛选，不能直接当正式结果。

## 当前不能直接跑 PatchCaption 的原因

PatchCaption 当前标准数据目录类似：

```text
/workspace/data/LIHC/label_modality_map.csv
/workspace/data/LIHC/gene_patient.csv
/workspace/data/LIHC/img/<case>.h5
/workspace/data/LIHC/report/<case>.pt
```

但 UCEC 现在没有：

```text
/workspace/data/UCEC
```

而旧 UCEC 数据在 pkl 里：

```text
/mnt/ougy/LDP-VAE data/TCGA-UCEC.pkl
```

最大的问题是：pkl 没有真实病人 ID，因此不能直接和 PathGen caption 对齐。除非找到当初生成 pkl 时的 case order / patient list，否则只能：

1. 用 pkl 跑 pathology/gene baseline；
2. 用 GDC + PathGen 跑 caption-only；
3. 但不能严谨地跑 p+c，因为 p 和 c 的 patient 对不上。

## 建议下一步

优先找 pkl 的 patient 顺序映射。

可以重点查：

```text
/mnt/ougy/old_118_backup/LDP-VAE
/mnt/ougy/workspace/SlideCutting
/mnt/ougy/LDP-VAE data
/workspace/compare
```

如果能找到 UCEC 的 case list/order，就可以把 pkl 拆成当前项目格式：

```text
/workspace/data/UCEC/label_modality_map.csv
/workspace/data/UCEC/gene_patient.csv
/workspace/data/UCEC/img/<case>.h5
```

然后再从全量 PathGen 抽 UCEC caption，生成：

```text
/workspace/data/UCEC/img/<case>.h5
```

里面的 `text_features` 或 caption feature。

如果找不到 case order，就不建议直接拿旧 pkl 做 p+c，因为会有病人错配风险。那种结果看起来能跑，但科学上不可靠。

一句话：UCEC 本地确实有，而且 caption-only 信号不错；现在真正缺的不是 report，而是 **旧 pkl 的真实 patient ID 映射**。
