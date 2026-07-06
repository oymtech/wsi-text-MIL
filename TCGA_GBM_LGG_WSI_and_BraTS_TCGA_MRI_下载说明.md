# 数据下载说明：TCGA-GBM/TCGA-LGG WSI 与 BraTS-TCGA-GBM/LGG MRI

## 结论

截至 `2026-06-29`，目录 `/mnt/MRI_WSI/tcga_tcia_glioma_paired/` 下的两部分数据已经整理到位：

- `WSI`：`TCGA-GBM` + `TCGA-LGG` 的公开诊断性病理切片，**已下载完成**
- `MRI`：`BraTS-TCGA-GBM` + `BraTS-TCGA-LGG` 的预处理/分割相关 MRI 资源，**已整理到位**
- `Survival labels`：133 个 WSI/MRI 交集病例已通过 `GDC cases` 接口补齐基础 OS 字段，增强表见 `metadata/tcga_wsi_brats_mri_intersection_labels_survival.tsv`

需要注意：

- 这里的 `WSI` 和 `MRI` **不是严格一一同源下载来的“单一官方原始配对包”**
- 当前目录的组织方式是：
  - `WSI` 来自 `GDC` 公开 slide image
  - `MRI` 来自 `BraTS-TCGA-GBM/LGG` 这类 `TCIA` 派生 MRI/segmentation 资源
- 因此它更适合描述为：
  - **“TCGA-GBM/TCGA-LGG 病理切片 + BraTS-TCGA-GBM/LGG MRI 资源汇总”**
  - 而不是“已经完整重建好的严格患者级配对总集”

---

## 1. 目录位置

根目录：

- `/mnt/MRI_WSI/tcga_tcia_glioma_paired/`

子目录：

- `wsi/`
- `mri/`
- `metadata/`
- `logs/`
- `scripts/`

---

## 1.1 数据集名称与对应关系

当前目录中实际涉及的数据集名称如下：

### 病理 WSI

- `TCGA-GBM`
- `TCGA-LGG`

它们对应的是：

- `GDC` 公开的 TCGA 诊断性病理切片 `SVS`

### MRI

- `BraTS-TCGA-GBM`
- `BraTS-TCGA-LGG`

它们对应的是：

- 基于 `TCGA-GBM`
- 基于 `TCGA-LGG`
- 按 `BraTS` 体系整理过的 MRI / segmentation 派生资源

---

## 2. WSI 下载完成情况

WSI 目录：

- `/mnt/MRI_WSI/tcga_tcia_glioma_paired/wsi/`

项目分布：

- `TCGA-GBM`
- `TCGA-LGG`

下载状态：

- `1704 / 1704` 文件完成
- 总大小约 `1.29 TB`
- 病人目录数：
  - `TCGA-GBM`: `389`
  - `TCGA-LGG`: `491`

来源说明：

- 来自 `GDC` 的公开 `SVS` 诊断性病理切片
- 对应的是前面已经批量下载完成的公开 WSI

下载方式：

- 下载源：`GDC API`
- 下载对象：公开 `Slide Image (SVS)`，项目为：
  - `TCGA-GBM`
  - `TCGA-LGG`
- 筛选条件包括：
  - `data_category = Biospecimen`
  - `data_format = SVS`
  - `experimental_strategy = Diagnostic Slide`
  - `access = open`
- 实际下载方式：
  - 先通过 `GDC files` 接口生成 manifest
  - 再用 `aria2c` 批量并发下载
- 当前相关文件：
  - manifest: `/mnt/MRI_WSI/tcga_tcia_glioma_paired/metadata/gdc_open_wsi_manifest.tsv`
  - aria2 input: `/mnt/MRI_WSI/tcga_tcia_glioma_paired/metadata/gdc_open_wsi_aria2_input.txt`
  - 启动脚本: `/mnt/MRI_WSI/tcga_tcia_glioma_paired/scripts/start_gdc_open_wsi_aria2.sh`

当前可直接使用的场景：

- slide-level 数据索引
- patch/tile 切块
- stain normalization
- MIL / CLAM / pathomics
- `GBM` 与 `LGG` 的病理侧建模

---

## 3. MRI 下载完成情况

MRI 目录：

- `/mnt/MRI_WSI/tcga_tcia_glioma_paired/mri/`

当前包含两套资源：

- `brats_tcga_gbm`
- `brats_tcga_lgg`

具体目录：

- `/mnt/MRI_WSI/tcga_tcia_glioma_paired/mri/brats_tcga_gbm/Pre-operative_TCGA_GBM_NIfTI_and_Segmentations`
- `/mnt/MRI_WSI/tcga_tcia_glioma_paired/mri/brats_tcga_lgg/Pre-operative_TCGA_LGG_NIfTI_and_Segmentations`

病例目录数：

- `BraTS-TCGA-GBM`: `102`
- `BraTS-TCGA-LGG`: `65`

总体大小：

- 约 `1.4 GB`

来源说明：

- 不是原始 `TCGA-GBM/LGG` MRI 全 collection
- 而是 `BraTS-TCGA-*` 这类 BraTS 风格的派生 MRI 资源
- 通常包含：
  - 预处理后的 NIfTI
  - segmentation
  - 与 BraTS 任务体系一致的肿瘤子区信息

下载方式：

- 下载源：`TCIA` 体系下的 `BraTS-TCGA-*` 资源
- 实际目录名称显示为：
  - `BraTS-TCGA-GBM`
  - `BraTS-TCGA-LGG`
- 这些资源不是本机直接从服务器下载得到的 `TCIA` 原始全 collection，而是后续整理到当前目录的 `BraTS` 派生 MRI 结果
- 当前文档只记录最终数据现状；如果后续需要完全复现 MRI 下载过程，应另外保留：
  - 原始下载链接
  - DOI
  - 下载脚本或同步命令

相关公开出处在论文和资源页中通常对应：

- `TCGA-LGG` segmentation labels and radiomic features
  - DOI: `10.7937/K9/TCIA.2017.GJQ7R0EF`
- `TCGA-GBM` segmentation labels
  - DOI: `10.7937/K9/TCIA.2017.KLXWJJ1Q`

MRI 病例目录内常见文件：

- `*_t1.nii.gz`
- `*_t1Gd.nii.gz`
- `*_t2.nii.gz`
- `*_flair.nii.gz`
- `*_GlistrBoost.nii.gz`
- `*_GlistrBoost_ManuallyCorrected.nii.gz`

这意味着 MRI 侧至少已经具备：

- 四个常用 MRI 序列
- 自动/人工修正后的肿瘤分割结果

---

## 4. WSI 和 MRI 之间的关系

这批数据现在已经能支撑很多实验，但必须明确它们的关系：

### 4.1 不是完整等价的“官方原始配对包”

当前目录里的两部分数据来源不同：

- `WSI`：`GDC` 公开 slide
- `MRI`：`BraTS-TCGA-*` 派生 MRI 结果集

所以不能直接把 `/wsi` 和 `/mri` 视作：

- 同样规模
- 同样病人数
- 同样病例全集

因为当前统计就能看出规模不同：

- WSI：
  - `GBM 389`
  - `LGG 491`
- MRI：
  - `BraTS GBM 102`
  - `BraTS LGG 65`

### 4.2 当前能够直接建立的病例级配对

按 `TCGA-XX-XXXX` 病例号求交集后，当前这套数据中**可以直接配对**的病例数为：

- `GBM`: `68`
- `LGG`: `65`
- `总计`: `133`

这 `133` 例是目前最适合直接拿来做 `MRI + WSI` 联合实验的病例集合。

也就是说：

- `GBM`：
  - WSI 有 `389`
  - MRI 有 `102`
  - 真正交集只有 `68`
- `LGG`：
  - WSI 有 `491`
  - MRI 有 `65`
  - 当前 `65` 个 MRI 病例都能在 WSI 中找到对应病例号

### 4.3 更适合的理解方式

当前目录更适合被理解为：

- 一套**已完整下载的 `TCGA-GBM/TCGA-LGG` 公开 WSI**
- 加上一套**可用于 MRI 建模/分割/特征提取的 `BraTS-TCGA-GBM/LGG` MRI 资源**

如果后续要做严格患者级多模态配对，仍然需要：

- 基于 `TCGA case id / patient id`
- 单独建立交集映射表
- 检查每个病例在：
  - WSI
  - MRI
  - segmentation
  - 标签
  上是否同时存在

---

## 5. 标签与监督信息

这部分需要分 `WSI` 和 `MRI` 分开理解。

### 5.1 WSI 侧已有标签/元数据

当前 `WSI` manifest 中已经包含：

- `project_id`
  - `TCGA-GBM`
  - `TCGA-LGG`
- `submitter_id`
- `file_id`
- `file_name`
- `sample_type`
  - 当前可见为 `Primary Tumor`
- `tissue_or_organ_of_origin`

因此在最基础层面，WSI 已经天然带有：

- `GBM / LGG` 这一级项目标签
- 病例号
- slide 文件级别标识

但要注意：

- 当前 manifest **还没有直接展开到更细粒度的 WHO 2021 分型**
- 也没有把 `IDH / 1p19q / MGMT` 等分子标签直接并进来
- 如果后续要做这些任务，需要再从 `TCGA`/临床表或已有论文整理的标签表补充

另外，当前已经进一步整理了交集病例的公开标签表。原始交集表位于：

- `/mnt/MRI_WSI/tcga_tcia_glioma_paired/metadata/tcga_wsi_brats_mri_intersection_labels.tsv`

这张表覆盖当前 `133` 个 `MRI + WSI` 交集病例，并已经包含：

- `submitter_id`
- `project_id`
- `cohort_label`
- `primary_diagnosis`
- `days_to_death`
- `days_to_last_follow_up`
- `vital_status`
- `gender`
- `race`

但实际核对后需要特别注意：

- 原始表中 `days_to_last_follow_up` 有 `133 / 133` 个非空值
- 原始表中 `days_to_death` 为 `0 / 133` 个非空值
- 原始表中 `vital_status` 为 `0 / 133` 个非空值

也就是说，原始交集表**有生存相关列名，但事件状态尚未填入**，不能直接用于正式 OS / c-index 生存训练。

目前已使用 `GDC cases` 接口补齐基础 OS 字段，增强标签表位于：

- `/mnt/MRI_WSI/tcga_tcia_glioma_paired/metadata/tcga_wsi_brats_mri_intersection_labels_survival.tsv`

增强表的字段来源和统计如下：

- `vital_status`：来自 `demographic.vital_status`
  - `Dead -> 1`
  - `Alive -> 0`
  - 当前统计：`Dead/Event = 78`，`Alive/Censored = 55`
- `days_to_death`：来自 `demographic.days_to_death`
  - 当前统计：`78 / 133` 个非空，对应死亡病例
- `days_to_last_follow_up`：作为项目训练代码中的观察时间字段
  - 死亡病例使用 `days_to_death`
  - 删失病例使用原始 `days_to_last_follow_up`
  - 当前统计：`133 / 133` 个非空

因此，**基础 OS / 生存标签应使用增强表 `tcga_wsi_brats_mri_intersection_labels_survival.tsv`，而不是原始交集表**。

### 5.2 MRI 侧已有标签/监督信息

MRI 侧不是简单“原始影像”，而是带有 BraTS 风格分割结果的派生资源，因此它天然带有：

- `病例号`
- 多序列 MRI：
  - `T1`
  - `T1Gd`
  - `T2`
  - `FLAIR`
- 肿瘤分割：
  - `GlistrBoost`
  - `GlistrBoost_ManuallyCorrected`

因此 MRI 侧已经具备：

- segmentation 监督
- 多序列 MRI 体数据

但同样要注意：

- 当前 MRI 目录本身**不是一个现成的分类标签表**
- 它更偏向：
  - 影像本体
  - 分割标签
  - 预处理后可直接建模的数据

### 5.3 目前可直接用于哪些标签任务

不额外补标签表的情况下，目前最稳妥可直接做的是：

- `GBM vs LGG` 二分类
  - 依据 `project_id`
- 基于 MRI segmentation 的 ROI / radiomics / patch 提取
- 基于 WSI 的 slide-level / patch-level 病理建模
- 基于增强表中 `days_to_last_follow_up / vital_status` 的基础 OS / 生存分析

如果要进一步做：

- `Astrocytoma / Oligodendroglioma / GBM`
- `IDH`
- `1p/19q`
- `MGMT`

则需要额外构建统一标签表。

需要进一步区分两类情况：

- **OS / 生存分析**
  - 现在可以开始做基础版本
  - 必须使用增强表 `tcga_wsi_brats_mri_intersection_labels_survival.tsv`
  - 当前增强表覆盖 `133` 个交集病例，其中 `78` 个事件、`55` 个删失
- **IDH / 1p19q / 更细粒度 WHO 分层**
  - 这些任务在你整理过的论文里确实经常出现
  - 但当前本地还没有统一并好的分子标签表
  - 如果要做，需要继续从 `TCGA` 公开病例注释或配套标签表补充

---

## 6. 目前已经可以做什么

现在已经可以直接开始：

- 病理侧全量建库
- `GBM/LGG` 的 WSI patch 提取
- MRI 侧 NIfTI / segmentation 读取与检查
- 基于病例 ID 的交集计算
- 小规模 MRI + WSI 对齐实验
- 先在 `133` 个交集病例上做多模态 pipeline 调试
- 直接开展 `GBM vs LGG` 的粗粒度多模态分类
- 基于增强 survival 标签表开展基础 OS 生存预测

如果要做正式的严格配对实验，建议下一步：

1. 生成 `WSI` 病例清单
2. 生成 `BraTS MRI` 病例清单
3. 基于 `TCGA-XX-XXXX` 形式的病例号求交集
4. 为这 `133` 个交集病例建立统一 metadata 表
5. 使用增强 survival 表进行 OS 实验
6. 额外补充分子/病理亚型标签表

---

## 6.1 PatchCaption 项目中的当前接入状态

当前已经在 `PatchCaption` 项目中增加了病理侧的基础接入：

- 数据集别名：
  - `TCGA_GLIOMA`
  - `GLIOMA`
  - `GBMLGG`
- 配置文件：
  - `/workspace/PatchCaption/configs/TCGA_GLIOMA/MambaMILv2.yaml`
- 生存标签补全脚本：
  - `/workspace/PatchCaption/scripts/build_glioma_survival_labels.py`
- 默认使用的增强标签表：
  - `/mnt/MRI_WSI/tcga_tcia_glioma_paired/metadata/tcga_wsi_brats_mri_intersection_labels_survival.tsv`
- 使用的病理特征：
  - `TRIDENT` 输出的 `uni_v1` patch features
  - 目录：`/mnt/MRI_WSI/tcga_tcia_glioma_paired/wsi/trident_process/20x_256px_0px_overlap/features_uni_v1`
  - 单个 `.h5` 文件包含：
    - `features`: patch feature bag，维度为 `N x 1024`
    - `coords`: patch 坐标，维度为 `N x 2`

示例运行命令：

```bash
/opt/conda/envs/mil/bin/python main.py \
  --gpu 0 \
  --cancer GBMLGG \
  --model_name MambaMILv2
```

已验证：

- 增强标签表覆盖 `133` 个病例
- `vital_status`: `78` 个事件，`55` 个删失
- 第一例 `TCGA-02-0006` 合并 2 张 WSI 后得到 `24375 x 1024` 的 patch feature bag
- `MambaMILv2` 在 CUDA 上可以完成一次前向，输出为 `1 x 4` 的离散时间 hazard

---

## 7. 当前状态总结

可以把当前结果简单记成：

- `TCGA-GBM/TCGA-LGG WSI`：**完成**
- `BraTS-TCGA-GBM/LGG MRI`：**已到位**
- `严格患者级交集`：**当前已能直接得到 `133` 例**
- `基础 OS / survival 标签`：**增强表已补齐，可用于基础生存实验**
- `更细粒度标签表`：**仍需要后续补充**

一句话总结：

- **`TCGA-GBM/TCGA-LGG` 的公开 WSI 已经全量完成，`BraTS-TCGA-GBM/LGG` MRI 资源也已经补齐到可用版本；当前可以直接在 `133` 个病例交集上启动病理侧或 MRI + WSI 联合实验。基础 OS 生存实验应使用增强 survival 标签表；若要做更细粒度亚型/分子任务，还需要进一步补标签表。**
