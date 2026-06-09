# C-index 监控工具使用指南

## 📁 文件说明

本项目包含以下监控工具：

1. **`monitor_cindex.py`** - 主监控脚本
2. **`quick_view.py`** - 快速查看单个实验结果
3. **`tuning_plots/`** - 生成的可视化图表文件夹

## 🚀 快速开始

### 方法 1：查看所有实验（推荐）

```bash
# 一次性生成所有图表（包括单 fold 和所有 fold 平均图）
python monitor_cindex.py --once
```

这会在 `tuning_plots/` 文件夹中生成：
- 16 个单独实验的 C-index 曲线图（Fold 0）
- 16 个所有 fold 的平均曲线图（带标准差阴影）
- 4 个数据集对比图（KIRC、LIHC、LUAD、LUSC）

### 方法 2：只查看特定 fold

```bash
# 只生成 Fold 0 的图表
python monitor_cindex.py --once --fold 0

# 只生成 Fold 1 的图表
python monitor_cindex.py --once --fold 1
```

### 方法 3：只看所有 fold 的平均曲线

```bash
# 只生成所有 fold 的平均曲线图
python monitor_cindex.py --once --all_folds
```

### 方法 4：持续监控训练过程

```bash
# 每 30 秒自动刷新图表
python monitor_cindex.py
```

适合在训练过程中实时监控进度。

### 方法 5：快速查看单个实验

```bash
# 查看特定实验的结果
python quick_view.py PatchCaptionProtoSurv_KIRC_proto_weight0.001_GPU2_20260519_081759.log
```

## 📊 图表类型说明

### 类型 1：单 Fold 图表（`_fold0.png`）

显示指定 fold 的详细训练曲线：
- **蓝色曲线**：Training C-index
- **绿色曲线**：Validation C-index  
- **红色曲线**：Test C-index
- **🔵 加粗圆点**：被早停策略选中保存的 checkpoint

**适用场景**：分析某个具体 fold 的训练细节

### 类型 2：所有 Fold 平均图（`_all_folds.png`） ⭐ 新增

显示所有 fold 的平均性能（均值 ± 标准差）：
- **实线**：5 个 fold 的平均 C-index
- **阴影区域**：标准差范围（±1 std）
- **三个子图**：Train / Val / Test 分别展示
- **黄色标注**：显示已完成的 fold 数量（如 "Completed folds: 3/5"）

**优势**：
- ✅ **全面评估**：看到模型的整体性能，而非单个 fold 的偶然性
- ✅ **稳定性分析**：通过标准差判断模型的稳定性
- ✅ **支持未完成**：即使只有 2-3 个 fold 跑完，也能看到当前趋势
- ✅ **动态更新**：随着更多 fold 完成，曲线会越来越准确

**适用场景**：
- 比较不同 proto_weight 的整体性能
- 判断模型是否稳定（标准差小 = 稳定）
- 监控训练进度（看完成了几个 fold）

### 类型 3：数据集对比图（`{dataset}_comparison_fold0.png`）

同一数据集下不同 proto_weight 的对比：
1. **左图**：不同 proto_weight 的 Validation C-index 曲线对比
2. **中图**：不同 proto_weight 的 Test C-index 曲线对比
3. **右图**：最终 Test C-index 的柱状图对比

## ✨ 核心特性

### 1. Checkpoint 标记

被早停策略选中的 checkpoint 会用**加粗圆点**标记：
- 蓝色圆点：Train C-index 上的保存点
- 绿色圆点：Val C-index 上的保存点
- 红色圆点：Test C-index 上的保存点

### 2. 最佳值标注

自动在图上标注验证集最佳 C-index：
```
Best Val: 0.7405
@ Epoch 7
```

### 3. 动态 Y 轴范围

根据实际数据自动调整 Y 轴范围，放大细微差异：
- 如果 C-index 在 0.65-0.75 之间，Y 轴会调整为 0.63-0.77
- 避免固定 0.4-1.0 导致曲线看起来太平

### 4. 实时更新

在持续监控模式下，脚本会：
- 每 30 秒扫描一次日志文件夹
- 自动检测新的日志文件
- 重新生成所有图表

## 🎯 使用场景

### 场景 1：调参实验完成后分析

```bash
# 生成所有图表
python monitor_cindex.py --once
```

然后：
1. 查看 `_all_folds.png` 比较不同 proto_weight 的整体性能
2. 选择标准差小、均值高的配置
3. 查看 `_fold0.png` 了解具体训练细节

### 场景 2：训练过程中实时监控

```bash
# 在一个终端中启动监控
python monitor_cindex.py --interval 60

# 在另一个终端中继续训练
bash run_models.sh
```

观察 `_all_folds.png` 中的 "Completed folds" 数量增加。

### 场景 3：快速检查某个实验

```bash
python quick_view.py <日志文件名>
```

### 场景 4：部分 fold 未完成时分析

即使只有 2-3 个 fold 跑完，也可以：
```bash
python monitor_cindex.py --once --all_folds
```

图中会显示 "Completed folds: 2/5"，你可以看到当前趋势，无需等待全部完成。

## 📈 数据分析建议

### 观察要点

#### 单 Fold 图
1. **收敛速度**：曲线达到平稳的速度
2. **过拟合迹象**：Train 和 Val/Test 曲线的差距
3. **保存点分布**：加粗圆点的数量和位置
4. **最佳 epoch**：黄色标注框显示的 epoch

#### 所有 Fold 平均图 ⭐
1. **均值高低**：平均 C-index 越高越好
2. **标准差大小**：阴影越窄，模型越稳定
3. **完成进度**：右上角显示已完成 fold 数量
4. **趋势一致性**：各 fold 是否都呈现相似的趋势

### Proto Weight 选择

通过对比图可以直观看出：
- 哪个 proto_weight 收敛最快
- 哪个 proto_weight 最终性能最好
- 哪个 proto_weight 最稳定（标准差最小）
- 是否存在过拟合现象

## 🔧 自定义配置

### 修改刷新间隔

```bash
# 改为每 60 秒刷新
python monitor_cindex.py --interval 60
```

### 指定日志目录

```bash
python monitor_cindex.py --once --log_dir /path/to/logs
```

### 组合使用参数

```bash
# 同时生成 Fold 0 和所有 fold 平均图
python monitor_cindex.py --once --fold 0 --all_folds

# 只生成 Fold 2 的图
python monitor_cindex.py --once --fold 2
```

## ❓ 常见问题

### Q1: `_all_folds.png` 和 `_fold0.png` 有什么区别？

A: 
- `_fold0.png`：只显示第一个 fold 的详细曲线
- `_all_folds.png`：显示所有 fold 的平均曲线 ± 标准差，更全面

### Q2: 为什么有些 `_all_folds.png` 显示 "Completed folds: 2/5"？

A: 说明该实验只有 2 个 fold 跑完了，还有 3 个在训练中。图表会基于已完成的 2 个 fold 计算平均值。

### Q3: 应该优先看哪个图？

A: 
- **初步筛选**：看 `_all_folds.png`，选择均值高、标准差小的配置
- **深入分析**：看对应的 `_fold0.png`，了解训练细节
- **最终决策**：等所有 fold 完成后，再看完整的 `_all_folds.png`

### Q4: 为什么有些曲线长度不一致？

A: 脚本会自动对齐数据，确保 train/val/test 曲线长度一致。对于未完成的 fold，只会显示已训练的 epoch。

### Q5: 如何停止持续监控？

A: 按 `Ctrl+C` 即可停止。

### Q6: 图表保存在哪里？

A: 默认保存在 `tuning_plots/` 文件夹。

### Q7: 可以修改图表样式吗？

A: 可以编辑 `monitor_cindex.py` 中的绘图函数。

## 📝 日志格式要求

脚本期望的日志格式：

```
Training on fold 1/5 with 310 training samples and 98 test samples
Fold0 Epoch 1/150, 
[Training]	 loss (nn):4.1785 c_index: 0.5595, p-value: 5.867e-03
Validation loss: 3.9740, Validation c-index: 0.6924
 Test c-index: 0.6298
...
[early-stopping] validation cindex increased (0.736473 --> 0.736473). Saving model ...
```

关键标记：
- `Training on fold \d+/\d+` - fold 标识
- `Fold\d+ Epoch \d+/\d+` - epoch 标识
- `[Training].*?c_index:` - 训练 C-index
- `Validation c-index:` - 验证 C-index
- `Test c-index:` - 测试 C-index
- `Saving model` - 模型保存标记

## 🎉 示例输出

```
📊 处理 16 个日志文件...

📈 生成所有 Fold 的平均曲线图...

✅ 已生成多 Fold 图: tuning_plots/PatchCaptionProtoSurv_KIRC_proto_weight0.001_all_folds.png
✅ 已生成多 Fold 图: tuning_plots/PatchCaptionProtoSurv_LIHC_proto_weight0.005_all_folds.png
...

✅ 所有图表已生成到 tuning_plots/ 文件夹
```

---

**提示**：建议在训练完成后运行 `python monitor_cindex.py --once` 生成完整的分析报告，重点关注 `_all_folds.png` 文件来评估模型的整体性能和稳定性。
