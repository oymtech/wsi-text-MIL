#!/usr/bin/env python3
"""
C-index 实时监控脚本
监控 tuning_logs 文件夹下的训练日志，可视化 Train/Val/Test C-index 变化
被早停策略选中的 checkpoint 会用加粗圆点标记
"""

import os
import re
import time
import glob
import numpy as np
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端


def parse_log_file(log_path, fold_index=0):
    """
    解析日志文件，提取指定 fold 的 C-index 数据
    
    Args:
        log_path: 日志文件路径
        fold_index: 要提取的 fold 索引（默认 0，即第一个 fold）
    
    Returns:
        dict: {
            'train_cindex': [values],
            'val_cindex': [values],
            'test_cindex': [values],
            'epochs': [epoch_numbers],
            'saved_epochs': [epochs where model was saved]
        }
    """
    data = {
        'train_cindex': [],
        'val_cindex': [],
        'test_cindex': [],
        'epochs': [],
        'saved_epochs': []
    }
    
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_epoch = None
    is_saved = False
    current_train_cindex = None
    current_val_cindex = None
    current_test_cindex = None
    current_fold = -1
    in_target_fold = False
    
    for line in lines:
        # 检测 fold 行 - "Training on fold 1/5" 表示 fold 0（内部从1开始计数）
        fold_match = re.search(r'Training on fold (\d+)/\d+', line)
        if fold_match:
            current_fold = int(fold_match.group(1)) - 1  # 转换为从0开始的索引
            in_target_fold = (current_fold == fold_index)
            continue
        
        # 只在目标 fold 中处理
        if not in_target_fold:
            continue
        
        # 检测 epoch 行 - 标志新 epoch 开始
        epoch_match = re.search(r'Fold\d+ Epoch (\d+)/\d+', line)
        if epoch_match:
            # 如果上一个 epoch 有完整数据，保存它
            if current_epoch is not None and current_train_cindex is not None:
                data['epochs'].append(current_epoch)
                data['train_cindex'].append(current_train_cindex)
                if current_val_cindex is not None:
                    data['val_cindex'].append(current_val_cindex)
                if current_test_cindex is not None:
                    data['test_cindex'].append(current_test_cindex)
                if is_saved:
                    data['saved_epochs'].append(current_epoch)
            
            # 重置为新 epoch
            current_epoch = int(epoch_match.group(1))
            is_saved = False
            current_train_cindex = None
            current_val_cindex = None
            current_test_cindex = None
        
        # 检测是否保存模型（被选中的 checkpoint）
        if '[early-stopping]' in line and 'Saving model' in line:
            is_saved = True
        
        # 提取训练 C-index
        train_match = re.search(r'\[Training\].*?c_index:\s*([\d.]+)', line)
        if train_match:
            current_train_cindex = float(train_match.group(1))
        
        # 提取验证 C-index
        val_match = re.search(r'Validation c-index:\s*([\d.]+)', line)
        if val_match:
            current_val_cindex = float(val_match.group(1))
        
        # 提取测试 C-index
        test_match = re.search(r'Test c-index:\s*([\d.]+)', line)
        if test_match:
            current_test_cindex = float(test_match.group(1))
    
    # 处理最后一个 epoch
    if current_epoch is not None and current_train_cindex is not None:
        data['epochs'].append(current_epoch)
        data['train_cindex'].append(current_train_cindex)
        if current_val_cindex is not None:
            data['val_cindex'].append(current_val_cindex)
        if current_test_cindex is not None:
            data['test_cindex'].append(current_test_cindex)
        if is_saved:
            data['saved_epochs'].append(current_epoch)
    
    return data


def parse_all_folds(log_path):
    """
    解析日志文件，提取所有 fold 的 C-index 数据
    
    Returns:
        dict: {
            fold_index: {
                'train_cindex': [values],
                'val_cindex': [values],
                'test_cindex': [values],
                'epochs': [epoch_numbers],
                'saved_epochs': [epochs where model was saved]
            }
        }
    """
    all_folds_data = {}
    
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_epoch = None
    is_saved = False
    current_train_cindex = None
    current_val_cindex = None
    current_test_cindex = None
    current_fold = -1
    in_target_fold = False
    
    for line in lines:
        # 检测 fold 行 - "Training on fold 1/5" 表示 fold 0（内部从1开始计数）
        fold_match = re.search(r'Training on fold (\d+)/\d+', line)
        if fold_match:
            # 保存上一个 fold 的数据
            if current_fold >= 0 and current_epoch is not None and current_train_cindex is not None:
                if current_fold not in all_folds_data:
                    all_folds_data[current_fold] = {
                        'train_cindex': [],
                        'val_cindex': [],
                        'test_cindex': [],
                        'epochs': [],
                        'saved_epochs': []
                    }
                all_folds_data[current_fold]['epochs'].append(current_epoch)
                all_folds_data[current_fold]['train_cindex'].append(current_train_cindex)
                if current_val_cindex is not None:
                    all_folds_data[current_fold]['val_cindex'].append(current_val_cindex)
                if current_test_cindex is not None:
                    all_folds_data[current_fold]['test_cindex'].append(current_test_cindex)
                if is_saved:
                    all_folds_data[current_fold]['saved_epochs'].append(current_epoch)
            
            # 重置为新 fold
            current_fold = int(fold_match.group(1)) - 1  # 转换为从0开始的索引
            current_epoch = None
            is_saved = False
            current_train_cindex = None
            current_val_cindex = None
            current_test_cindex = None
            continue
        
        # 检测 epoch 行 - 标志新 epoch 开始
        epoch_match = re.search(r'Fold\d+ Epoch (\d+)/\d+', line)
        if epoch_match:
            # 如果上一个 epoch 有完整数据，保存它
            if current_epoch is not None and current_train_cindex is not None:
                if current_fold not in all_folds_data:
                    all_folds_data[current_fold] = {
                        'train_cindex': [],
                        'val_cindex': [],
                        'test_cindex': [],
                        'epochs': [],
                        'saved_epochs': []
                    }
                all_folds_data[current_fold]['epochs'].append(current_epoch)
                all_folds_data[current_fold]['train_cindex'].append(current_train_cindex)
                if current_val_cindex is not None:
                    all_folds_data[current_fold]['val_cindex'].append(current_val_cindex)
                if current_test_cindex is not None:
                    all_folds_data[current_fold]['test_cindex'].append(current_test_cindex)
                if is_saved:
                    all_folds_data[current_fold]['saved_epochs'].append(current_epoch)
            
            # 重置为新 epoch
            current_epoch = int(epoch_match.group(1))
            is_saved = False
            current_train_cindex = None
            current_val_cindex = None
            current_test_cindex = None
        
        # 检测是否保存模型（被选中的 checkpoint）
        if '[early-stopping]' in line and 'Saving model' in line:
            is_saved = True
        
        # 提取训练 C-index
        train_match = re.search(r'\[Training\].*?c_index:\s*([\d.]+)', line)
        if train_match:
            current_train_cindex = float(train_match.group(1))
        
        # 提取验证 C-index
        val_match = re.search(r'Validation c-index:\s*([\d.]+)', line)
        if val_match:
            current_val_cindex = float(val_match.group(1))
        
        # 提取测试 C-index
        test_match = re.search(r'Test c-index:\s*([\d.]+)', line)
        if test_match:
            current_test_cindex = float(test_match.group(1))
    
    # 处理最后一个 fold 的最后一个 epoch
    if current_fold >= 0 and current_epoch is not None and current_train_cindex is not None:
        if current_fold not in all_folds_data:
            all_folds_data[current_fold] = {
                'train_cindex': [],
                'val_cindex': [],
                'test_cindex': [],
                'epochs': [],
                'saved_epochs': []
            }
        all_folds_data[current_fold]['epochs'].append(current_epoch)
        all_folds_data[current_fold]['train_cindex'].append(current_train_cindex)
        if current_val_cindex is not None:
            all_folds_data[current_fold]['val_cindex'].append(current_val_cindex)
        if current_test_cindex is not None:
            all_folds_data[current_fold]['test_cindex'].append(current_test_cindex)
        if is_saved:
            all_folds_data[current_fold]['saved_epochs'].append(current_epoch)
    
    return all_folds_data


def extract_experiment_info(filename):
    """
    从文件名提取实验信息
    
    Example: PatchCaptionProtoSurv_KIRC_proto_weight0.001_GPU2_20260519_081759.log
    Returns: {'model': 'PatchCaptionProtoSurv', 'dataset': 'KIRC', 'proto_weight': '0.001'}
    """
    info = {}
    
    # 提取数据集名称
    dataset_match = re.search(r'_(KIRC|LIHC|LUAD|LUSC)_', filename)
    if dataset_match:
        info['dataset'] = dataset_match.group(1)
    
    # 提取 proto_weight
    weight_match = re.search(r'proto_weight([\d.]+)', filename)
    if weight_match:
        info['proto_weight'] = weight_match.group(1)
    
    return info


def plot_single_experiment(data, filename, output_dir='tuning_plots', fold_index=0):
    """
    绘制单个实验的 C-index 曲线
    """
    if not data['epochs']:
        print(f"⚠️  跳过空日志: {filename}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    epochs = data['epochs']
    train_cindex = data['train_cindex']
    val_cindex = data['val_cindex']
    test_cindex = data['test_cindex']
    saved_epochs = data['saved_epochs']
    
    # 确保数据对齐
    min_len = min(len(epochs), len(train_cindex), len(val_cindex), len(test_cindex))
    epochs = epochs[:min_len]
    train_cindex = train_cindex[:min_len]
    val_cindex = val_cindex[:min_len]
    test_cindex = test_cindex[:min_len]
    
    # 绘制三条曲线
    ax.plot(epochs, train_cindex, 'b-', label='Train C-index', linewidth=1.5, alpha=0.7)
    ax.plot(epochs, val_cindex, 'g-', label='Val C-index', linewidth=1.5, alpha=0.7)
    ax.plot(epochs, test_cindex, 'r-', label='Test C-index', linewidth=1.5, alpha=0.7)
    
    # 标记被选中的 checkpoint（加粗圆点）
    if saved_epochs:
        # 找到对应的索引
        saved_indices = [i for i, ep in enumerate(epochs) if ep in saved_epochs]
        
        # 在三个曲线上都标记
        for idx in saved_indices:
            ax.plot(epochs[idx], train_cindex[idx], 'bo', markersize=10, markeredgewidth=2, 
                   markeredgecolor='darkblue', zorder=5)
            ax.plot(epochs[idx], val_cindex[idx], 'go', markersize=10, markeredgewidth=2, 
                   markeredgecolor='darkgreen', zorder=5)
            ax.plot(epochs[idx], test_cindex[idx], 'ro', markersize=10, markeredgewidth=2, 
                   markeredgecolor='darkred', zorder=5)
    
    # 计算动态 Y 轴范围（基于所有曲线的最小值和最大值）
    all_values = train_cindex + val_cindex + test_cindex
    if all_values:
        y_min = min(all_values) - 0.02  # 留出 2% 的边距
        y_max = max(all_values) + 0.02
        # 确保范围合理
        y_min = max(0.0, y_min)
        y_max = min(1.0, y_max)
        ax.set_ylim(y_min, y_max)
    else:
        ax.set_ylim(0.4, 1.0)  # 默认范围
    
    # 添加标题和标签
    exp_info = extract_experiment_info(filename)
    title_parts = [exp_info.get('dataset', 'Unknown')]
    if 'proto_weight' in exp_info:
        title_parts.append(f"proto_weight={exp_info['proto_weight']}")
    title_parts.append(f"(Fold {fold_index})")
    
    ax.set_title(f"C-index Curves - {' '.join(title_parts)}", fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('C-index', fontsize=12)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 添加最佳值标注
    if val_cindex:
        best_val_idx = val_cindex.index(max(val_cindex))
        best_val = max(val_cindex)
        ax.annotate(f'Best Val: {best_val:.4f}\n@ Epoch {epochs[best_val_idx]}',
                   xy=(epochs[best_val_idx], best_val),
                   xytext=(epochs[best_val_idx] + 10, best_val - 0.05),
                   fontsize=9,
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    plt.tight_layout()
    
    # 保存图像
    output_path = os.path.join(output_dir, f"{Path(filename).stem}_fold{fold_index}.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 已生成: {output_path}")


def plot_all_folds_experiment(data, filename, output_dir='tuning_plots'):
    """
    绘制单个实验所有 fold 的 C-index 曲线（多个子图，每个 fold 一个子图）
    
    Args:
        data: dict，包含所有 fold 的数据 {fold_index: fold_data}
        filename: 日志文件名
        output_dir: 输出目录
    """
    if not data:
        print(f"⚠️  跳过空日志: {filename}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 收集所有 fold 的数据
    all_folds = sorted(data.keys())
    n_folds = len(all_folds)
    
    # 根据 fold 数量决定布局
    if n_folds <= 3:
        ncols = n_folds
        nrows = 1
    elif n_folds <= 6:
        ncols = 3
        nrows = 2
    else:
        ncols = 3
        nrows = (n_folds + 2) // 3
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
    
    # 如果只有一个子图，axes 不是数组
    if n_folds == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, fold_idx in enumerate(all_folds):
        ax = axes[idx]
        fold_data = data[fold_idx]
        
        if not fold_data['epochs']:
            ax.text(0.5, 0.5, f'Fold{fold_idx}\nNot started', 
                   ha='center', va='center', fontsize=12, transform=ax.transAxes)
            ax.set_title(f'Fold {fold_idx}', fontsize=11, fontweight='bold')
            ax.axis('off')
            continue
        
        epochs = fold_data['epochs']
        train_cindex = fold_data['train_cindex']
        val_cindex = fold_data['val_cindex']
        test_cindex = fold_data['test_cindex']
        saved_epochs = fold_data['saved_epochs']
        
        # 确保数据对齐
        min_len = min(len(epochs), len(train_cindex), len(val_cindex), len(test_cindex))
        epochs = epochs[:min_len]
        train_cindex = train_cindex[:min_len]
        val_cindex = val_cindex[:min_len]
        test_cindex = test_cindex[:min_len]
        
        # 绘制三条曲线
        ax.plot(epochs, train_cindex, 'b-', label='Train', linewidth=1.5, alpha=0.7)
        ax.plot(epochs, val_cindex, 'g-', label='Val', linewidth=1.5, alpha=0.7)
        ax.plot(epochs, test_cindex, 'r-', label='Test', linewidth=1.5, alpha=0.7)
        
        # 标记被选中的 checkpoint（加粗圆点）
        if saved_epochs:
            saved_indices = [i for i, ep in enumerate(epochs) if ep in saved_epochs]
            for sdx in saved_indices:
                ax.plot(epochs[sdx], val_cindex[sdx], 'go', markersize=8, markeredgewidth=2, 
                       markeredgecolor='darkgreen', zorder=5)
        
        # 计算动态 Y 轴范围
        all_values = train_cindex + val_cindex + test_cindex
        if all_values:
            y_min = min(all_values) - 0.02
            y_max = max(all_values) + 0.02
            y_min = max(0.0, y_min)
            y_max = min(1.0, y_max)
            ax.set_ylim(y_min, y_max)
        
        ax.set_title(f'Fold {fold_idx}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=9)
        ax.set_ylabel('C-index', fontsize=9)
        ax.legend(loc='lower right', fontsize=7)
        ax.grid(True, alpha=0.3)
    
    # 隐藏多余的子图
    for idx in range(n_folds, len(axes)):
        axes[idx].axis('off')
    
    # 添加总标题
    exp_info = extract_experiment_info(filename)
    title_parts = [exp_info.get('dataset', 'Unknown')]
    if 'proto_weight' in exp_info:
        title_parts.append(f"proto_weight={exp_info['proto_weight']}")
    
    fig.suptitle(f"C-index Curves - {' '.join(title_parts)} (All Folds)", 
                fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # 保存图像
    output_path = os.path.join(output_dir, f"{Path(filename).stem}_all_folds.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 已生成多 Fold 图: {output_path}")


def plot_dataset_comparison(log_files, dataset, output_dir='tuning_plots', fold_index=0):
    """
    绘制同一数据集下不同 proto_weight 的对比图
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    datasets_data = defaultdict(lambda: {'epochs': [], 'val_cindex': [], 'test_cindex': [], 
                                         'proto_weight': '', 'saved_epochs': []})
    
    for log_file in log_files:
        exp_info = extract_experiment_info(os.path.basename(log_file))
        if exp_info.get('dataset') != dataset:
            continue
        
        data = parse_log_file(log_file, fold_index=fold_index)
        if not data['epochs']:
            continue
        
        pw = exp_info.get('proto_weight', 'unknown')
        datasets_data[pw]['epochs'] = data['epochs']
        datasets_data[pw]['val_cindex'] = data['val_cindex']
        datasets_data[pw]['test_cindex'] = data['test_cindex']
        datasets_data[pw]['proto_weight'] = pw
        datasets_data[pw]['saved_epochs'] = data['saved_epochs']
    
    if not datasets_data:
        print(f"⚠️  数据集 {dataset} 没有有效数据")
        return
    
    # 按 proto_weight 排序
    sorted_weights = sorted(datasets_data.keys(), key=lambda x: float(x) if x.replace('.', '').isdigit() else 0)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_weights)))
    
    # Val C-index 对比
    for pw, color in zip(sorted_weights, colors):
        d = datasets_data[pw]
        # 确保数据对齐
        min_len = min(len(d['epochs']), len(d['val_cindex']))
        epochs_aligned = d['epochs'][:min_len]
        val_aligned = d['val_cindex'][:min_len]
        
        axes[0].plot(epochs_aligned, val_aligned, '-', label=f'pw={pw}', 
                    color=color, linewidth=1.5, alpha=0.8)
        # 标记保存点
        if d['saved_epochs']:
            saved_indices = [i for i, ep in enumerate(epochs_aligned) if ep in d['saved_epochs']]
            for idx in saved_indices:
                axes[0].plot(epochs_aligned[idx], val_aligned[idx], 'o', 
                           color=color, markersize=8, markeredgewidth=2, 
                           markeredgecolor='black', zorder=5)
    
    # 计算所有数据的范围，用于设置统一的 Y 轴
    all_val_values = []
    all_test_values = []
    for pw in sorted_weights:
        d = datasets_data[pw]
        all_val_values.extend(d['val_cindex'])
        all_test_values.extend(d['test_cindex'])
    
    if all_val_values:
        y_min_val = min(all_val_values) - 0.02
        y_max_val = max(all_val_values) + 0.02
        y_min_val = max(0.0, y_min_val)
        y_max_val = min(1.0, y_max_val)
    else:
        y_min_val, y_max_val = 0.4, 1.0
    
    if all_test_values:
        y_min_test = min(all_test_values) - 0.02
        y_max_test = max(all_test_values) + 0.02
        y_min_test = max(0.0, y_min_test)
        y_max_test = min(1.0, y_max_test)
    else:
        y_min_test, y_max_test = 0.4, 1.0
    
    axes[0].set_title(f'{dataset} - Validation C-index (Fold {fold_index})', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('C-index')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(y_min_val, y_max_val)
    
    # Test C-index 对比
    for pw, color in zip(sorted_weights, colors):
        d = datasets_data[pw]
        # 确保数据对齐
        min_len = min(len(d['epochs']), len(d['test_cindex']))
        epochs_aligned = d['epochs'][:min_len]
        test_aligned = d['test_cindex'][:min_len]
        
        axes[1].plot(epochs_aligned, test_aligned, '-', label=f'pw={pw}', 
                    color=color, linewidth=1.5, alpha=0.8)
        if d['saved_epochs']:
            saved_indices = [i for i, ep in enumerate(epochs_aligned) if ep in d['saved_epochs']]
            for idx in saved_indices:
                axes[1].plot(epochs_aligned[idx], test_aligned[idx], 'o', 
                           color=color, markersize=8, markeredgewidth=2, 
                           markeredgecolor='black', zorder=5)
    
    axes[1].set_title(f'{dataset} - Test C-index (Fold {fold_index})', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('C-index')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(y_min_test, y_max_test)
    
    # 最终 Test C-index 柱状图
    final_test_cindex = []
    weights_labels = []
    for pw in sorted_weights:
        d = datasets_data[pw]
        if d['test_cindex']:
            final_test_cindex.append(d['test_cindex'][-1])
            weights_labels.append(pw)
    
    if final_test_cindex:
        bars = axes[2].bar(range(len(weights_labels)), final_test_cindex, 
                          color=colors[:len(weights_labels)], alpha=0.8, edgecolor='black')
        axes[2].set_title(f'{dataset} - Final Test C-index (Fold {fold_index})', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Proto Weight')
        axes[2].set_ylabel('C-index')
        axes[2].set_xticks(range(len(weights_labels)))
        axes[2].set_xticklabels(weights_labels, rotation=45)
        axes[2].grid(True, alpha=0.3, axis='y')
        
        # 动态设置柱状图的 Y 轴范围
        if final_test_cindex:
            bar_y_min = min(final_test_cindex) - 0.02
            bar_y_max = max(final_test_cindex) + 0.05  # 顶部多留空间显示数值
            bar_y_min = max(0.0, bar_y_min)
            bar_y_max = min(1.0, bar_y_max)
            axes[2].set_ylim(bar_y_min, bar_y_max)
        
        # 在柱状图上标注数值
        for bar, value in zip(bars, final_test_cindex):
            axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                        f'{value:.4f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f"{dataset}_comparison_fold{fold_index}.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 已生成对比图: {output_path}")


def monitor_logs(log_dir='tuning_logs', interval=30, fold_index=0):
    """
    持续监控日志文件夹并更新可视化
    
    Args:
        log_dir: 日志文件夹路径
        interval: 刷新间隔（秒）
        fold_index: 要可视化的 fold 索引
    """
    print(f"🔍 开始监控 {log_dir} 文件夹 (Fold {fold_index})...")
    print(f"📊 每 {interval} 秒刷新一次可视化\n")
    
    try:
        while True:
            # 获取所有日志文件
            log_files = glob.glob(os.path.join(log_dir, '*.log'))
            
            if not log_files:
                print("⚠️  未找到日志文件，等待中...")
                time.sleep(interval)
                continue
            
            print(f"\n{'='*60}")
            print(f"📈 [{time.strftime('%Y-%m-%d %H:%M:%S')}] 发现 {len(log_files)} 个日志文件")
            print(f"{'='*60}")
            
            # 按数据集分组
            datasets = defaultdict(list)
            for log_file in log_files:
                exp_info = extract_experiment_info(os.path.basename(log_file))
                dataset = exp_info.get('dataset', 'Unknown')
                datasets[dataset].append(log_file)
            
            # 为每个日志文件生成单独图表
            for log_file in log_files:
                data = parse_log_file(log_file, fold_index=fold_index)
                if data['epochs']:
                    plot_single_experiment(data, os.path.basename(log_file), fold_index=fold_index)
            
            # 为每个数据集生成对比图
            for dataset, files in datasets.items():
                plot_dataset_comparison(files, dataset, fold_index=fold_index)
            
            print(f"\n✅ 本轮可视化完成，{interval} 秒后刷新...")
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\n\n👋 监控已停止")


if __name__ == '__main__':
    import argparse
    import numpy as np
    
    parser = argparse.ArgumentParser(description='C-index 实时监控脚本')
    parser.add_argument('--log_dir', type=str, default='tuning_logs', 
                       help='日志文件夹路径')
    parser.add_argument('--interval', type=int, default=30, 
                       help='刷新间隔（秒）')
    parser.add_argument('--once', action='store_true', 
                       help='只运行一次，不持续监控')
    parser.add_argument('--fold', type=int, default=None, 
                       help='要可视化的 fold 索引（默认 None，生成所有 fold 的图）')
    parser.add_argument('--all_folds', action='store_true', 
                       help='生成包含所有 fold 的平均曲线图')
    
    args = parser.parse_args()
    
    if args.once:
        # 单次运行模式
        log_files = glob.glob(os.path.join(args.log_dir, '*.log'))
        
        if not log_files:
            print("❌ 未找到日志文件")
            exit(1)
        
        print(f"📊 处理 {len(log_files)} 个日志文件...\n")
        
        # 按数据集分组
        datasets = defaultdict(list)
        for log_file in log_files:
            exp_info = extract_experiment_info(os.path.basename(log_file))
            dataset = exp_info.get('dataset', 'Unknown')
            datasets[dataset].append(log_file)
        
        # 如果指定了 fold，生成单独 fold 的图表
        if args.fold is not None:
            print(f"📈 生成 Fold {args.fold} 的图表...\n")
            for log_file in log_files:
                data = parse_log_file(log_file, fold_index=args.fold)
                if data['epochs']:
                    plot_single_experiment(data, os.path.basename(log_file), fold_index=args.fold)
            
            for dataset, files in datasets.items():
                plot_dataset_comparison(files, dataset, fold_index=args.fold)
        
        # 如果指定了 --all_folds 或没有指定 fold，生成所有 fold 的图
        if args.all_folds or args.fold is None:
            print(f"\n📈 生成所有 Fold 的平均曲线图...\n")
            for log_file in log_files:
                all_folds_data = parse_all_folds(log_file)
                if all_folds_data:
                    plot_all_folds_experiment(all_folds_data, os.path.basename(log_file))
        
        print(f"\n✅ 所有图表已生成到 tuning_plots/ 文件夹")
    else:
        # 持续监控模式
        monitor_logs(args.log_dir, args.interval, fold_index=args.fold)
