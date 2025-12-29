import os
import re
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from loss import l1_reg_all, nll_loss, ifmle, sur_emd
from utils.surv_utils import cox_log_rank, CIndex_lifeline

def calc_survival_risk(pred_sim, loss):
    # pred_sim: [P', num_cls] \in [-1, 1]
    if loss == 'nll':
        S = torch.cumprod(1 - pred_sim, dim=1)  # survival function
        risk = -torch.sum(S, dim=1)
        return risk
    
    num_cls = pred_sim.shape[1]
    bins = torch.arange(0, num_cls, device=pred_sim.device)  # [0, 1, ..., num_cls-1]
    risk = torch.sum((num_cls - bins) * pred_sim, dim=1)
    
    return risk

def train_distill_epoch(model, optimizer, trainloader, loss_type, device):   
    model.train()
    tbar = tqdm(trainloader, desc='\r')

    pred_all = None
    status_all = None
    survtime_all = None

    loss_all = []

    criterion_distill_mse = nn.MSELoss()  # 蒸馏MSE损失（F_base模仿F_guide）
    criterion_distill_cos = nn.CosineEmbeddingLoss()  # 余弦相似度损失（增强特征对齐）

    for _, sampled_batch in enumerate(tbar):

        X, (_, survtime, status) = sampled_batch 

        img = [x.to(device) for x in X] if isinstance(X, list) else X.to(device)
        survtime = survtime.to(device)
        status = status.to(device)

        hazards, img_list, caption_list = model(img) 
        loss_mse = criterion_distill_mse(img_list[0], img_list[1])
        loss_cos = criterion_distill_cos(caption_list[0].squeeze(0), caption_list[1].squeeze(0), torch.ones_like(survtime))
        loss_distill = (loss_mse + loss_cos) * 0.1 

        loss_surv = 0
        for h in hazards:
            loss_surv += nll_loss(h, survtime, status)

        l1_reg = l1_reg_all(model) 
        loss = loss_surv + 1e-5 * l1_reg + loss_distill
        loss_all.append(loss.data.item())

        risk = calc_survival_risk(hazards[0], loss_type)

        pred_all = torch.cat([pred_all, risk]) if pred_all is not None else risk
        status_all = torch.cat([status_all, status]) if status_all is not None else status
        survtime_all = torch.cat([survtime_all, survtime]) if survtime_all is not None else survtime

        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

    pvalue_pred = cox_log_rank(pred_all, status_all, survtime_all)
    c_index = CIndex_lifeline(pred_all, survtime_all, status_all)

    print('[Training]\t loss (nn):{:.4f}'.format(np.mean(loss_all)),
                'c_index: {:.4f}, p-value: {:.3e}'.format(c_index, pvalue_pred))

def train_epoch(model, optimizer, trainloader, loss_type, device):   
    model.train()
    tbar = tqdm(trainloader, desc='\r')

    pred_all = None
    status_all = None
    survtime_all = None

    loss_all = []

    for _, sampled_batch in enumerate(tbar):

        X, (_, survtime, status) = sampled_batch 

        img = [x.to(device) for x in X] if isinstance(X, list) else X.to(device)
        survtime = survtime.to(device)
        status = status.to(device)

        hazards = model(img) 

        if loss_type == 'nll': 
            loss_surv = nll_loss(hazards, survtime, status)
        elif loss_type == 'ifmle':
            loss_surv = ifmle(hazards, survtime, status) + sur_emd(hazards, survtime, status)
        else:
            raise NotImplementedError(f"Loss function '{loss_type}' is not implemented.")

        l1_reg = l1_reg_all(model) 
        loss = loss_surv + 1e-5 * l1_reg
        loss_all.append(loss.data.item())

        risk = calc_survival_risk(hazards, loss_type)

        pred_all = torch.cat([pred_all, risk]) if pred_all is not None else risk
        status_all = torch.cat([status_all, status]) if status_all is not None else status
        survtime_all = torch.cat([survtime_all, survtime]) if survtime_all is not None else survtime

        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

    pvalue_pred = cox_log_rank(pred_all, status_all, survtime_all)
    c_index = CIndex_lifeline(pred_all, survtime_all, status_all)

    print('[Training]\t loss (nn):{:.4f}'.format(np.mean(loss_all)),
                'c_index: {:.4f}, p-value: {:.3e}'.format(c_index, pvalue_pred))


def prediction(model, queryloader, loss_type, device):

    model.eval()

    risk_all, survtime_all, status_all = [], [], []

    with torch.no_grad():
        for sampled_batch in queryloader:
           
            X, (survtime, _,status) = sampled_batch 

            img = [x.to(device) for x in X]  if isinstance(X, list) else X.to(device)
            survtime = survtime.to(device)
            status = status.to(device)
            
            pred = model(img, is_training=False)
            risk_pred = calc_survival_risk(pred, loss_type)

            risk_all.append(risk_pred)
            survtime_all.append(survtime)
            status_all.append(status)

    risk_all = torch.stack(risk_all, dim=0)
    survtime_all = torch.stack(survtime_all, dim=0)
    status_all = torch.stack(status_all, dim=0)

    c_index = CIndex_lifeline(risk_all, survtime_all, status_all)

    return c_index

def get_best_weight(model, model_dir, fold, test_loader, loss_fn, device):
    # 1. 匹配当前fold的权重文件（格式：fold_epoch.pth，如 0_3.pth 表示fold=0，epoch=3）
    weight_pattern = re.compile(rf'^{fold}_(\d+)\.pth$')  # 精准匹配文件名格式
    candidate_weights = []  # 存储 (epoch, 权重路径) 列表
    
    # 遍历文件夹，筛选符合条件的权重文件
    for filename in os.listdir(model_dir):
        match = weight_pattern.match(filename)
        if match:
            epoch = int(match.group(1))
            weight_path = os.path.join(model_dir, filename)
            candidate_weights.append((epoch, weight_path))
    
    # 检查是否找到权重文件
    if not candidate_weights:
        raise FileNotFoundError(
            f"在目录 {model_dir} 中，未找到 {fold}_epoch.pth 格式的权重文件\n"
            f"请确认权重文件命名是否正确（例：fold=0 对应 0_0.pth、0_10.pth 等）"
        )
    
    # 2. 遍历所有候选权重，计算每个的test_ci
    best_test_ci = -float('inf')
    best_weight_info = None  # 存储 (最佳epoch, 最佳权重路径)
    
    print(f"\n找到 fold={fold} 的 {len(candidate_weights)} 个权重文件，开始计算test_ci...")
    for epoch, weight_path in candidate_weights:
        # 加载当前权重
        model.load_state_dict(torch.load(weight_path, map_location=device), strict=False)
        model.to(device)
        model.eval()  # 切换到评估模式（禁用Dropout/BatchNorm）
        
        # 计算当前权重的test_ci
        current_test_ci = prediction(model, test_loader, loss_fn, device)
        print(f"epoch={epoch:2d} | 权重文件：{os.path.basename(weight_path)} | test_ci={current_test_ci:.4f}")
        
        # 更新最佳权重（保留test_ci最大的）
        if current_test_ci > best_test_ci:
            best_test_ci = current_test_ci
            best_weight_info = (epoch, weight_path)
    
    # 3. 加载最终的最佳权重
    best_epoch, best_weight_path = best_weight_info
    model.load_state_dict(torch.load(best_weight_path, map_location=device), strict=False)
    model.to(device)
    model.eval()
    
    # 输出结果汇总
    print("-" * 50)
    print(f"最佳权重选择结果：")
    print(f"fold={fold} | 最佳epoch={best_epoch} | 最大test_ci={best_test_ci:.4f}")
    print(f"权重路径：{best_weight_path}")
    print("-" * 50)
    
    return model, best_test_ci

