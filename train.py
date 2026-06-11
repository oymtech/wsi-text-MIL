import os
import re
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from loss import l1_reg_all, nll_loss, ifmle, sur_emd
from utils.surv_utils import cox_log_rank, CIndex_lifeline
from loss import report_proto_loss

def unpack_model_output(output):
    if isinstance(output, tuple):
        if len(output) == 2 and isinstance(output[1], dict):
            return output[0], output[1]
        return output[0], None
    return output, None

def call_model(model, x, is_training=True):
    try:
        return model(x, is_training=is_training)
    except TypeError as exc:
        if "is_training" not in str(exc):
            raise
        return model(x)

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

def train_distill_epoch(model, optimizer, trainloader, config, device):   
    model.train()
    tbar = tqdm(trainloader, desc='\r', disable=True)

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
        loss = loss_surv + config['training']['l1_reg_weight'] * l1_reg + loss_distill
        loss_all.append(loss.data.item())

        risk = calc_survival_risk(hazards[0], config['model']['loss'])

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

    return c_index

def train_epoch(model, optimizer, trainloader, config, device):   
    model.train()
    tbar = tqdm(trainloader, desc='\r', disable=True)

    pred_all = None
    status_all = None
    survtime_all = None

    loss_all = []

    for _, sampled_batch in enumerate(tbar):

        X, (_, survtime, status) = sampled_batch 

        img = [x.to(device) for x in X] if isinstance(X, list) else X.to(device)
        survtime = survtime.to(device)
        status = status.to(device)

        output = call_model(model, img, is_training=True)
        hazards, info = unpack_model_output(output)

        if config['model']['loss'] == 'nll': 
            loss_surv = nll_loss(hazards, survtime, status)
        elif config['model']['loss'] == 'ifmle':
            loss_surv = ifmle(hazards, survtime, status) + sur_emd(hazards, survtime, status)
        else:
            raise NotImplementedError(f"Loss function '{config['model']['loss']}' is not implemented.")
        
        if info is not None:
            loss_proto_total, proto_log = report_proto_loss(info, model, config['model'])
            # loss_report_surv = nll_loss(info['report_hazard'], survtime, status)
        else:
            loss_proto_total = torch.tensor(0.0, device=device)

        l1_reg = l1_reg_all(model) 
        # loss = loss_surv + config['training']['l1_reg_weight'] * l1_reg + loss_proto_total + config['model']['report_surv_weight'] * loss_report_surv
        loss = loss_surv + config['training']['l1_reg_weight'] * l1_reg + loss_proto_total
        loss_all.append(loss.data.item())

        risk = calc_survival_risk(hazards, config['model']['loss'])

        pred_all = torch.cat([pred_all, risk]) if pred_all is not None else risk
        status_all = torch.cat([status_all, status]) if status_all is not None else status
        survtime_all = torch.cat([survtime_all, survtime]) if survtime_all is not None else survtime

        loss.backward()

        optimizer.step()
        if info is not None and "z_sem" in info and "report_emb" in info:
            if hasattr(model, "update_proto_queue"):
                model.update_proto_queue(
                    info["z_sem"],
                    info["report_emb"]
                )
        optimizer.zero_grad()

    pvalue_pred = cox_log_rank(pred_all, status_all, survtime_all)
    c_index = CIndex_lifeline(pred_all, survtime_all, status_all)

    print('[Training]\t loss (nn):{:.4f}'.format(np.mean(loss_all)),
                'c_index: {:.4f}, p-value: {:.3e}'.format(c_index, pvalue_pred))
    
    return c_index


def prediction(model, queryloader, loss_type, device, config=None):
    """
    Evaluate model on validation/test set
    
    Returns:
        tuple: (loss, c_index) if config is provided, else c_index only
    """
    model.eval()

    risk_all, survtime_all, status_all = [], [], []
    loss_all = []

    with torch.no_grad():
        for sampled_batch in queryloader:
           
            X, (survtime, bins,status) = sampled_batch 

            img = [x.to(device) for x in X]  if isinstance(X, list) else X.to(device)
            survtime = survtime.to(device)
            status = status.to(device)
            bins = bins.to(device)
            result = call_model(model, img, is_training=False)
            pred, _ = unpack_model_output(result)
            risk_pred = calc_survival_risk(pred, loss_type)

            # Calculate loss if config is provided
            if config is not None:
                if loss_type == 'nll': 
                    loss_surv = nll_loss(pred, bins, status)
                    l1_reg = l1_reg_all(model) 
                    loss = loss_surv + config['training']['l1_reg_weight'] * l1_reg
                    loss_all.append(loss.data.item())
                elif loss_type == 'ifmle':
                    loss_surv = ifmle(pred, bins, status) + sur_emd(pred, bins, status)
                    l1_reg = l1_reg_all(model) 
                    loss = loss_surv + config['training']['l1_reg_weight'] * l1_reg
                    loss_all.append(loss.data.item())

            risk_all.append(risk_pred)
            survtime_all.append(survtime)
            status_all.append(status)

    risk_all = torch.stack(risk_all, dim=0)
    survtime_all = torch.stack(survtime_all, dim=0)
    status_all = torch.stack(status_all, dim=0)

    c_index = CIndex_lifeline(risk_all, survtime_all, status_all)

    # Return both loss and c_index if config is provided
    if config is not None and len(loss_all) > 0:
        return np.mean(loss_all), c_index
    else:
        return c_index
