import torch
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


def train_epoch(model, optimizer, trainloader, loss_type, device):   
    model.train()
    tbar = tqdm(trainloader, desc='\r')

    pred_all = None
    status_all = None
    survtime_all = None

    loss_all = []

    for _, sampled_batch in enumerate(tbar):

        X, (survtime, status) = sampled_batch 

        img = [x.to(device) for x in X] if isinstance(X, list) else X.to(device)
        survtime = survtime.to(device)
        status = status.to(device)

        hazards = model(img) 

        if loss_type == 'nll': 
            loss_surv = nll_loss(hazards, survtime, status)
        else:
            loss_surv = ifmle(hazards, survtime, status) + sur_emd(hazards, survtime, status)
            # loss_surv = ifmle(hazards, survtime, status)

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
           
            X, (survtime, status) = sampled_batch 

            img = [x.to(device) for x in X]  if isinstance(X, list) else X.to(device)
            survtime = survtime.to(device)
            status = status.to(device)
            
            
            pred = model(img)
            risk_pred = calc_survival_risk(pred, loss_type)

            risk_all.append(risk_pred)
            survtime_all.append(survtime)
            status_all.append(status)

    risk_all = torch.stack(risk_all, dim=0)
    survtime_all = torch.stack(survtime_all, dim=0)
    status_all = torch.stack(status_all, dim=0)

    c_index = CIndex_lifeline(risk_all, survtime_all, status_all)

    return c_index
