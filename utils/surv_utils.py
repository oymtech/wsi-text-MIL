"""
This contains survival utils to compute p-value, ci, etc

from https://github.com/huangzhii/SALMON
"""
import torch
import numpy as np
from lifelines.statistics import logrank_test
# from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_censored

def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)


def accuracy_cox(hazards, labels):
    # This accuracy is based on estimated survival events against true survival events
    hazardsdata = hazards.cpu().numpy().reshape(-1)
    median = np.median(hazardsdata)
    hazards_dichotomize = np.zeros([len(hazardsdata)], dtype=int)
    hazards_dichotomize[hazardsdata > median] = 1
    labels = labels.data.cpu().numpy()
    correct = np.sum(hazards_dichotomize == labels)
    return correct / len(labels)


def cox_log_rank(hazards, labels, survtime_all):
    hazardsdata = hazards.data.cpu().numpy().reshape(-1)
    median = np.median(hazardsdata)
    hazards_dichotomize = np.zeros([len(hazardsdata)], dtype=int)
    hazards_dichotomize[hazardsdata > median] = 1
    survtime_all = survtime_all.data.cpu().numpy().reshape(-1)
    idx = hazards_dichotomize == 0
    labels = labels.data.cpu().numpy()
    T1 = survtime_all[idx]
    T2 = survtime_all[~idx]
    E1 = labels[idx]
    E2 = labels[~idx]
    results = logrank_test(T1, T2, event_observed_A=E1, event_observed_B=E2)
    pvalue_pred = results.p_value
    return (pvalue_pred)



def CIndex_lifeline(hazards, survtimes, status):
    hazards = hazards.data.cpu().numpy().reshape(-1)
    survtimes = survtimes.data.cpu().numpy().reshape(-1)
    status = status.data.cpu().numpy().astype(bool).reshape(-1)

    return concordance_index_censored(status, survtimes, hazards)[0]
    

def frobenius_norm_loss(a, b):
    loss = torch.sqrt(torch.sum(torch.abs(a - b) ** 2))
    return loss