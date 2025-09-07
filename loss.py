import torch 
import numpy as np

def cox_sur_loss(prediction, T, E):
    """
    calculate cox loss, Pytorch implementation by Huang, https://github.com/huangzhii/SALMON
    :param X: variables
    :param T: Time
    :param E: Status
    :return: neg log of the likelihood
    """

    current_batch_len = len(prediction)
    R_matrix_train = np.zeros([current_batch_len, current_batch_len], dtype=int)
    for i in range(current_batch_len):
        for j in range(current_batch_len):
            R_matrix_train[i, j] = T[j] >= T[i]

    train_R = torch.FloatTensor(R_matrix_train)
    train_R = train_R.to(prediction.device)
    train_ystatus = torch.FloatTensor(E).to(prediction.device)

    theta = prediction.reshape(-1)
    exp_theta = torch.exp(theta)

    loss_nn = - torch.mean((theta - torch.log(torch.sum(exp_theta * train_R, dim=1))) * train_ystatus)

    return loss_nn

def l1_reg_all(model):
    l1_reg = None

    for W in model.parameters():
        if l1_reg is None:
            l1_reg = torch.abs(W).sum()
        else:
            l1_reg = l1_reg + torch.abs(W).sum() # torch.abs(W).sum() is equivalent to W.norm(1)
    return l1_reg

def nll_loss(hazards, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1) # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float() #censorship status, 0 or 1

    S = torch.cumprod(1 - hazards, dim=1) # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    S_padded = torch.cat([torch.ones_like(c), S], 1) #S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    #h[y] = h(1)
    #S[1] = S(1)
    uncensored_loss = -c * (torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    censored_loss = - (1-c) * torch.log(torch.gather(S_padded, 1, Y+1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1-alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss

def ce_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1) # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float() #censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1) # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    #h[y] = h(1)
    #S[1] = S(1)
    S_padded = torch.cat([torch.ones_like(c), S], 1)
    reg = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y)+eps) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    ce_l = - c * torch.log(torch.gather(S, 1, Y).clamp(min=eps)) - (1 - c) * torch.log(1 - torch.gather(S, 1, Y).clamp(min=eps))
    loss = (1-alpha) * ce_l + alpha * reg
    loss = loss.mean()
    return loss

"""
A maximum likelihood estimation function in Survival Analysis, with Incidence Function as its input.
As adopted in DeepHit (Lee et al. AAAI, 2018)
    [*] L = (1 - alpha) * loss_l + alpha * loss_z.
where loss_l is the negative log-likelihood loss, loss_z is an upweighted term for instances 
D_uncensored. In discrete model, T = 0 if t in [0, a_1), T = 1 if t in [a_1, a_2) ...
The larger the alpha, the bigger the importance of event_loss.
If alpha = 0, event loss and censored loss are viewed equally. 
"""
    
def ifmle(incidence_hat, t, e, alpha=0.0, eps=1e-7):
    """
    y: torch.FloatTensor() with shape of [B, 2] for a discrete model, converted by softmax.
    t: torch.LongTensor() with shape of [B, ] or [B, 1]. It's a discrete time label.
    e: torch.FloatTensor() with shape of [B, ] or [B, 1]. 
        e = 1 for uncensored samples (with event), 
        e = 0 for censored samples (without event).
    incidence_hat: torch.FloatTensor() with shape of [B, MAX_T], having been processed by `softmax`.
    """
    batch_size = len(t)
    t = t.view(batch_size, 1) # ground truth bin, 0 [0,a_1), 1 [a_1,a_2),...,k-1 [a_k-1,inf)
    c = 1 - e.view(batch_size, 1).float() # convert it to censorship status, 0 or 1
    CIF_hat = torch.cumsum(incidence_hat, dim=1) # compute cumulative incidence function (CIF)
    uncensored_loss = -(1 - c) * torch.log(torch.gather(incidence_hat, 1, t).clamp(min=eps))
    censored_loss = - c * torch.log((1 - torch.gather(CIF_hat, 1, t)).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1.0 - alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss

def cdf_loss(pred_dist, target_dist, p=1, normalize_dist=True, ret_raw=False):
    """
    See proof in Ramdas, Garcia, Cuturi. 
      "On Wasserstein Two Sample Testing and Related Families of Nonparametric Tests". arXiv:1509.02237, 2015.
    """
    assert pred_dist.shape == target_dist.shape, "Two input shapes do not match."
    if normalize_dist:
        pred_dist = pred_dist / (torch.sum(pred_dist, dim=-1, keepdim=True) + 1e-14)
        target_dist = target_dist / (torch.sum(target_dist, dim=-1, keepdim=True) + 1e-14)

    # make cdf with cumsum
    cdf_pred_dist = torch.cumsum(pred_dist, dim=-1)
    cdf_target_dist = torch.cumsum(target_dist, dim=-1)

    if p == 1:
        cdf_distance = torch.sum(torch.abs((cdf_pred_dist - cdf_target_dist)), dim=-1)
    elif p == 2:
        if not ret_raw:
            cdf_distance = torch.sqrt(torch.sum(torch.pow((cdf_pred_dist - cdf_target_dist), 2), dim=-1))
        else:
            cdf_distance = torch.sum(torch.pow((cdf_pred_dist - cdf_target_dist), 2), dim=-1)
    else:
        if not ret_raw:
            cdf_distance = torch.pow(torch.sum(torch.pow(torch.abs(cdf_pred_dist - cdf_target_dist), p), dim=-1), 1 / p)
        else:
            cdf_distance = torch.sum(torch.pow(torch.abs(cdf_pred_dist - cdf_target_dist), p), dim=-1)

    return cdf_distance

def convert_survival_label(t, e, n_bins):
    t, e = t.view(-1, 1), e.view(-1, 1)
    bsz = t.shape[0]
    t_vector = torch.full(
        (bsz, n_bins), 0,
        device=t.device, dtype=t.dtype
    ).scatter_(1, t, 1)
    
    for i in range(bsz):
        loc = t[i, 0] + 1
        if loc < n_bins:
            t_vector[i, loc:] = t_vector[i, loc:] + (1 - e[i, 0])

    return t_vector


def sur_emd(y_hat, t, e, cur_logit_scale=10.0):
    """
    y_hat: torch.FloatTensor() with shape of [B, MAX_T], converted by softmax.
    t: torch.LongTensor() with shape of [B, ] or [B, 1]. It's a discrete time label.
    e: torch.FloatTensor() with shape of [B, ] or [B, 1]. 
        e = 1 for uncensored samples (with event), 
        e = 0 for censored samples (without event).
    cur_logit_scale: should be the value after applying self.logit_scale.exp().
    """
    bsz, n_bins = y_hat.shape[0], y_hat.shape[-1]
    
    if isinstance(cur_logit_scale, torch.Tensor):
        _logit_scale = cur_logit_scale.detach()
    else:
        _logit_scale = cur_logit_scale

    t = t.view(-1, 1).long()
    e = e.view(-1, 1).long()
    # convert time-to-event label
    target = convert_survival_label(t, e, n_bins) # [bsz, n_bins]
    target_dist = torch.softmax((2 * target - 1) * _logit_scale, dim=-1)

    # convert the predicted y_hat
    pred = (1 - e) * ((1 - target) * y_hat + target * _logit_scale) + e * y_hat
    pred_dist = torch.softmax(pred, dim=-1) # [bsz, n_bins]

    # [bsz, n_bins] <==> [bsz, n_bins]
    loss = cdf_loss(
        pred_dist, target_dist, 
        p=2, 
        normalize_dist=False, 
        ret_raw=True
    ) # [bsz, ]

    loss = loss.mean()

    return loss


