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

import torch.nn.functional as F
import math

def queue_contrastive_loss(info, model, config):
    """
    支持 batch_size = 1 的 z_pc-report 对比学习。

    当前 batch 是正样本；
    queue 里的历史样本是负样本。
    """

    z = info["z_sem"]
    r = info["report_emb"]

    z = F.normalize(z, dim=-1)
    r = F.normalize(r, dim=-1)

    queue_len = int(model.queue_len.item())
    min_len = config['proto_queue_min_len']

    # queue 还没积累足够负样本时，不启用 contrastive loss
    if queue_len < min_len:
        return z.new_tensor(0.0)

    z_neg = model.z_queue[:queue_len].detach()
    r_neg = model.r_queue[:queue_len].detach()

    logit_scale = model.logit_scale.exp().clamp(max=100)

    # ---------------------------------------------------
    # z -> report
    # keys = 当前 report 正样本 + queue report 负样本
    # ---------------------------------------------------
    r_keys = torch.cat([r, r_neg], dim=0)  # [B + Q, D]
    logits_zr = logit_scale * (z @ r_keys.t())  # [B, B + Q]

    labels = torch.arange(z.shape[0], device=z.device)

    loss_zr = F.cross_entropy(logits_zr, labels)

    # ---------------------------------------------------
    # report -> z
    # keys = 当前 z 正样本 + queue z 负样本
    # ---------------------------------------------------
    z_keys = torch.cat([z, z_neg], dim=0)
    logits_rz = logit_scale * (r @ z_keys.t())

    loss_rz = F.cross_entropy(logits_rz, labels)

    loss = 0.5 * (loss_zr + loss_rz)

    return loss
def soft_queue_contrastive_loss(info, model, config):
    """
    Soft contrastive loss for batch_size=1.

    当前样本是强正样本；
    queue 中 report 相似的样本是弱正样本；
    report 不相似的样本才是负样本。
    """

    eps = 1e-8

    z = info["z_sem"]          # [B, D]
    r = info["report_emb"].squeeze(1)     # [B, D]

    z = F.normalize(z, dim=-1)
    r = F.normalize(r, dim=-1)

    queue_len = int(model.queue_len.item())
    min_len = config["proto_queue_min_len"]

    if queue_len < min_len:
        return z.new_tensor(0.0)

    z_neg = model.z_queue[:queue_len].detach()  # [Q, D]
    r_neg = model.r_queue[:queue_len].detach()  # [Q, D]

    logit_scale = model.logit_scale.exp().clamp(max=100)

    soft_tau = config["soft_contrast_tau"]
    pos_weight = config["soft_pos_weight"]
    sim_threshold = config["soft_sim_threshold"]

    # ---------------------------------------------------
    # 1. 根据 report-report 相似度构造 soft target
    # ---------------------------------------------------
    with torch.no_grad():
        # 当前 report 和 queue reports 的相似度
        # [B, Q]
        rr_sim = r @ r_neg.t()

        # 只保留相似度较高的 queue 样本作为弱正样本
        rr_sim = torch.where(
            rr_sim > sim_threshold,
            rr_sim,
            torch.full_like(rr_sim, -1e4)
        )

        weak_pos = torch.softmax(rr_sim / soft_tau, dim=-1)  # [B, Q]

        # 如果没有任何相似样本，softmax 可能退化，这里做保护
        valid = (rr_sim > -1e3).float()
        has_weak_pos = valid.sum(dim=-1, keepdim=True) > 0

        weak_pos = torch.where(
            has_weak_pos,
            weak_pos,
            torch.zeros_like(weak_pos)
        )

        # target: [current positive, queue weak positives]
        # 第一个位置是当前病例自己的 report，权重最大
        target_zr = torch.cat(
            [
                torch.ones(z.size(0), 1, device=z.device) * pos_weight,
                weak_pos * (1.0 - pos_weight)
            ],
            dim=1
        )

        # 归一化，防止数值问题
        target_zr = target_zr / (target_zr.sum(dim=1, keepdim=True) + eps)

    # ---------------------------------------------------
    # 2. z -> report soft contrastive
    # ---------------------------------------------------
    r_keys = torch.cat([r, r_neg], dim=0)  # [B + Q, D]
    logits_zr = logit_scale * (z @ r_keys.t())  # [B, B + Q]

    log_prob_zr = F.log_softmax(logits_zr, dim=-1)
    loss_zr = -(target_zr * log_prob_zr).sum(dim=-1).mean()

    # ---------------------------------------------------
    # 3. report -> z soft contrastive
    #    用同样的 report 相似性决定哪些 z_queue 是弱正样本
    # ---------------------------------------------------
    with torch.no_grad():
        target_rz = target_zr.clone()

    z_keys = torch.cat([z, z_neg], dim=0)
    logits_rz = logit_scale * (r @ z_keys.t())

    log_prob_rz = F.log_softmax(logits_rz, dim=-1)
    loss_rz = -(target_rz * log_prob_rz).sum(dim=-1).mean()

    loss = 0.5 * (loss_zr + loss_rz)

    return loss
def report_proto_loss(info, model, config):
    """
    Report-derived prototype semantic regularization.

    Required in info:
        q_z: [B, K], patch-caption prototype assignment
        q_r: [B, K], report prototype assignment

    Optional in info:
        z_sem:      [B, D], patch-caption semantic feature
        report_emb: [B, D], report semantic feature
    """

    eps = 1e-8

    # ✅ 修复：从 config 读取原型相关参数（符合配置管理规范）
    proto_weight = config.get('proto_weight', 0.05)
    div_weight = config.get('proto_div_weight', 0.01)
    contrast_weight = config.get('proto_contrast_weight', 0.0)
    use_confidence = config.get('proto_confidence', True)

    q_z = info["q_z"]
    q_r = info["q_r"]

    # ---------------------------------------------------
    # 1. Prototype assignment alignment
    #    让 patch-caption 的 prototype 分布接近 report 的 prototype 分布
    # ---------------------------------------------------
    loss_proto_each = F.kl_div(
        torch.log(q_z + eps),
        q_r.detach(),
        reduction='none'
    ).sum(dim=-1)  # [B]

    if use_confidence:
        # report prototype 分布越尖锐，说明 report 语义越明确
        # confidence 越高
        K = q_r.shape[-1]
        entropy = -(q_r * torch.log(q_r + eps)).sum(dim=-1)  # [B]
        confidence = 1.0 - entropy / math.log(K)
        confidence = confidence.detach()

        loss_proto = (confidence * loss_proto_each).mean()
    else:
        loss_proto = loss_proto_each.mean()

    loss = proto_weight * loss_proto

    loss_dict = {
        "loss_proto": loss_proto.detach().item()
    }

    # ---------------------------------------------------
    # 2. Prototype diversity loss
    #    防止所有 prototype 坍缩成同一个向量
    # ---------------------------------------------------
    if div_weight > 0 and hasattr(model, "report_prototypes"):
        proto = F.normalize(model.report_prototypes, dim=-1)  # [K, D]
        sim = proto @ proto.t()  # [K, K]

        eye = torch.eye(sim.size(0), device=sim.device)
        loss_div = ((sim - eye) ** 2).mean()

        loss = loss + div_weight * loss_div
        loss_dict["loss_div"] = loss_div.detach().item()

    # ---------------------------------------------------
    # 3. Optional contrastive loss
    #    batch size > 1 时才有意义
    # ---------------------------------------------------
    if (
        contrast_weight > 0
        and "z_sem" in info
        and "report_emb" in info
        and hasattr(model, "z_queue")
        and hasattr(model, "r_queue")
    ):
        # loss_contrast = queue_contrastive_loss(info, model, config)
        loss_contrast = soft_queue_contrastive_loss(info, model, config)

        loss = loss + contrast_weight * loss_contrast
        loss_dict["loss_contrast"] = loss_contrast.detach().item()

    return loss, loss_dict