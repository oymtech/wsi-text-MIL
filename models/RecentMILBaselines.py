import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers.predict import HazardPredict


def _ensure_batched(x):
    return x.unsqueeze(0) if x.dim() == 2 else x


def _gated_attention(hidden_dim, attn_dim):
    return nn.ModuleDict(
        {
            "v": nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh()),
            "u": nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid()),
            "w": nn.Linear(attn_dim, 1),
        }
    )


def _attn_pool(attn, h):
    scores = attn["w"](attn["v"](h) * attn["u"](h))
    weights = torch.softmax(scores.transpose(1, 2), dim=-1)
    return torch.bmm(weights, h).squeeze(1), weights.squeeze(1)


class MAMMOTHSurv(nn.Module):
    """MAMMOTH-style parameter-efficient mixture-of-mini-experts for survival."""

    def __init__(self, config):
        super().__init__()
        input_dim = config["input_dim"]
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.num_experts = config.get("num_experts", 4)
        rank = config.get("expert_rank", 16)

        self.base = nn.Linear(input_dim, hidden_dim)
        self.router = nn.Linear(input_dim, self.num_experts)
        self.expert_a = nn.Parameter(torch.randn(self.num_experts, input_dim, rank) * 0.02)
        self.expert_b = nn.Parameter(torch.randn(self.num_experts, rank, hidden_dim) * 0.02)
        self.dropout = nn.Dropout(config.get("dropout", 0.0))
        self.attn = _gated_attention(hidden_dim, attn_dim)
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def forward(self, x, **kwargs):
        x = _ensure_batched(x)
        base = self.base(x)
        route = torch.softmax(self.router(x), dim=-1)
        expert_out = torch.einsum("bni,eir,erh->bneh", x, self.expert_a, self.expert_b)
        h = base + torch.sum(route.unsqueeze(-1) * expert_out, dim=2)
        h = self.dropout(F.relu(h))
        z, _ = _attn_pool(self.attn, h)
        return self.fc(z)


class ProtoMILSurv(nn.Module):
    """Prototype-based interpretable MIL adapter for survival."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.num_prototypes = config.get("num_prototypes", 16)
        self.tau = config.get("proto_tau", 0.2)
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.prototypes = nn.Parameter(torch.randn(self.num_prototypes, hidden_dim) * 0.02)
        self.attn = _gated_attention(hidden_dim * 2, attn_dim)
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU())
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def forward(self, x, **kwargs):
        x = _ensure_batched(x)
        h = self.embed(x)
        h_norm = F.normalize(h, dim=-1)
        p_norm = F.normalize(self.prototypes, dim=-1)
        assign = torch.softmax((h_norm @ p_norm.t()) / self.tau, dim=-1)
        proto_memory = assign @ self.prototypes
        hp = torch.cat([h, proto_memory], dim=-1)
        z, _ = _attn_pool(self.attn, hp)
        return self.fc(self.fuse(z))


class MHIMSurv(nn.Module):
    """Masked hard-instance mining MIL adapter for survival."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.mask_ratio = config.get("mask_ratio", 0.25)
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.attn = _gated_attention(hidden_dim, attn_dim)
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def forward(self, x, is_training=True):
        x = _ensure_batched(x)
        h = self.embed(x)
        scores = self.attn["w"](self.attn["v"](h) * self.attn["u"](h)).squeeze(-1)
        if is_training and self.mask_ratio > 0 and h.size(1) > 4:
            k = max(1, int(h.size(1) * self.mask_ratio))
            hard_idx = torch.topk(scores.detach(), k=k, dim=1).indices
            mask = torch.ones_like(scores, dtype=torch.bool)
            mask.scatter_(1, hard_idx, False)
            scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores.unsqueeze(1), dim=-1)
        z = torch.bmm(weights, h).squeeze(1)
        return self.fc(z)


class CAMILSurv(nn.Module):
    """Channel-attention MIL adapter with local multi-scale channel mixing."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.channel_fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.Sigmoid(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=config.get("n_heads", 4),
            dim_feedforward=hidden_dim * 2,
            dropout=config.get("dropout", 0.0),
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.get("num_layers", 1))
        self.attn = _gated_attention(hidden_dim, attn_dim)
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def forward(self, x, **kwargs):
        x = _ensure_batched(x)
        h = self.embed(x)
        avg = h.mean(dim=1)
        mx = h.max(dim=1).values
        channel = self.channel_fc(torch.cat([avg, mx], dim=-1)).unsqueeze(1)
        h = self.encoder(h * channel)
        z, _ = _attn_pool(self.attn, h)
        return self.fc(z)


class ClusterSparseMILSurv(nn.Module):
    """Cluster-level sparse MIL adapter for redundant WSI bags."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.num_clusters = config.get("num_clusters", 16)
        self.top_clusters = config.get("top_clusters", 8)
        self.tau = config.get("cluster_tau", 0.2)
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.clusters = nn.Parameter(torch.randn(self.num_clusters, hidden_dim) * 0.02)
        self.attn = _gated_attention(hidden_dim, attn_dim)
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def forward(self, x, **kwargs):
        x = _ensure_batched(x)
        h = self.embed(x)
        sim = F.normalize(h, dim=-1) @ F.normalize(self.clusters, dim=-1).t()
        assign = torch.softmax(sim / self.tau, dim=-1)
        cluster_mass = assign.mean(dim=1)
        k = min(self.top_clusters, self.num_clusters)
        keep = torch.topk(cluster_mass, k=k, dim=1).indices
        mask = torch.zeros_like(cluster_mass, dtype=torch.bool)
        mask.scatter_(1, keep, True)
        patch_keep = torch.gather(mask, 1, assign.argmax(dim=-1))
        scores = self.attn["w"](self.attn["v"](h) * self.attn["u"](h)).squeeze(-1)
        scores = scores.masked_fill(~patch_keep, -1e4)
        weights = torch.softmax(scores.unsqueeze(1), dim=-1)
        z = torch.bmm(weights, h).squeeze(1)
        return self.fc(z)


class NNMILSurv(nn.Module):
    """Nearest-neighbor prototype MIL adapter for robust slide-level prediction."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        self.num_neighbors = config.get("num_neighbors", 16)
        self.num_prototypes = config.get("num_prototypes", 32)
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.prototypes = nn.Parameter(torch.randn(self.num_prototypes, hidden_dim) * 0.02)
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU())
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def forward(self, x, **kwargs):
        x = _ensure_batched(x)
        h = self.embed(x)
        sim = F.normalize(h, dim=-1) @ F.normalize(self.prototypes, dim=-1).t()
        best_patch = torch.topk(sim.max(dim=-1).values, k=min(self.num_neighbors, h.size(1)), dim=1).indices
        batch = torch.arange(h.size(0), device=h.device).view(-1, 1)
        nn_patch = h[batch, best_patch].mean(dim=1)
        proto_weights = torch.softmax(sim.amax(dim=1), dim=-1)
        proto_repr = proto_weights @ self.prototypes
        return self.fc(self.fuse(torch.cat([nn_patch, proto_repr], dim=-1)))
