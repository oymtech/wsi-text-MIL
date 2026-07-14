import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers.predict import HazardPredict


class _PatchMILBase(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], config["hidden_dims"][0]),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.fc = HazardPredict(config["hidden_dims"][0], config["time_bins"])

    def _embed(self, x):
        return self.embed(x)


class MeanMIL(_PatchMILBase):
    """Mean pooling MIL baseline for patch feature bags."""

    def forward(self, x, **kwargs):
        h = self._embed(x)
        z = h.mean(dim=1)
        return self.fc(z)


class MaxMIL(_PatchMILBase):
    """Max pooling MIL baseline for patch feature bags."""

    def forward(self, x, **kwargs):
        h = self._embed(x)
        z = h.max(dim=1).values
        return self.fc(z)


class GatedABMIL(_PatchMILBase):
    """Gated attention MIL from Ilse et al. adapted to discrete survival."""

    def __init__(self, config):
        super().__init__(config)
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.attention_v = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid())
        self.attention_w = nn.Linear(attn_dim, 1)

    def forward(self, x, **kwargs):
        h = self._embed(x)
        a = self.attention_w(self.attention_v(h) * self.attention_u(h))
        a = torch.softmax(a.transpose(1, 2), dim=-1)
        z = torch.bmm(a, h).squeeze(1)
        return self.fc(z)


class DSMILSurv(nn.Module):
    """Dual-stream MIL aggregator adapted from DSMIL for survival hazards."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.instance_classifier = nn.Linear(hidden_dim, config["time_bins"])
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.bag_classifier = HazardPredict(hidden_dim, config["time_bins"])

    def forward(self, x, **kwargs):
        h = self.embed(x)

        inst_hazards = torch.sigmoid(self.instance_classifier(h))
        inst_risk = inst_hazards.mean(dim=-1)
        critical_idx = inst_risk.argmax(dim=1)

        batch_idx = torch.arange(h.size(0), device=h.device)
        critical = h[batch_idx, critical_idx].unsqueeze(1)

        q = self.query(critical)
        v = self.value(h)
        attn = torch.softmax(torch.sum(q * v, dim=-1, keepdim=True), dim=1)
        bag_repr = torch.sum(attn * h, dim=1)

        bag_hazards = self.bag_classifier(bag_repr)
        critical_hazards = inst_hazards[batch_idx, critical_idx]
        return 0.5 * (bag_hazards + critical_hazards)
