import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers.predict import HazardPredict


class LinearAttentionBlock(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(x.size(0), x.size(1), self.heads, self.head_dim).transpose(1, 2)
        k = k.view(x.size(0), x.size(1), self.heads, self.head_dim).transpose(1, 2)
        v = v.view(x.size(0), x.size(1), self.heads, self.head_dim).transpose(1, 2)

        q = F.relu(q) + 1e-6
        k = F.relu(k) + 1e-6
        kv = torch.matmul(k.transpose(-2, -1), v)
        normalizer = torch.matmul(q, k.sum(dim=-2).unsqueeze(-1)).clamp_min(1e-6)
        out = torch.matmul(q, kv) / normalizer
        out = out.transpose(1, 2).contiguous().view(x.size(0), x.size(1), -1)
        x = residual + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class LinMILSurv(nn.Module):
    """Lin-MIL style linear attention aggregator adapted for survival hazards."""

    def __init__(self, config):
        super().__init__()
        dim = config.get("latent_dim", config["hidden_dims"][0])
        depth = config.get("transformer_depth", config.get("layers", 4))
        heads = config.get("heads", 8)
        dropout = config.get("dropout", 0.0)
        self.pooling = config.get("pooling", "cls")
        self.proj = nn.Linear(config["input_dim"], dim)
        self.drop = nn.Dropout(config.get("emb_dropout", dropout))
        if self.pooling == "cls":
            self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.blocks = nn.ModuleList(
            [LinearAttentionBlock(dim, heads=heads, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = HazardPredict(dim, config["time_bins"])

    def forward(self, x, **kwargs):
        h = self.drop(self.proj(x.float()))
        if self.pooling == "cls":
            cls = self.cls_token.expand(h.size(0), -1, -1)
            h = torch.cat([cls, h], dim=1)
        for block in self.blocks:
            h = block(h)
        if self.pooling == "mean":
            z = h.mean(dim=1)
        else:
            z = h[:, 0]
        return self.head(self.norm(z))


class MoMILSurv(nn.Module):
    """Multi-order sequence aggregation inspired by MoMIL, without spatial inputs."""

    def __init__(self, config):
        super().__init__()
        dim = config.get("latent_dim", config["hidden_dims"][0])
        layers = config.get("layers", 2)
        dropout = config.get("dropout", 0.0)
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=config.get("heads", 8),
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.forward_encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.reverse_encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.grid_encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.Sequential(nn.Linear(dim, dim // 4), nn.Tanh(), nn.Linear(dim // 4, 1))
        self.head = HazardPredict(dim, config["time_bins"])

    @staticmethod
    def _grid_permute(h):
        b, n, d = h.shape
        side = math.ceil(math.sqrt(n))
        target = side * side
        if target > n:
            h = torch.cat([h, h[:, : target - n]], dim=1)
        idx = torch.arange(target, device=h.device).view(side, side).t().reshape(-1)
        return h[:, idx]

    def forward(self, x, **kwargs):
        h0 = self.embed(x.float())
        h_forward = self.forward_encoder(h0)
        h_reverse = torch.flip(self.reverse_encoder(torch.flip(h0, dims=[1])), dims=[1])
        h_grid = self.grid_encoder(self._grid_permute(h0))
        h = torch.cat([h_forward, h_reverse, h_grid[:, : h0.size(1)]], dim=1)
        h = self.norm(h)
        attn = torch.softmax(self.attention(h).transpose(1, 2), dim=-1)
        z = torch.bmm(attn, h).squeeze(1)
        return self.head(z)


class PTCMILSurv(nn.Module):
    """Prompt-token clustering MIL aggregator adapted from PTCMIL for survival."""

    def __init__(self, config):
        super().__init__()
        dim = config.get("latent_dim", config["hidden_dims"][0])
        self.cluster_number = config.get("cluster_number", 5)
        self.merge_token = config.get("merge_token", True)
        self.momentum = config.get("momentum", 0.1)
        self.moving_pmt = config.get("moving_pmt", True)
        dropout = config.get("dropout", 0.0)

        self.embed = nn.Sequential(nn.Linear(config["input_dim"], dim), nn.ReLU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.prompt_tokens = nn.Parameter(torch.randn(1, self.cluster_number, dim))
        self.global_block = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=self.cluster_number,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.local_block = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=max(1, min(8, self.cluster_number)),
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(dim)
        self.head = HazardPredict(dim, config["time_bins"])
        self._cached_prompts = None

    def _cluster_merge(self, h, assignments):
        merged = []
        for k in range(self.cluster_number):
            mask = assignments == k
            if mask.any():
                merged.append(h[:, mask].mean(dim=1))
            else:
                merged.append(h.mean(dim=1))
        return torch.stack(merged, dim=1)

    def forward(self, x, **kwargs):
        h = self.embed(x.float())
        b = h.size(0)
        prompts = self.prompt_tokens.expand(b, -1, -1)
        if self.training and self._cached_prompts is not None:
            prompts = self._cached_prompts.to(h.device).expand(b, -1, -1)

        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, prompts, h], dim=1)
        tokens = self.global_block(tokens)
        new_prompts = F.normalize(tokens[:, 1 : 1 + self.cluster_number], dim=-1)
        patch_tokens = tokens[:, 1 + self.cluster_number :]

        sim = torch.matmul(F.normalize(patch_tokens, dim=-1), new_prompts.transpose(1, 2))
        assignments = sim.argmax(dim=-1)
        local_tokens = []
        for batch_idx in range(b):
            local_tokens.append(self._cluster_merge(patch_tokens[batch_idx : batch_idx + 1], assignments[batch_idx]))
        merged = torch.cat(local_tokens, dim=0)
        merged = self.local_block(torch.cat([cls, merged], dim=1))

        if self.training and self.moving_pmt:
            with torch.no_grad():
                mean_prompt = new_prompts.mean(dim=0, keepdim=True).detach()
                if self._cached_prompts is None:
                    self._cached_prompts = mean_prompt
                else:
                    self._cached_prompts = (1 - self.momentum) * self._cached_prompts + self.momentum * mean_prompt

        z = self.norm(torch.cat([tokens[:, :1], merged[:, 1:]], dim=1)).mean(dim=1)
        return self.head(z)


class ASCrossAttention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x):
        return x.view(x.size(0), x.size(1), self.heads, self.head_dim).transpose(1, 2)

    def forward(self, q, k, v, return_logits=False):
        q = self._split(self.q_proj(q))
        k = self._split(self.k_proj(k))
        v = self._split(self.v_proj(v))
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(q.size(0), -1, self.heads * self.head_dim)
        out = self.norm(self.dropout(self.out_proj(out)))
        if return_logits:
            return out, logits
        return out


class ASMILSurv(nn.Module):
    """Attention-stabilized multi-branch MIL adapted from ASMIL/ACMIL."""

    def __init__(self, config):
        super().__init__()
        dim = config.get("latent_dim", config["hidden_dims"][0])
        heads = config.get("heads", 8)
        dropout = config.get("dropout", 0.1)
        self.n_token = config.get("n_token", 4)
        self.n_drop = config.get("n_drop", 0)

        self.embed = nn.Sequential(nn.Linear(config["input_dim"], dim), nn.ReLU(), nn.Dropout(dropout))
        self.query = nn.Parameter(torch.zeros(1, self.n_token, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.query, std=1e-6)
        nn.init.normal_(self.cls, std=1e-6)
        self.sub_attention = nn.ModuleList([ASCrossAttention(dim, heads=heads, dropout=dropout) for _ in range(self.n_token)])
        self.bag_attention = ASCrossAttention(dim, heads=heads, dropout=dropout)
        self.norm = nn.LayerNorm(dim)
        self.head = HazardPredict(dim, config["time_bins"])

    def forward(self, x, **kwargs):
        h = self.embed(x.float())
        q = self.query.expand(h.size(0), -1, -1)
        kept_features = []
        dropped = set()
        if self.training and self.n_drop > 0:
            n_drop = min(self.n_drop, self.n_token - 1)
            dropped = set(torch.randperm(self.n_token, device=h.device)[:n_drop].tolist())

        for idx, attn in enumerate(self.sub_attention):
            feat_i = attn(q[:, idx : idx + 1], h, h)
            if idx not in dropped:
                kept_features.append(feat_i)

        token_features = torch.cat(kept_features, dim=1)
        cls = self.cls.expand(h.size(0), -1, -1)
        bag_feature = self.bag_attention(cls, token_features, token_features).squeeze(1)
        return self.head(self.norm(bag_feature))


def make_ptcmil_args(config):
    return SimpleNamespace(
        input_dim=config["input_dim"],
        emb_dim=config.get("latent_dim", config["hidden_dims"][0]),
        cluster_number=config.get("cluster_number", 5),
        n_layers=config.get("layers", 2),
        merge_token=config.get("merge_token", True),
        moving_pmt=config.get("moving_pmt", True),
        momentum=config.get("momentum", 0.1),
    )
