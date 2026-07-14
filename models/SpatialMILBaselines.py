import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers.predict import HazardPredict


def _as_patch_coords(x):
    if isinstance(x, (list, tuple)):
        patches = x[0].unsqueeze(0) if x[0].dim() == 2 else x[0]
        coords = x[1].unsqueeze(0) if x[1].dim() == 2 else x[1]
        return patches, coords
    patches = x.unsqueeze(0) if x.dim() == 2 else x
    return patches, None


def _normalize_coords(coords):
    coords = coords.float()
    min_xy = coords.amin(dim=1, keepdim=True)
    max_xy = coords.amax(dim=1, keepdim=True)
    return (coords - min_xy) / (max_xy - min_xy).clamp_min(1.0)


def _gated_attention(hidden_dim, attn_dim):
    return nn.ModuleDict(
        {
            "v": nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh()),
            "u": nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid()),
            "w": nn.Linear(attn_dim, 1),
        }
    )


def _apply_gated_attention(attn, h):
    scores = attn["w"](attn["v"](h) * attn["u"](h))
    weights = torch.softmax(scores.transpose(1, 2), dim=-1)
    return torch.bmm(weights, h).squeeze(1), weights.squeeze(1)


def _morton_order(coords, bits=10):
    coords = _normalize_coords(coords) * ((1 << bits) - 1)
    coords = coords.long().clamp(min=0, max=(1 << bits) - 1)
    x = coords[..., 0]
    y = coords[..., 1]
    code = torch.zeros_like(x)
    for bit in range(bits):
        code = code | (((x >> bit) & 1) << (2 * bit + 1))
        code = code | (((y >> bit) & 1) << (2 * bit))
    return code.argsort(dim=1)


class PrioritizedScanBlock(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.scan = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=5, padding=4, groups=dim),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=1),
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, h):
        residual = h
        x = self.norm(h).transpose(1, 2)
        x = self.scan(x)[..., : h.size(1)].transpose(1, 2)
        h = residual + x
        return h + self.ffn(h)


class PSMILSurv(nn.Module):
    """Prioritized scanning MIL adapter using spatial and significance scan orders."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        dropout = config.get("dropout", 0.0)
        layers = config.get("layers", 2)

        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.significance = nn.Sequential(
            nn.Conv1d(hidden_dim, max(1, hidden_dim // 2), kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(max(1, hidden_dim // 2), 1, kernel_size=1),
        )
        self.spatial_blocks = nn.ModuleList([PrioritizedScanBlock(hidden_dim, dropout) for _ in range(layers)])
        self.priority_blocks = nn.ModuleList([PrioritizedScanBlock(hidden_dim, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.attn = _gated_attention(hidden_dim, attn_dim)
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    @staticmethod
    def _gather_order(h, order):
        return torch.gather(h, 1, order.unsqueeze(-1).expand(-1, -1, h.size(-1)))

    def forward(self, x, **kwargs):
        patches, coords = _as_patch_coords(x)
        if coords is None:
            raise ValueError("PSMILSurv requires [patches, coords] input")

        h = self.embed(patches)
        coords = coords.to(patches.device)

        spatial_order = _morton_order(coords)
        h_spatial = self._gather_order(h, spatial_order)
        for block in self.spatial_blocks:
            h_spatial = block(h_spatial)

        scores = self.significance(h.transpose(1, 2)).squeeze(1)
        priority_order = scores.argsort(dim=1, descending=True)
        h_priority = self._gather_order(h, priority_order)
        for block in self.priority_blocks:
            h_priority = block(h_priority)

        h_scan = self.norm(torch.cat([h_spatial, h_priority], dim=1))
        z, _ = _apply_gated_attention(self.attn, h_scan)
        return self.fc(z)


class ACMILSurv(nn.Module):
    """Attention-challenging MIL style multi-branch attention for survival."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        branches = config.get("branches", 4)
        self.drop_rate = config.get("attn_drop_rate", 0.15)

        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.attn = nn.ModuleList([_gated_attention(hidden_dim, attn_dim) for _ in range(branches)])
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * branches, hidden_dim), nn.ReLU())
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def forward(self, x, is_training=True):
        patches, _ = _as_patch_coords(x)
        h = self.embed(patches)

        reps = []
        for attn in self.attn:
            scores = attn["w"](attn["v"](h) * attn["u"](h))
            if is_training and self.drop_rate > 0:
                keep = torch.rand_like(scores) > self.drop_rate
                scores = scores.masked_fill(~keep, -1e4)
            weights = torch.softmax(scores.transpose(1, 2), dim=-1)
            reps.append(torch.bmm(weights, h).squeeze(1))

        z = self.fuse(torch.cat(reps, dim=-1))
        return self.fc(z)


class SAMMILSurv(nn.Module):
    """Spatial-context MIL adapter inspired by SAM-MIL for survival."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.grid_size = config.get("grid_size", 8)
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.coord_embed = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.local_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.group_attn = _gated_attention(hidden_dim, attn_dim)
        self.patch_attn = _gated_attention(hidden_dim, attn_dim)
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU())
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def _group_features(self, h, coords):
        coords = _normalize_coords(coords)
        bins = torch.clamp((coords * self.grid_size).long(), 0, self.grid_size - 1)
        cell_ids = bins[..., 0] * self.grid_size + bins[..., 1]

        grouped = []
        for b in range(h.size(0)):
            unique_ids = torch.unique(cell_ids[b])
            groups = []
            for cid in unique_ids:
                groups.append(h[b, cell_ids[b] == cid].mean(dim=0))
            grouped.append(torch.stack(groups, dim=0))

        max_len = max(g.size(0) for g in grouped)
        out = h.new_zeros(h.size(0), max_len, h.size(-1))
        mask = torch.zeros(h.size(0), max_len, dtype=torch.bool, device=h.device)
        for b, g in enumerate(grouped):
            out[b, : g.size(0)] = g
            mask[b, : g.size(0)] = True
        return out, mask

    def forward(self, x, **kwargs):
        patches, coords = _as_patch_coords(x)
        if coords is None:
            raise ValueError("SAMMILSurv requires [patches, coords] input")

        coords = _normalize_coords(coords.to(patches.device))
        h = self.embed(patches) + self.coord_embed(coords)
        group_h, group_mask = self._group_features(h, coords)

        group_scores = self.group_attn["w"](self.group_attn["v"](group_h) * self.group_attn["u"](group_h))
        group_scores = group_scores.masked_fill(~group_mask.unsqueeze(-1), -1e4)
        group_weights = torch.softmax(group_scores.transpose(1, 2), dim=-1)
        z_group = torch.bmm(group_weights, group_h).squeeze(1)

        z_patch, _ = _apply_gated_attention(self.patch_attn, h)
        z = self.fuse(torch.cat([z_patch, z_group], dim=-1))
        return self.fc(z)


class SMMILeSurv(nn.Module):
    """Superpatch measurable MIL style spatial grouping for survival."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.superpatch_grid = config.get("superpatch_grid", 6)
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.instance_attn = _gated_attention(hidden_dim, attn_dim)
        self.super_attn = _gated_attention(hidden_dim, attn_dim)
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU())
        self.fc = HazardPredict(hidden_dim, config["time_bins"])

    def _superpatches(self, h, coords):
        coords = _normalize_coords(coords)
        bins = torch.clamp((coords * self.superpatch_grid).long(), 0, self.superpatch_grid - 1)
        cell_ids = bins[..., 0] * self.superpatch_grid + bins[..., 1]
        reps = []
        for b in range(h.size(0)):
            cells = []
            for cid in torch.unique(cell_ids[b]):
                cells.append(h[b, cell_ids[b] == cid].mean(dim=0))
            reps.append(torch.stack(cells, dim=0))

        max_len = max(r.size(0) for r in reps)
        out = h.new_zeros(h.size(0), max_len, h.size(-1))
        for b, r in enumerate(reps):
            out[b, : r.size(0)] = r
        return out

    def forward(self, x, **kwargs):
        patches, coords = _as_patch_coords(x)
        if coords is None:
            raise ValueError("SMMILeSurv requires [patches, coords] input")
        h = self.embed(patches)
        super_h = self._superpatches(h, coords.to(patches.device))
        z_inst, _ = _apply_gated_attention(self.instance_attn, h)
        z_super, _ = _apply_gated_attention(self.super_attn, super_h)
        z = self.fuse(torch.cat([z_inst, z_super], dim=-1))
        return self.fc(z)


class MGTransSurv(nn.Module):
    """Multi-scale spatial graph transformer adapter for survival."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = config["hidden_dims"][0]
        attn_dim = config["hidden_dims"][1]
        self.knn_scales = config.get("knn_scales", [4, 8, 16])
        self.embed = nn.Sequential(
            nn.Linear(config["input_dim"], hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.get("dropout", 0.0)),
        )
        self.coord_embed = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.scale_fuse = nn.Sequential(nn.Linear(hidden_dim * (len(self.knn_scales) + 1), hidden_dim), nn.ReLU())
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

    def _knn_mean(self, h, coords, k):
        n = h.size(1)
        k = min(k, n - 1)
        if k <= 0:
            return h
        dist = torch.cdist(coords, coords)
        dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))
        idx = torch.topk(dist, k=k, dim=-1, largest=False).indices
        batch = torch.arange(h.size(0), device=h.device).view(-1, 1, 1)
        neigh = h[batch, idx]
        return neigh.mean(dim=2)

    def forward(self, x, **kwargs):
        patches, coords = _as_patch_coords(x)
        if coords is None:
            raise ValueError("MGTransSurv requires [patches, coords] input")
        coords = _normalize_coords(coords.to(patches.device))
        h = self.embed(patches) + self.coord_embed(coords)
        multi = [h] + [self._knn_mean(h, coords, k) for k in self.knn_scales]
        h = self.scale_fuse(torch.cat(multi, dim=-1))
        h = self.encoder(h)
        z, _ = _apply_gated_attention(self.attn, h)
        return self.fc(z)
