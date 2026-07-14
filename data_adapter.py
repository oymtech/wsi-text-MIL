from abc import ABC
from dataloader import MILSample, MIL_dataset 
from typing import Dict, Type
from torch.utils.data import Dataset
import torch

class Adaptor(ABC):
    def __init__(self, loss_type, cfg=None):
        self.loss_type = loss_type
        self.cfg = cfg or {}

    def time_label(self, sample: MILSample):
        return sample.time, sample.time_bin, sample.status

    def __call__(self, sample: MILSample):
        return sample

ADAPTOR_REGISTRY: Dict[str, Type[Adaptor]] = {}
def register(name: str):
    def _decorator(cls: Type[Adaptor]):
        ADAPTOR_REGISTRY[name] = cls
        return cls
    return _decorator

@register("patch")
class PatchMILAdaptor(Adaptor):
    def __call__(self, s: MILSample):
        return s.img, self.time_label(s)     # x, y_time, y_event

@register("patch_graph")
class PatchGraphMILAdaptor(Adaptor):
    def __init__(self, loss_type, cfg=None):
        super().__init__(loss_type, cfg)
        data_cfg = (cfg or {}).get("data", {})
        self.spatial_k = int(data_cfg.get("spatial_k", 8))

    def __call__(self, s: MILSample):
        coords = s.coords.float()
        num_nodes = coords.shape[0]

        if num_nodes <= 1:
            edge_index = torch.zeros((2, 1), dtype=torch.long)
            return [s.img, edge_index], self.time_label(s)

        k = min(self.spatial_k, num_nodes - 1)
        dist = torch.cdist(coords, coords)
        dist.fill_diagonal_(float("inf"))
        nearest = torch.topk(dist, k=k, dim=1, largest=False).indices

        src = torch.arange(num_nodes, dtype=torch.long).view(-1, 1).expand(-1, k).reshape(-1)
        dst = nearest.reshape(-1).to(torch.long)

        edge_index = torch.cat(
            [
                torch.stack([src, dst], dim=0),
                torch.stack([dst, src], dim=0),
            ],
            dim=1,
        )
        edge_index = torch.unique(edge_index, dim=1)

        return [s.img, edge_index], self.time_label(s)

@register("patch_coords")
class PatchCoordMILAdaptor(Adaptor):
    def __call__(self, s: MILSample):
        return [s.img, s.coords], self.time_label(s)

@register("report")
class ReportMILAdaptor(Adaptor):
    def __call__(self, s: MILSample):
        return s.report, self.time_label(s)  # x, y_time, y_event

@register("text")
class CaptionMILAdaptor(Adaptor):
    def __call__(self, s: MILSample):
        return s.caption, self.time_label(s)  # x, y_time, y_event

@register("patch_text")
class PatchCaptionMILAdaptor(Adaptor):
    def __call__(self, s: MILSample):
        return [s.img, s.caption], self.time_label(s)  # x_patch, x_text, y_time, y_event

@register("patch_report")
class PatchReportMILAdaptor(Adaptor):
    def __call__(self, s: MILSample):
        return [s.img, s.report], self.time_label(s)  # x_patch, x_text, y_time, y_event

@register("text_report")
class CaptionReportMILAdaptor(Adaptor):
    def __call__(self, s: MILSample):
        return [s.caption, s.report], self.time_label(s)

@register("patch_text_report")
class PatchCaptionReportMILAdaptor(Adaptor):
    def __call__(self, s: MILSample):
        return [s.img, s.caption, s.report], self.time_label(s)

def build_adaptor(cfg: dict):
    name = cfg["data"]["adaptor"]
    cls = ADAPTOR_REGISTRY[name]
    loss_type = cfg['model']['loss']
    return cls(loss_type, cfg)


class DatasetWithAdaptor(Dataset):
    """把任何 MIL_dataset + Adaptor 再包一层"""
    def __init__(self, mil_ds: MIL_dataset, adaptor: Adaptor):
        self.ds = mil_ds
        self.adaptor = adaptor

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]          # -> MILSample
        return self.adaptor(sample)    # -> 下游真正需要的格式
