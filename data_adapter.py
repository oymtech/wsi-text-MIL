from abc import ABC
from dataloader import MILSample, MIL_dataset 
from typing import Dict, Type
from torch.utils.data import Dataset

class Adaptor(ABC):
    def __init__(self, loss_type):
        self.loss_type = loss_type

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
    return cls(loss_type)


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