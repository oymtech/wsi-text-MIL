import yaml

from models import DeepAttnMISL, ReportMLP, TransMIL, PatchGCN, WiKG,  PatchCaption, S4MIL, PatchReport, PatchMILBaselines, ExternalMILBaselines
from models.ABMIL import ABMIL
from models.Mamba import MambaMIL
from models.RRTMIL import RRTMIL 

def load_model_config(cancer, model_name):
    path = './configs/'+ cancer + "/"+model_name + '.yaml'
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def get_model_class(model_name):
    model_map = {
        'ABMIL': ABMIL.ABMIL,
        'DeepAttnMISL': DeepAttnMISL.DeepAttnMISL,
        'TransMIL': TransMIL.TransMIL,
        'PatchGCN': PatchGCN.PatchGCN_Surv,
        'RRTMIL': RRTMIL.RRT,
        'WiKG': WiKG.WiKG,
        'S4MIL': S4MIL.S4Model,  
        'MeanMIL': PatchMILBaselines.MeanMIL,
        'MaxMIL': PatchMILBaselines.MaxMIL,
        'GatedABMIL': PatchMILBaselines.GatedABMIL,
        'DSMILSurv': PatchMILBaselines.DSMILSurv,
        'LinMILSurv': ExternalMILBaselines.LinMILSurv,
        'MoMILSurv': ExternalMILBaselines.MoMILSurv,
        'PTCMILSurv': ExternalMILBaselines.PTCMILSurv,
        'ASMILSurv': ExternalMILBaselines.ASMILSurv,

        'MambaMILv2': MambaMIL.MambaMIL,

        'CaptionABMIL': ABMIL.ABMIL,
        'CaptionMambaMILv2': MambaMIL.MambaMIL,

        'ReportMLP': ReportMLP.ReportMLP,

        'PatchCaption': PatchCaption.PatchCaptionGuided,
        'PatchCaptionGuided': PatchCaption.PatchCaptionGuided,
        'PatchCaptionProtoSurv': PatchCaption.PatchCaptionProtoSurv,
    }

    model_class = model_map.get(model_name)

    if model_class is None:
        raise ValueError(f'Invalid model name: {model_name}')
    return model_class
