import yaml

from models import ABMIL, DeepAttnMISL, ReportMLP, TransMIL, PatchGCN, WiKG,  PatchCaption, S4MIL, MambaMIL, PatchReport
from models.RRTMIL import RRTMIL 

def load_model_config(model_name):
    path = 'configs/' + model_name + '.yaml'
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
        'MambaMIL': MambaMIL.MambaMIL,
        'MambaMILv2': MambaMIL.MambaMIL,
        'MambaMILv3': MambaMIL.MambaMIL,

        'CaptionABMIL': ABMIL.ABMIL,
        'CaptionMambaMILv2': MambaMIL.MambaMIL,

        'PatchCaptionABEarly': PatchCaption.PatchCaptionABEarly,  
        'PatchCaptionABLate': PatchCaption.PatchCaptionABLate,
        'PatchCaptionMaEarly': PatchCaption.PatchCaptionMaEarly,
        'PatchCaptionMaLate': PatchCaption.PatchCaptionMaLate,
        'PatchCaptionMaLate2': PatchCaption.PatchCaptionMaLate2,
        'PatchCaptionAssist': PatchCaption.PatchCaptionAssist,

        'ReportMLP': ReportMLP.ReportMLP,
        'ReportABMIL': ABMIL.ABMIL, 

        'PatchReport': PatchReport.PatchReport,
        'PatchReportAssist': PatchReport.PatchReportAssist,
        'PatchReportAssist2': PatchReport.PatchReportAssist2,
        'PatchReportAssist3': PatchReport.PatchReportAssist3,


        'CaptionReportAssist': PatchReport.PatchReportAssist3,
    }

    model_class = model_map.get(model_name)

    if model_class is None:
        raise ValueError(f'Invalid model name: {model_name}')
    return model_class
