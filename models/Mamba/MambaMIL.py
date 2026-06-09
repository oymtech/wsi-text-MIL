import torch
import torch.nn as nn

from models.layers.predict import HazardPredict
from models.layers.layer import MambaProcess, AttentionPool

def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

class MambaMIL(nn.Module):
    def __init__(self, config):
        super(MambaMIL, self).__init__()

        self.mamba_process = MambaProcess(config) 

        self.attention_aggregate = AttentionPool(config)

        self.fc = HazardPredict(config['hidden_dims'][0], config['time_bins'])

        self.apply(initialize_weights)
    
    def _preprocess(self, x):
        return x

    def get_aggregated_features(self, x):
        h = self.mamba_process(x) 
        h = self.attention_aggregate(h)  # [B, K, 512] -> [B, 512]
        return h
    
    def forward(self, x, **kwargs):
        x = self._preprocess(x)
        h = self.get_aggregated_features(x)
        return self.fc(h)  

class PatchCaptionMaEarly(MambaMIL):
    def __init__(self, config):
        super(PatchCaptionMaEarly, self).__init__(config)
        self.text_embedding = nn.Linear(config['text_input_dim'], config['text_input_dim'])  # Text embedding layer

    def _preprocess(self, x):
        img, caption = x
        caption = self.text_embedding(caption) 
        x = torch.cat((img, caption), dim=-1)
        return x

class PatchCaptionMaLate(nn.Module):
    def __init__(self, config, text_encoder=None):
        super(PatchCaptionMaLate, self).__init__()
        self.img_embedding = MambaMIL(config)
        self.caption_embedding = MambaMIL(config) 

        self.fc = HazardPredict(config['hidden_dims'][0]*2, config['time_bins'])

        self.text_encoder = text_encoder
        self.text_embedding = nn.Linear(768, config['hidden_dims'][0]*2) if text_encoder is not None else None

    def forward(self, x):
        img, caption = x

        img_features = self.img_embedding.get_aggregated_features(img)
        caption_features = self.caption_embedding.get_aggregated_features(caption)
        Zs = [img_features, caption_features]

        Z = torch.cat(Zs, dim=-1)  # stack along batch dimension

        return Z, self.fc(Z)    
