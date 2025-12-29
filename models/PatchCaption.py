import torch
import torch.nn as nn

from .Mamba.MambaMIL import MambaMIL
from .layers.layer import MambaProcess, AttentionPool
from .layers.predict import HazardPredict
from .layers.attention import GateCrossV2

class PatchCaptionMaLate2(nn.Module):
    def __init__(self, config):
        super(PatchCaptionMaLate2, self).__init__()
        self.img_embedding = MambaProcess(config)
        self.caption_embedding = MambaProcess(config) 

        self.aggregate = AttentionPool(config)
        self.aggregate2 = AttentionPool(config)
        
        self.fc = HazardPredict(config['hidden_dims'][0]*2, config['time_bins'])

        self.drop = nn.Dropout(0.3)

        self.pair_attn = GateCrossV2(config['hidden_dims'][0])

    def forward(self, x, **kwargs):
        img, caption = x

        img_features = self.img_embedding(img)
        caption_features = self.caption_embedding(caption)

        out = self.pair_attn(img_features, caption_features)  

        img_aggregated = self.aggregate(img_features)
        caption_aggregated = self.aggregate2(out)

        Z = torch.cat([img_aggregated, caption_aggregated], dim=-1)
        Z = self.drop(Z)

        return self.fc(Z) 

class PatchCaptionGuided(nn.Module):
    def __init__(self, config):
        super(PatchCaptionGuided, self).__init__()
        self.img_embedding = MambaProcess(config)
        self.caption_embedding = MambaProcess(config) 

        self.aggregate = AttentionPool(config)
        self.aggregate2 = AttentionPool(config)
        
        self.fc = HazardPredict(config['hidden_dims'][0]*2, config['time_bins'])

        self.drop = nn.Dropout(0.3)

        self.pair_attn = GateCrossV2(config['hidden_dims'][0])
        self.report_layer = nn.Linear(config['report_input_dim'], config['hidden_dims'][0])

    def forward(self, x, is_training=True):
        img, caption, report = x

        img_features, img_list = self.img_embedding(img, return_all_layers=True)
        caption_features, caption_list = self.caption_embedding(caption, return_all_layers=True)

        out = self.pair_attn(img_features, caption_features)  
        img_aggregated = self.aggregate(img_features)
        caption_aggregated = self.aggregate2(out)
        Z = torch.cat([img_aggregated, caption_aggregated], dim=-1)
        Z = self.drop(Z)

        if not is_training:
            return self.fc(Z)

        report = self.report_layer(report)
        img_guided_feature, img_guided_list = self.img_embedding.guide_forward(img, report)
        caption_guided_feature, caption_guided_list = self.caption_embedding.guide_forward(caption, report)
        out2 = self.pair_attn(img_guided_feature, caption_guided_feature)
        img_aggregated2 = self.aggregate(img_guided_feature)
        caption_aggregated2 = self.aggregate2(out2)
        Z2 = torch.cat([img_aggregated2, caption_aggregated2], dim=-1)
        Z2 = self.drop(Z2)

        img_list = torch.cat(img_list, dim=-1)
        caption_list = torch.cat(caption_list, dim=-1)
        img_guided_list = torch.cat(img_guided_list, dim=-1)
        caption_guided_list = torch.cat(caption_guided_list, dim=-1)

        return (self.fc(Z), self.fc(Z2)), (img_list, img_guided_list), (caption_list, caption_guided_list) 

class PatchCaptionAssist(nn.Module):
    def __init__(self, config,  text_encoder=None):
        super(PatchCaptionAssist, self).__init__()
        self.img_embedding = MambaMIL(config)
        self.caption_embedding = MambaMIL(config) 

    def _attn_aggregate(self, img, caption):
        img_A = self.img_embedding.get_attention(img) 
        caption_A = self.caption_embedding.get_attention(caption)
        A = torch.stack([img_A, caption_A], dim=-1).mean(dim=-1)  # [B, 2, K, n]

        h = torch.bmm(A, img) # [B, K, 512]
        h = h.squeeze(0)
        return h

    def forward(self, x):
        img, caption = x 

        img = self.img_embedding.mamba_process(img)
        caption = self.caption_embedding.mamba_process(caption)
        h = self._attn_aggregate(img, caption)

        out = self.img_embedding.fc(h)

        return out 