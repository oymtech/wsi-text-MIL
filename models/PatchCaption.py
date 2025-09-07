import torch
import torch.nn as nn
import torch.nn.functional as F

from .ABMIL import ABMIL
from .MambaMIL import MambaMIL
from .layers import HazardEmbedding
# from .MambaMIL import AggregatedBlock

class PatchCaptionABEarly(ABMIL):
    def __init__(self, config):
        super(PatchCaptionABEarly, self).__init__(config)
        self.text_embedding = nn.Linear(config['text_input_dim'], config['text_input_dim'])  # Text embedding layer

    def _preprocess(self, x):
        img, caption = x
        caption = self.text_embedding(caption) 
        x = torch.cat((img, caption), dim=-1)
        return x


class PatchCaptionABLate(nn.Module):
    def __init__(self, config):
        super(PatchCaptionABLate, self).__init__()
        self.img_embedding = ABMIL(config)
        self.text_embedding = ABMIL(config) 

        self.fc = HazardEmbedding(config['hidden_dims'][0]*2, config['output_dim'], config['time_bins'], config['loss'] == 'nll')

    def forward(self, x):
        img, caption = x

        img_features = self.img_embedding.get_aggregated_features(img)
        caption_features = self.text_embedding.get_aggregated_features(caption)
        Zs = [img_features, caption_features]

        Zs = torch.cat(Zs, dim=-1)  # stack along batch dimension

        return self.fc(Zs) 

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

        self.fc = HazardEmbedding(config['hidden_dims'][0]*2, config['time_bins'])

        self.text_encoder = text_encoder
        self.text_embedding = nn.Linear(768, config['hidden_dims'][0]*2) if text_encoder is not None else None

    def forward(self, x):
        img, caption = x

        img_features = self.img_embedding.get_aggregated_features(img)
        caption_features = self.caption_embedding.get_aggregated_features(caption)
        Zs = [img_features, caption_features]

        Z = torch.cat(Zs, dim=-1)  # stack along batch dimension

        if self.text_encoder is None:
            return self.fc(Z) 

        Z = F.normalize(Z, dim=-1) 

        text_features = self.text_encoder() 
        text_features = self.text_embedding(text_features)
        text_features = F.normalize(text_features, dim=-1)

        logits = Z @ text_features.T  

        pred = F.softmax(logits, dim=-1) 
        return pred

class PairAttn(nn.Module):
    def __init__(self, d_in, d_model):
        super().__init__()
        self.q = nn.Linear(d_in, d_model)
        self.kv = nn.Linear(d_in, d_model * 2)
        self.scale = d_model ** -0.5
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x1, x2):
        # x1,x2: [B, N, d_in]  N=序列长度
        q, k, v = self.q(x1), *self.kv(x2).chunk(2, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.scale     # [B, N, N]
        attn = attn.softmax(dim=-1)
        out = attn @ v                                    # [B, N, d_model]
        return self.out(out)

class PatchCaptionMaLate2(nn.Module):
    def __init__(self, config):
        super(PatchCaptionMaLate2, self).__init__()
        self.img_embedding = MambaMIL(config)
        self.text_embedding = MambaMIL(config) 
        self.pair_attn = PairAttn(config['hidden_dims'][0], config['hidden_dims'][0])
        # self._aggregate = AggregatedBlock(config['hidden_dims'][0]*2, config['hidden_dims'][1]) 
        self._aggregate = None  
        
        self.fc = HazardEmbedding(config['hidden_dims'][0]*2, config['output_dim'], config['time_bins'], config['loss'] == 'nll')
    
    def forward(self, x):
        img, caption = x

        img_features = self.img_embedding.mamba_process(img)
        caption_features = self.text_embedding.mamba_process(caption)
        out = self.pair_attn(caption_features, img_features)  # [B, K, d_model] 
        out = torch.cat((img_features, out), dim=-1)

        Zs = self._aggregate(out) 
        return self.fc(Zs) 


class PatchCaptionAssist(nn.Module):
    def __init__(self, config):
        super(PatchCaptionAssist, self).__init__()
        self.img_embedding = MambaMIL(config)
        self.text_embedding = MambaMIL(config) 

    def _attn_aggregate(self, img, caption):
        img_A = self.img_embedding.get_attention(img) 
        caption_A = self.text_embedding.get_attention(caption)
        A = torch.stack([img_A, caption_A], dim=-1).mean(dim=-1)  # [B, 2, K, n]

        h = torch.bmm(A, img) # [B, K, 512]
        h = h.squeeze(0)
        return h

    def forward(self, x):
        img, caption = x 

        img = self.img_embedding.mamba_process(img)
        caption = self.text_embedding.mamba_process(caption)
        h = self._attn_aggregate(img, caption)

        out = self.img_embedding.fc(h)

        return out 