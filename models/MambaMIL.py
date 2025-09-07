import torch
import torch.nn as nn
from mamba_ssm import Mamba
import torch.nn.functional as F

from .layers import HazardEmbedding, IncidenceEmbedding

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
    def __init__(self, config, text_encoder=None):
        super(MambaMIL, self).__init__()

        self._fc1 = [nn.Linear(config['input_dim'], config['hidden_dims'][0])]
        self._fc1 = [nn.Linear(config['input_dim'], config['hidden_dims'][0])]
        self._fc1 += [nn.ReLU() if config['act'].lower() == 'relu' else nn.GELU()]
        self._fc1 += [nn.Dropout(config['dropout'])] if config['dropout'] > 0 else []
        self._fc1 = nn.Sequential(*self._fc1)

        self.norm = nn.LayerNorm(config['hidden_dims'][0])
        self.layers = nn.ModuleList()

        for _ in range(config['layer']):
            self.layers.append(
                nn.Sequential(
                    nn.LayerNorm(config['hidden_dims'][0]),
                    Mamba(
                        d_model=config['hidden_dims'][0],
                        d_state=config['dstate'],
                        d_conv=config['dconv'],
                        expand=config['expand'],
                        bimamba_type=config['bimamba_type'],
                        nslices=config['nslices'] 
                    ),
                )
            )

        self.attention = nn.Sequential(
                    nn.Linear(config['hidden_dims'][0], config['hidden_dims'][1]),
                    nn.Tanh(),
                    nn.Linear(config['hidden_dims'][1], 1)
                ) 

        if text_encoder is None:
            self.fc = HazardEmbedding(config['hidden_dims'][0], config['time_bins'])
        else:
            self.fc = IncidenceEmbedding(config['hidden_dims'][0], text_encoder)

        self.bimamba_type = config['bimamba_type']
        self.nslices = config['nslices']

        self.apply(initialize_weights)
    
    def __pad_for_bimamba_v3(self, x):
        _, L, _ = x.shape
        pad_len = (self.nslices - L % self.nslices) % self.nslices  # 需要补的 token 数
        if pad_len == 0:
            return x                       # 已经对齐，无需 pad
        # 只在序列长度维度右侧 pad
        x = F.pad(x, (0, 0, 0, pad_len), mode='constant', value=0)
        return x
    
    def _preprocess(self, x):
        return x

    def mamba_process(self, x):
        if self.bimamba_type == "v3":
            x = self.__pad_for_bimamba_v3(x)

        h = self._fc1(x)  # [B, n, 256]

        for layer in self.layers:
            h_ = h
            h = layer[0](h)
            h = layer[1](h)
            h = h + h_

        h = self.norm(h)

        return h 
    
    def get_attention(self, h):
        A = self.attention(h) # [B, n, K]
        A = torch.transpose(A, 1, 2)
        A = F.softmax(A, dim=-1) # [B, K, n]

        return A
    
    def _aggregate(self, h):
        A = self.get_attention(h)
        h = torch.bmm(A, h) # [B, K, 512]
        h = h.squeeze(0)

        return h

    def get_aggregated_features(self, x):
        h = self.mamba_process(x) 
        h = self._aggregate(h)  # [B, K, 512] -> [B, 512]
        return h
    
    def forward(self, x):
        x = self._preprocess(x)
        h = self.get_aggregated_features(x)
        return self.fc(h)  
    