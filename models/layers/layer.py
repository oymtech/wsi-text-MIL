import torch
import torch.nn as nn
from mamba_ssm import Mamba
import torch.nn.functional as F
from models.layers.attention import CondLayerNorm

class MambaProcess(nn.Module):
    def __init__(self, config):
        super(MambaProcess, self).__init__()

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
        
        self.cond_norm = CondLayerNorm(config['hidden_dims'][0])

        self.bimamba_type = config['bimamba_type']
        self.nslices = config['nslices']
    
    def __pad_for_bimamba_v3(self, x):
        _, L, _ = x.shape
        pad_len = (self.nslices - L % self.nslices) % self.nslices  # 需要补的 token 数
        if pad_len == 0:
            return x                       # 已经对齐，无需 pad
        # 只在序列长度维度右侧 pad
        x = F.pad(x, (0, 0, 0, pad_len), mode='constant', value=0)
        return x
    
    def guide_forward(self, x, guide):
        if self.bimamba_type == "v3":
            x = self.__pad_for_bimamba_v3(x)

        h = self._fc1(x)  # [B, n, 256]

        h_list = []
        for layer in self.layers:
            h_ = h
            h = layer[0](h)
            h = layer[1](h)
            h = h + h_

            h = self.cond_norm(h, guide)
            h_list.append(h)

        h = self.norm(h)

        return h, h_list
    
    def forward(self, x, return_all_layers=False):
        if self.bimamba_type == "v3":
            x = self.__pad_for_bimamba_v3(x)

        h = self._fc1(x)  # [B, n, 256]

        h_list = []
        for layer in self.layers:
            h_ = h
            h = layer[0](h)
            h = layer[1](h)
            h = h + h_
            h_list.append(h)

        h = self.norm(h)

        if not return_all_layers:
            return h 
        return h, h_list
    

class AttentionPool(nn.Module):
    def __init__(self, config):
        super(AttentionPool, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(config['hidden_dims'][0], config['hidden_dims'][1]),
            nn.Tanh(),
            nn.Linear(config['hidden_dims'][1], 1)
        ) 

    def get_attention(self, h):
        A = self.attention(h) # [B, n, K]
        A = torch.transpose(A, 1, 2)
        A = F.softmax(A, dim=-1) # [B, K, n]

        return A
    
    def forward(self, h):
        A = self.get_attention(h)
        h = torch.bmm(A, h) # [B, K, 512]
        h = h.squeeze(0)

        return h