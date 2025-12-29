'''
TransMIL: Transformer based Correlated Multiple Instance Learning for Whole Slide Image Classification [NeurIPS 2021]

code link: https://github1s.com/szc19990412/TransMIL/tree/main
'''

import torch
import numpy as np
import torch.nn as nn
from nystrom_attention import NystromAttention

from .layers.predict import HazardPredict

class TransLayer(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(
            dim = dim,
            dim_head = dim//8,
            heads = 8,
            num_landmarks = dim//2,    # number landmarks
            pinv_iterations = 6,    # number of moore-penrose iterations for approximating pinverse. 6 was recommended by the paper
            residual = True,         # whether to do an extra residual with the value or not. supposedly faster convergence if turned on
            dropout=0.1
        )

    def forward(self, x):
        x = x + self.attn(self.norm(x))

        return x


class PPEG(nn.Module):
    def __init__(self, dim=512):
        super(PPEG, self).__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 7//2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5//2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3//2, groups=dim)

    def forward(self, x, H, W):
        B, _, C = x.shape
        cls_token, feat_token = x[:, 0], x[:, 1:]
        cnn_feat = feat_token.transpose(1, 2).view(B, C, H, W)
        x = self.proj(cnn_feat)+cnn_feat+self.proj1(cnn_feat)+self.proj2(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat((cls_token.unsqueeze(1), x), dim=1)
        return x


class TransMIL(nn.Module):
    def __init__(self, config):
        super(TransMIL, self).__init__()
        self._fc1 = nn.Sequential(nn.Linear(config['input_dim'], config['hidden_dim']), nn.ReLU())

        self.pos_layer = PPEG(dim=config['hidden_dim'])
        self.cls_token = nn.Parameter(torch.randn(1, 1, config['hidden_dim']))

        self.layer1 = TransLayer(dim=config['hidden_dim'])

        self.layer2 = TransLayer(dim=config['hidden_dim'])

        self.norm = nn.LayerNorm(config['hidden_dim'])

        self.fc = HazardPredict(config['hidden_dim'], config['output_dim'], config['time_bins'], config['loss'] == 'nll')


    def forward(self, x):

        x = self._fc1(x) #[B, n, dim]
        
        #---->pad
        H = x.shape[1]
        _H, _W = int(np.ceil(np.sqrt(H))), int(np.ceil(np.sqrt(H)))
        add_length = _H * _W - H
        x = torch.cat([x, x[:,:add_length,:]],dim = 1) # [B, N, dim]

        #---->cls_token
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1).to(x.device)
        x = torch.cat((cls_tokens, x), dim=1) # [B, N+1, dim]

        #---->Translayer x1
        x = self.layer1(x) #[B, N+1, dim]

        #---->PPEG
        x = self.pos_layer(x, _H, _W) #[B, N+1, dim]
        
        #---->Translayer x2
        x = self.layer2(x) #[B, N+1, dim]

        #---->cls_token
        x = self.norm(x)[:,0]

        #---->predict
        return self.fc(x) 
