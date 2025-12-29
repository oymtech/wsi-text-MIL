'''
paper: Patch-GCN: A Graph Convolutional Network for Patch-based Survival Analysis
codelink: https://github1s.com/mahmoodlab/Patch-GCN
commment: The code is detailed and worth learning.
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import LayerNorm, ReLU
from torch_geometric.nn import GENConv, DeepGCNLayer
from .layers.predict import HazardPredict

class Attn_Net_Gated(nn.Module):
    def __init__(self, L = 1024, D = 256, dropout = False, n_classes = 1):
        r"""
        Attention Network with Sigmoid Gating (3 fc layers)

        args:
            L (int): input feature dimension
            D (int): hidden layer dimension
            dropout (bool): whether to apply dropout (p = 0.25)
            n_classes (int): number of classes
        """
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [
            nn.Linear(L, D),
            nn.Tanh()]
        
        self.attention_b = [nn.Linear(L, D), nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)
        A = self.attention_c(A)  # N x n_classes
        return A, x


class PatchGCN_Surv(torch.nn.Module):
    def __init__(self, config):
        super(PatchGCN_Surv, self).__init__()
        # self.edge_agg =  config['edge_agg']  # 'spatial' or 'latent'

        self.fc = nn.Sequential(*[nn.Dropout(config['dropout']),nn.Linear(config['input_dim'], config['hidden_dim']), nn.ReLU(), nn.Dropout(config['dropout'])])

        self.layers = torch.nn.ModuleList()
        for i in range(1, config['num_layers']):
            conv = GENConv(config['hidden_dim'], config['hidden_dim'], aggr='softmax', t=1.0, learn_t=True, num_layers=2, norm='layer')
            norm = LayerNorm(config['hidden_dim'], elementwise_affine=True)
            act = ReLU(inplace=True)
            layer = DeepGCNLayer(conv, norm, act, block='res', dropout=0.1, ckpt_grad=i % 3)
            self.layers.append(layer)

        self.path_phi = nn.Sequential(*[nn.Linear(config['hidden_dim']*4, config['hidden_dim']*4), nn.ReLU(), nn.Dropout(config['dropout'])])

        self.path_attention_head = Attn_Net_Gated(L=config['hidden_dim']*4, D=config['hidden_dim']*4, dropout=config['dropout'], n_classes=1)
        self.path_rho = nn.Sequential(*[nn.Linear(config['hidden_dim']*4, config['hidden_dim']*4), nn.ReLU()])

        if config['loss'] == 'cox':
            self.classifier = HazardPredict(config['hidden_dim']*4, config['output_dim'], return_S=False)
        else:
            self.classifier = HazardPredict(config['hidden_dim']*4, config['time_bins'], return_S=True)

    def forward(self,  data):
        x, edge_index = data
        edge_index = edge_index.squeeze(0) 
        x = x.squeeze(0)  # x is a [N x D] matrix, where N is the number of patches and D is the feature dimension

        edge_attr = None

        x = self.fc(x)
        x_ = x 
        
        x = self.layers[0].conv(x_, edge_index, edge_attr)
        x_ = torch.cat([x_, x], dim=-1)
        for layer in self.layers[1:]:
            x = layer(x, edge_index, edge_attr)
            x_ = torch.cat([x_, x], dim=-1)
        
        h_path = x_
        h_path = self.path_phi(h_path)

        A_path, h_path = self.path_attention_head(h_path)
        A_path = torch.transpose(A_path, 1, 0)
        A_path = F.softmax(A_path, dim=1)  # A_path is a [N x N] matrix, where N is the number of patches
        h_path = torch.mm(A_path, h_path)
        h = self.path_rho(h_path).squeeze()

        return self.classifier(h) 