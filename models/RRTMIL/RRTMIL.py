'''
Feature Re-Embedding: Towards Foundation Model-Level Performance in Computational Pathology
code link: https://github1s.com/DearCaat/RRT-MIL/blob/master/Survival/main.py
'''

import torch
from torch import nn

from models.RRTMIL.mil_attention import DAttention
from .util import initialize_weights, TransLayer
        
class RRTEncoder(nn.Module):
    def __init__(self,mlp_dim=512,region_num=8, drop_out=0.1,n_layers=2,
                 n_heads=8,drop_path=0.,ffn=False,ffn_act='gelu', mlp_ratio=4.,
                 epeg=True,region_size=0,min_region_num=0, min_region_ratio=0,
                 qkv_bias=True,crmsa_k=3,crmsa_heads=8):
        super(RRTEncoder, self).__init__()
        
        self.final_dim = mlp_dim

        self.norm = nn.LayerNorm(self.final_dim)

        self.layers = []
        for i in range(n_layers-1):
            self.layers += [TransLayer(dim=mlp_dim,head=n_heads,drop_out=drop_out,drop_path=drop_path,
                                       ffn_act=ffn_act,mlp_ratio=mlp_ratio,attn='rmsa',n_region=region_num,
                                       epeg=epeg,region_size=region_size,min_region_num=min_region_num,min_region_ratio=min_region_ratio,
                                       qkv_bias=qkv_bias)]

        self.layers = nn.Sequential(*self.layers)
    
        # CR-MSA
        self.cr_msa = TransLayer(dim=mlp_dim,head=crmsa_heads,drop_out=drop_out,drop_path=drop_path,
                                 ffn_act=ffn_act,mlp_ratio=mlp_ratio,attn='crmsa',qkv_bias=qkv_bias,
                                 crmsa_k=crmsa_k) 

    def forward(self, x):
        for _,layer in enumerate(self.layers.children()):
            x = layer(x)

        x = self.cr_msa(x)

        x = self.norm(x)
        
        return x
    
class RRT(nn.Module):
    def __init__(self, config):
        super(RRT, self).__init__()

        self.patch_to_emb = nn.Sequential(nn.Dropout(0.5), nn.Linear(config['input_dim'], config['hidden_dim']), nn.ReLU())

        self.dp = nn.Dropout(config['dropout']) if config['dropout'] > 0. else nn.Identity()

        self.online_encoder = RRTEncoder(mlp_dim=config['hidden_dim'], region_num=config['region_num'],n_layers=config['n_layers'],n_heads=config['n_heads'],
                                         drop_path=config['drop_path'],drop_out=config['trans_dropout'],ffn_act=config['ffn_act'],
                                         mlp_ratio=config['mlp_ratio'],epeg=config['epeg'],min_region_num=config['min_region_num'],
                                         qkv_bias=config['qkv_bias'])

        self.pool_fn = DAttention(config['hidden_dim'],gated=config['da_gated'], bias=config['da_bias'],dropout=config['da_dropout']) 
        
        self.predictor = nn.Linear(config['hidden_dim'],config['n_classes'])

        self.apply(initialize_weights)

    def forward(self, x):
        x = self.patch_to_emb(x) 
        x = self.dp(x)
        
        # feature re-embedding
        x = self.online_encoder(x)

        # feature aggregation 
        x = self.pool_fn(x)
        x = x.squeeze(1)  # remove the sequence dimension

        # prediction
        logits = self.predictor(x)
        hazards = torch.sigmoid(logits)
        S = torch.cumprod(1 - hazards, dim=1)
        return hazards, S

