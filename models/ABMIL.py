"""
Ilse, Maximilian, Jakub Tomczak, and Max Welling. "Attention-based deep multiple instance learning." International conference on machine learning. PMLR, 2018.

code link: https://github1s.com/AMLab-Amsterdam/AttentionDeepMIL/blob/master/model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import HazardEmbedding, IncidenceEmbedding

class ABMIL(nn.Module):
    def __init__(self, config, text_encoder=None):
        super(ABMIL, self).__init__()

        self.embedding_net = nn.Linear(config['input_dim'], config['hidden_dims'][0]) 

        self.attention_V = nn.Sequential(
            nn.Linear(config['hidden_dims'][0], config['hidden_dims'][1]), # matrix V
            nn.Tanh()
        )

        self.attention_w = nn.Linear(config['hidden_dims'][1], config['output_dim']) # matrix w (or vector w if self.ATTENTION_BRANCHES==1)

        self.fc = None
        if text_encoder is None:
            self.fc = HazardEmbedding(config['hidden_dims'][0], config['time_bins'])
        else:
            self.fc = IncidenceEmbedding(config['hidden_dims'][0], text_encoder)


    def _preprocess(self, x):
        return x

    def _aggregate(self, x):
        x = x.squeeze(0)
        x = self.embedding_net(x)

        A_V = self.attention_V(x)  # KxL
        A = self.attention_w(A_V) # element wise multiplication # KxATTENTION_BRANCHES
        A = torch.transpose(A, 1, 0)  # ATTENTION_BRANCHESxK
        A = F.softmax(A, dim=1)  # softmax over K

        Z = torch.mm(A, x)  # ATTENTION_BRANCHESxM
        
        return Z
    
    def get_aggregated_features(self, x):
        x = self._preprocess(x)
        Z = self._aggregate(x)
        return Z

    def forward(self, x):
        Z = self.get_aggregated_features(x)

        return self.fc(Z) 
