"""
Ilse, Maximilian, Jakub Tomczak, and Max Welling. "Attention-based deep multiple instance learning." International conference on machine learning. PMLR, 2018.

code link: https://github1s.com/AMLab-Amsterdam/AttentionDeepMIL/blob/master/model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.layers.predict import HazardPredict

class ABMIL(nn.Module):
    def __init__(self, config):
        super(ABMIL, self).__init__()

        self.embedding_net = nn.Linear(config['input_dim'], config['hidden_dims'][0]) 

        self.attention_V = nn.Sequential(
            nn.Linear(config['hidden_dims'][0], config['hidden_dims'][1]), # matrix V
            nn.Tanh()
        )

        self.attention_w = nn.Linear(config['hidden_dims'][1], config['output_dim']) # matrix w (or vector w if self.ATTENTION_BRANCHES==1)

        self.fc = HazardPredict(config['hidden_dims'][0], config['time_bins'])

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

    def forward(self, x, **kwargs):
        Z = self.get_aggregated_features(x)

        return self.fc(Z) 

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

        self.fc = HazardPredict(config['hidden_dims'][0]*2, config['output_dim'], config['time_bins'], config['loss'] == 'nll')

    def forward(self, x):
        img, caption = x

        img_features = self.img_embedding.get_aggregated_features(img)
        caption_features = self.text_embedding.get_aggregated_features(caption)
        Zs = [img_features, caption_features]

        Zs = torch.cat(Zs, dim=-1)  # stack along batch dimension

        return self.fc(Zs) 