"""
Model definition of DeepAttnMISL

If this work is useful for your research, please consider to cite our papers:

[1] "Whole Slide Images based Cancer Survival Prediction using Attention Guided Deep Multiple Instance Learning Networks"
Jiawen Yao, XinliangZhu, Jitendra Jonnagaddala, NicholasHawkins, Junzhou Huang,
Medical Image Analysis, Available online 19 July 2020, 101789

[2] "Deep Multi-instance Learning for Survival Prediction from Whole Slide Images", In MICCAI 2019


code link: https://github1s.com/uta-smile/DeepAttnMISL/blob/master/DeepAttnMISL_model.py
"""

import torch
import torch.nn as nn

from .layers.predict import HazardPredict

class DeepAttnMISL(nn.Module):

    def __init__(self, config):
        super(DeepAttnMISL, self).__init__()

        self.embedding_net = nn.Linear(config['input_dim'], config['hidden_dims'][0]) 

        self.attention = nn.Sequential(
            nn.Linear(config['hidden_dims'][0], config['hidden_dims'][1]), # V
            nn.Tanh(),
            nn.Linear(config['hidden_dims'][1], 1)  # W
        )

        self.fc6 = nn.Sequential(
            nn.Linear(config['hidden_dims'][0], config['hidden_dims'][1]),
            nn.ReLU(),
            nn.Dropout(p=0.5),
        )

        self.cluster_num = config['cluster_num']  

        if config['loss'] == 'cox':
            self.output_layer = HazardPredict(config['hidden_dims'][1], config['output_dim'], return_S=False)
        else:
            self.output_layer = HazardPredict(config['hidden_dims'][1], config['time_bins'], return_S=True)

    def masked_softmax(self, x):
        """
        Performs masked softmax, as simply masking post-softmax can be
        inaccurate
        :param x: [batch_size, num_items]
        :param mask: [batch_size, num_items]
        :return:
        """
       
        x_masked = x
        x_max = x_masked.max(1)[0]
        x_exp = (x - x_max.unsqueeze(-1)).exp()
        x_exp = x_exp 
        return x_exp / x_exp.sum(1).unsqueeze(-1)


    def forward(self, x):

        res = []
        for i in range(self.cluster_num):
            hh = x[i]
            output = self.embedding_net(hh)
            res.append(output)

        h = torch.cat(res, dim=1)
        h =  h.squeeze(0)
      
        A = self.attention(h)
        A = torch.transpose(A, 1, 0)  # KxN

        A = self.masked_softmax(A)

        M = torch.mm(A, h)  # KxL

        Z = self.fc6(M)

        return self.output_layer(Z)  
