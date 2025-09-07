import torch
import torch.nn as nn
from .ABMIL import ABMIL
from .MambaMIL import MambaMIL
from .layers import HazardEmbedding

class PatchReport(MambaMIL):
    def __init__(self, config):
        super(PatchReport, self).__init__(config)
        self.report_layer = nn.Linear(config['report_input_dim'], config['hidden_dims'][0])

        # report_config = config.copy()
        # report_config['input_dim'] = config['report_input_dim']
        # self.report_layer = ABMIL(report_config)  
        
        self.gate = nn.Sequential(
            nn.Linear(config['hidden_dims'][0]*2, config['hidden_dims'][0]),
            nn.Sigmoid()
        )

    def forward(self, x):
        
        x = self._preprocess(x)
        img, report = x

        i_h = self.get_aggregated_features(img)
        r_h = self.report_layer(report)
        r_h = r_h.squeeze(0)  

        # report = self.report_layer(report)  # Transform report to match input dimension
        # r_h = report.squeeze(0) 
        # i_h = self._aggregate(img)
        # r_h = self.report_layer._aggregate(report)

        h = torch.cat((i_h, r_h), dim=-1)

        g =  self.gate(h)  # Compute gate values
        h = g * i_h + (1 - g) * r_h  # Apply gating mechanism 

        return self.fc(h)  


class PatchReportAssist(MambaMIL):
    def __init__(self, config):
        super(PatchReportAssist, self).__init__(config)
        self.report_proj = nn.Linear(config['report_input_dim'], config['hidden_dims'][0])

        report_config = config.copy()
        report_config['input_dim'] = config['report_input_dim']
        self.report_agg = ABMIL(report_config)  

        self.fc = HazardEmbedding(config['hidden_dims'][0]*3, config['output_dim'], config['time_bins'], config['loss'] == 'nll')
    
    def _similarity_aggregate(self, i_h, report):
        A = torch.cosine_similarity(i_h, report, dim=-1)
        A = torch.softmax(A, dim=-1)  # Normalize attention weights
        A = A.unsqueeze(-1).transpose(1, 2)  # [B, 1, K]
        i_hr = torch.bmm(A, i_h)
        i_hr = i_hr.squeeze(0) # Apply attention weights to image features
        return i_hr
    
    def forward(self, x):
        
        x = self._preprocess(x)
        img, report = x

        r_p = self.report_proj(report)  # Transform report to match input dimension

        i_h = self.mamba_process(img)
        i_hh = self._aggregate(i_h)
        i_hr = self._similarity_aggregate(i_h, r_p)

        r_h = self.report_agg.get_aggregated_features(report)
        h = torch.cat((i_hh, i_hr, r_h), dim=-1)

        return self.fc(h)


class PatchReportAssist2(MambaMIL):
    def __init__(self, config):
        super(PatchReportAssist2, self).__init__(config)

        self.report_proj = nn.Linear(config['report_input_dim'], config['hidden_dims'][0])

        report_config = config.copy()
        report_config['input_dim'] = config['report_input_dim']
        self.report_agg = ABMIL(report_config)  

        self.cross_attention = nn.MultiheadAttention(embed_dim=config['hidden_dims'][0], num_heads=8, batch_first=True)
        self.fc = HazardEmbedding(config['hidden_dims'][0]*2, config['output_dim'], config['time_bins'], config['loss'] == 'nll')
    
    def forward(self, x):
        
        x = self._preprocess(x)
        img, report = x

        r_p = self.report_proj(report)  # Transform report to match input dimension

        i_h = self.mamba_process(img)
        i_hr = self.cross_attention(r_p, i_h, i_h)[0]  # Cross-attention between image and report features
        i_h = i_h + i_hr

        i_h = self._aggregate(i_h)
        r_h = self.report_agg.get_aggregated_features(report)

        h = torch.cat((i_h, r_h), dim=-1)

        return self.fc(h)


class CondLayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(d, eps=eps)
        self.gamma = nn.Linear(d, d)
        self.beta  = nn.Linear(d, d)
    def forward(self, x, cond):          # x:[B,L,d]  cond:[B,1,d]
        x = self.norm(x)
        gamma = self.gamma(cond)
        beta  = self.beta(cond)
        return gamma * x + beta


class PatchReportAssist3(MambaMIL):
    def __init__(self, config):
        super().__init__(config)

        self.report_layer = nn.Linear(config['report_input_dim'], config['hidden_dims'][0])

        self.cond_norm = CondLayerNorm(config['hidden_dims'][0])

        self.mamba_dropout = nn.Dropout(0.2) # update 0.2 to 0.1
    
    def mamba_process(self, x, report):
        if self.bimamba_type == "v3":
            x = self.__pad_for_bimamba_v3(x)

        h = self._fc1(x)  # [B, n, 256]

        for layer in self.layers:
            h_ = h
            h = layer[0](h)
            h = layer[1](h)
            h = self.mamba_dropout(h)
            h = h + h_

            h = self.cond_norm(h, report)

        h = self.norm(h)

        return h 

    def forward(self, x):       # patch:[B,N,d]  txt:[B,d]
        x = self._preprocess(x)
        img, report = x

        report = self.report_layer(report)  # Transform report to match input dimension

        h = self.mamba_process(img, report)
        h = self._aggregate(h)  

        return self.fc(h) 
