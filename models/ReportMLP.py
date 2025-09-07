import torch.nn as nn

from .layers import HazardEmbedding, IncidenceEmbedding

class ReportMLP(nn.Module):
    def __init__(self, config, text_encoder=None):
        super(ReportMLP, self).__init__()
        layers = []
        in_dim = config['input_dim'] 
        for hidden_dim in config['hidden_dims']:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)

        self.fc = None
        if text_encoder is None:
            self.fc = HazardEmbedding(config['hidden_dims'][1], config['time_bins'])
        else:
            self.fc = IncidenceEmbedding(config['hidden_dims'][1], text_encoder)

    def forward(self, x):
        Z = self.mlp(x)
        Z = Z.squeeze(1)
        return self.fc(Z) 
