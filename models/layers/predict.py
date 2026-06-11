import torch
import torch.nn as nn
import torch.nn.functional as F

class HazardPredict(nn.Module):
    def __init__(self, input_dim, *args, return_S=False):
        super(HazardPredict, self).__init__()
        if len(args) == 1:
            time_bins = args[0]
        elif len(args) >= 2:
            time_bins = args[1]
            if len(args) >= 3:
                return_S = args[2]
        else:
            raise TypeError("HazardPredict requires a time_bins argument")

        self.return_S = return_S
        self.linear = nn.Sequential(nn.Linear(input_dim, time_bins), nn.Sigmoid())

    def forward(self, x):
        hazard = self.linear(x)
        if self.return_S:
            S = torch.cumprod(1 - hazard, dim=1)
            return hazard, S
        return hazard


class IncidencePredict(nn.Module):
    def __init__(self, hidden_dim, text_encoder):
        super(IncidencePredict, self).__init__()
        self.text_encoder = text_encoder
        self.text_embedding = nn.Linear(768, hidden_dim) 

    def forward(self, Z):
        Z = F.normalize(Z, dim=-1) 

        text_features = self.text_encoder() 
        text_features = self.text_embedding(text_features)
        text_features = F.normalize(text_features, dim=-1)

        logits = Z @ text_features.T  

        pred = F.softmax(logits, dim=-1) 
        return pred
