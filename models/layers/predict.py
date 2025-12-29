import torch
import torch.nn as nn
import torch.nn.functional as F

class HazardPredict(nn.Module):
    def __init__(self, input_dim, time_bins):
        super(HazardPredict, self).__init__()
        self.linear = nn.Sequential(nn.Linear(input_dim, time_bins), nn.Sigmoid())

    def forward(self, x):
        hazard = self.linear(x)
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

