import torch 
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self,input_dim=512,bias=False,dropout=False):
        super(Attention, self).__init__()
        self.L = input_dim
        self.D = int(input_dim / 2) 
        self.K = 1

        self.attention = [nn.Linear(self.L, self.D,bias=bias), nn.ReLU()]

        if dropout:
            self.attention += [nn.Dropout(0.25)]

        self.attention += [nn.Linear(self.D, self.K,bias=bias)]

        self.attention = nn.Sequential(*self.attention)

    def forward(self,x):
        A = self.attention(x)
        A = torch.transpose(A, -1, -2)  # KxN
        A = F.softmax(A, dim=-1)  # softmax over N
        x = torch.matmul(A,x)
        
        return x

class AttentionGated(nn.Module):
    def __init__(self,input_dim=512,bias=False,dropout=False):
        super(AttentionGated, self).__init__()
        self.L = input_dim
        self.D = int(input_dim / 2) 
        self.K = 1

        self.attention_a = [nn.Linear(self.L, self.D,bias=bias), nn.ReLU()]

        self.attention_b = [nn.Linear(self.L, self.D,bias=bias), nn.Sigmoid()]

        if dropout:
            self.attention_a += [nn.Dropout(0.25)]
            self.attention_b += [nn.Dropout(0.25)]

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)

        self.attention_c = nn.Linear(self.D, self.K,bias=bias)

    def forward(self, x):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)
        A = self.attention_c(A)

        A = torch.transpose(A, -1, -2)  # KxN
        A = F.softmax(A, dim=-1)  # softmax over N
        x = torch.matmul(A,x)

        return x

class DAttention(nn.Module):
    def __init__(self,input_dim=512,gated=False,bias=False,dropout=False):
        super(DAttention, self).__init__()
        self.gated = gated
        if gated:
            self.attention = AttentionGated(input_dim, bias, dropout)
        else:
            self.attention = Attention(input_dim, bias, dropout)

    def forward(self, x):
        x = self.attention(x)
        return x
