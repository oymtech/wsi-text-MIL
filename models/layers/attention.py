import torch
import torch.nn as nn

class PairAttn(nn.Module):
    def __init__(self, d_in, d_model):
        super().__init__()
        self.q = nn.Linear(d_in, d_model)
        self.kv = nn.Linear(d_in, d_model * 2)
        self.scale = d_model ** -0.5
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x1, x2):
        # x1,x2: [B, N, d_in]  N=序列长度
        q, k, v = self.q(x1), *self.kv(x2).chunk(2, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.scale     # [B, N, N]
        attn = attn.softmax(dim=-1)
        out = attn @ v                                    # [B, N, d_model]
        return self.out(out)
    
class GateCross(nn.Module):
    def __init__(self, d, n_head=4): # 8 -> 4
        super().__init__()
        self.cross = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.gate  = nn.Sequential(nn.Linear(d*2, d), nn.Sigmoid())

    def forward(self, q, kv):
        attn_out, _ = self.cross(q, kv, kv)          # [B,M,D]
        g = self.gate(torch.cat([q, attn_out], -1))  # [B,M,D]
        return q + g * attn_out                      # 残差+门

class GateCrossV2(nn.Module):
    def __init__(self, d, n_head=4, widen=2): # 8 -> 4
        super().__init__()
        self.cross = nn.MultiheadAttention(d, n_head, batch_first=True)

        # 深度门控：d*2 → widen*d → d
        self.deep     = nn.Sequential(
                            nn.Linear(d*2, widen*d),
                            nn.GELU(),
                            nn.Linear(widen*d, d))
        self.gate     = nn.Linear(d*2, d)          # 输出 0~1
        # self.bn       = nn.BatchNorm1d(d)          # 训练完合并
        self.bn = nn.LayerNorm(d)

        # 初始化：门初始 0.1，deep 分支小方差
        nn.init.zeros_(self.gate.bias); nn.init.normal_(self.gate.weight, std=0.02)
        for m in self.deep: 
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, q, kv):
        attn, _ = self.cross(q, kv, kv)               # [B,M,D]

        fused = torch.cat([q, attn], dim=-1)          # [B,M,2D]
        deep  = self.deep(fused)                      # [B,M,D]
        deep  = self.bn(deep)  # BN 在特征维

        g = torch.sigmoid(self.gate(fused)) + 1e-6

        return q + g * deep                           # 恒等捷径 + 深度门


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