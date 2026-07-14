import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .layers.layer import MambaProcess, AttentionPool
from .layers.predict import HazardPredict
from .layers.attention import GateCrossV2


class PatchCaptionGuided(nn.Module):
    def __init__(self, config):
        super(PatchCaptionGuided, self).__init__()
        self.img_embedding = MambaProcess(config)
        self.caption_embedding = MambaProcess(config)
        self.aggregate = AttentionPool(config)
        self.aggregate2 = AttentionPool(config)
        self.linear = nn.Linear(config['hidden_dims'][0]*2, config['hidden_dims'][0])
        self.fc = HazardPredict(config['hidden_dims'][0], config['time_bins'])
        self.drop1 = nn.Dropout(config['dropout1']) #0.7 for LIHC, 0 for KIRC
        self.drop2 = nn.Dropout(config['dropout2']) # 0.3 for LIHC , 0.3 for KIRC
        self.pair_attn = GateCrossV2(config['hidden_dims'][0])
        self.report_layer = nn.Linear(config['report_input_dim'], config['hidden_dims'][0])
        self.distill = config['distill']
        self.patch_guide = config.get('patch_guide', True)
        self.caption_weight = float(config.get('caption_weight', 1.0))
        self.no_cross_attn = config.get('no_cross_attn', False)

    def _process_features(self, img_feat, caption_feat):
        """封装重复的特征处理逻辑: pair_attn -> dropout -> aggregate -> concat -> linear -> dropout"""
        # 交叉注意力 + dropout1
        attn_out = caption_feat if self.no_cross_attn else self.pair_attn(img_feat, caption_feat)
        attn_out = self.drop1(attn_out)
        
        # 聚合特征
        img_agg = self.aggregate(img_feat)
        caption_agg = self.aggregate2(attn_out)
        caption_agg = self.caption_weight * caption_agg
        
        # 拼接 + 线性层 + dropout2
        z = torch.cat([img_agg, caption_agg], dim=-1)
        z = self.linear(z)
        z = self.drop2(z)
        return z

    def forward(self, x, is_training=True):
        img, caption, report = x
        
        img_features, img_list = self.img_embedding(img, return_all_layers=True)
        caption_features, caption_list = self.caption_embedding(caption, return_all_layers=True)
        
        Z = self._process_features(img_features, caption_features) if self.patch_guide else self._process_features(caption_features, img_features)

        return self.fc(Z)
        
        # if not (self.distill and is_training):
        #     return self.fc(Z)
            
        # report = self.report_layer(report)
        # img_guided_feature, img_guided_list = self.img_embedding.guide_forward(img, report)
        # caption_guided_feature, caption_guided_list = self.caption_embedding.guide_forward(caption, report)
        
        # Z2 = self._process_features(img_guided_feature, caption_guided_feature)
        
        # img_list = torch.cat(img_list, dim=-1)
        # caption_list = torch.cat(caption_list, dim=-1)
        # img_guided_list = torch.cat(img_guided_list, dim=-1)
        # caption_guided_list = torch.cat(caption_guided_list, dim=-1)
        
        # return (self.fc(Z), self.fc(Z2)), (img_list, img_guided_list), (caption_list, caption_guided_list)


class PatchCaptionProtoSurv(nn.Module):
    def __init__(self, config):
        super().__init__()

        hidden_dim = config['hidden_dims'][0]
        num_proto = config.get('num_report_proto', 16)

        self.img_embedding = MambaProcess(config)
        self.caption_embedding = MambaProcess(config)

        self.aggregate = AttentionPool(config)
        self.aggregate2 = AttentionPool(config)

        self.pair_attn = GateCrossV2(hidden_dim)

        self.linear = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc = HazardPredict(hidden_dim, config['time_bins'])

        self.drop1 = nn.Dropout(config['dropout1'])
        self.drop2 = nn.Dropout(config['dropout2'])

        self.report_layer = nn.Linear(config['report_input_dim'], hidden_dim)

        self.z_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.report_prototypes = nn.Parameter(
            torch.randn(num_proto, hidden_dim)
        )

        self.memory_proj = nn.Linear(hidden_dim, hidden_dim)
        self.memory_gate = nn.Linear(hidden_dim, hidden_dim)

        # Add proto_scale parameter (this replaces the original 'pr' parameter)
        self.proto_scale = config.get('proto_scale', 1.0)

        self.patch_guide = config.get('patch_guide', True)
        self.caption_weight = float(config.get('caption_weight', 1.0))
        self.no_cross_attn = config.get('no_cross_attn', False)
        # Keep backward compatibility with older proto_tau configs while
        # honoring the key used by current PatchCaptionProtoSurv YAMLs.
        self.tau = config.get('proto_contrast_tau', config.get('proto_tau', 0.2))

        # -----------------------------
        # new: queue contrastive learning
        # -----------------------------
        self.proto_queue_size = config.get('proto_queue_size', 64)

        self.register_buffer(
            "z_queue",
            torch.zeros(self.proto_queue_size, hidden_dim)
        )

        self.register_buffer(
            "r_queue",
            torch.zeros(self.proto_queue_size, hidden_dim)
        )

        self.register_buffer(
            "queue_ptr",
            torch.zeros(1, dtype=torch.long)
        )

        self.register_buffer(
            "queue_len",
            torch.zeros(1, dtype=torch.long)
        )

        self.logit_scale = nn.Parameter(
            torch.ones([]) * math.log(1 / 0.07)
        )

    @torch.no_grad()
    def update_proto_queue(self, z_sem, report_emb):
        """
        z_sem:      [B, D]
        report_emb: [B, D]

        batch_size = 1 也可以。
        """

        z_sem = F.normalize(z_sem.detach(), dim=-1)
        report_emb = F.normalize(report_emb.detach(), dim=-1)

        batch_size = z_sem.shape[0]
        queue_size = self.z_queue.shape[0]

        ptr = int(self.queue_ptr.item())

        if ptr + batch_size <= queue_size:
            self.z_queue[ptr:ptr + batch_size] = z_sem
            self.r_queue[ptr:ptr + batch_size] = report_emb
        else:
            first_len = queue_size - ptr
            second_len = batch_size - first_len

            self.z_queue[ptr:] = z_sem[:first_len]
            self.r_queue[ptr:] = report_emb[:first_len]

            self.z_queue[:second_len] = z_sem[first_len:]
            self.r_queue[:second_len] = report_emb[first_len:]

        self.queue_ptr[0] = (ptr + batch_size) % queue_size

        new_len = min(
            int(self.queue_len.item()) + batch_size,
            queue_size
        )
        self.queue_len[0] = new_len

    def _fuse(self, img_feat, caption_feat):
        """Fuse image and caption features using cross attention"""
        if self.no_cross_attn:
            attn_out = caption_feat
        elif self.patch_guide:
            attn_out = self.pair_attn(img_feat, caption_feat)
        else:
            attn_out = self.pair_attn(caption_feat, img_feat)
        
        attn_out = self.drop1(attn_out)
        
        img_agg = self.aggregate(img_feat)
        caption_agg = self.aggregate2(attn_out)
        caption_agg = self.caption_weight * caption_agg
        
        z = torch.cat([img_agg, caption_agg], dim=-1)
        z = self.linear(z)
        z = self.drop2(z)
        return z

    def _proto_assign(self, x):
        """Compute prototype assignments"""
        logits = x @ self.report_prototypes.t() / self.tau
        q = F.softmax(logits, dim=-1)
        return logits, q

    def forward(self, x, is_training=True):
        img, caption, report = x

        img_features = self.img_embedding(img)
        caption_features = self.caption_embedding(caption)

        z_pc = self._fuse(img_features, caption_features)

        z_sem = self.z_proj(z_pc)
        logits_z, q_z = self._proto_assign(z_sem)

        # prototype memory retrieval
        memory = q_z @ self.report_prototypes
        gate = torch.sigmoid(self.memory_gate(z_pc))
        # Apply proto_scale to control memory contribution
        z_final = z_pc + self.proto_scale * gate * self.memory_proj(memory)

        hazard = self.fc(z_final)

        if not is_training:
            return hazard

        report_emb = self.report_layer(report)

        if report_emb.dim() == 1:
            report_emb = report_emb.unsqueeze(0)

        logits_r, q_r = self._proto_assign(report_emb)

        info_dict = {
            "z_pc": z_pc,
            "z_sem": z_sem,
            "report_emb": report_emb,
            "logits_z": logits_z,
            "logits_r": logits_r,
            "q_z": q_z,
            "q_r": q_r,
            "memory": memory
        }

        return hazard, info_dict
