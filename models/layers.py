import torch
import torch.nn as nn
import torch.nn.functional as F

class HazardEmbedding(nn.Module):
    def __init__(self, input_dim, time_bins):
        super(HazardEmbedding, self).__init__()
        self.linear = nn.Sequential(nn.Linear(input_dim, time_bins), nn.Sigmoid())

    def forward(self, x):
        hazard = self.linear(x)
        return hazard


class IncidenceEmbedding(nn.Module):
    def __init__(self, hidden_dim, text_encoder):
        super(IncidenceEmbedding, self).__init__()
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

from transformers import AutoTokenizer, AutoModel

class CachedLearnablePromptEncoder(nn.Module):
    def __init__(
        self,
        model_path: str,
        fixed_texts: list[str],  # 固定的文本列表（如test_texts）
        num_prompt_tokens: int = 3,
        prompt_position: str = "front",
        freeze_base_model: bool = True
    ):
        super().__init__()
        # 1. 加载基础模型和分词器
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.base_model = AutoModel.from_pretrained(model_path)
        self.hidden_size = self.base_model.config.hidden_size
        
        # 2. 配置可学习prompt
        self.num_prompt_tokens = num_prompt_tokens
        self.prompt_position = prompt_position
        self.prompt_embeds = nn.Parameter(
            torch.randn(num_prompt_tokens, self.hidden_size)
        )
        
        # 3. 预处理固定文本并缓存（关键优化）
        self.fixed_texts = fixed_texts
        self._preprocess_fixed_texts()  # 提前计算并缓存固定文本的嵌入和掩码
        
        # 4. 冻结基础模型（可选，进一步提速）
        if freeze_base_model:
            for param in self.base_model.parameters():
                param.requires_grad = False

    def _preprocess_fixed_texts(self):
        """提前处理固定文本，计算tokenize结果和文本嵌入，缓存为缓冲区"""
        # 3.1 对固定文本进行一次tokenize并缓存
        inputs = self.tokenizer(
            self.fixed_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            return_attention_mask=True
        )
        # 将结果保存为缓冲区（不会被训练更新，但会随模型保存）
        self.register_buffer("fixed_input_ids", inputs["input_ids"])
        self.register_buffer("fixed_attention_mask", inputs["attention_mask"])
        
        # 3.2 提前计算文本嵌入（仅计算一次）
        with torch.no_grad():
            if hasattr(self.base_model, 'embeddings'):
                text_embeds = self.base_model.embeddings(input_ids=self.fixed_input_ids)
            else:  # 兼容DistilBERT
                text_embeds = self.base_model.transformer.word_embeddings(self.fixed_input_ids)
        self.register_buffer("fixed_text_embeds", text_embeds)  # 缓存文本嵌入

    def _insert_prompt_embeds(self, text_embeds: torch.Tensor) -> torch.Tensor:
        """插入可学习prompt（复用之前的逻辑）"""
        batch_size = text_embeds.shape[0]
        prompt_embeds = self.prompt_embeds.unsqueeze(0).expand(batch_size, -1, -1)
        
        if self.prompt_position == "front":
            return torch.cat([prompt_embeds, text_embeds], dim=1)
        elif self.prompt_position == "tail":
            return torch.cat([text_embeds, prompt_embeds], dim=1)
        else:  # middle
            half = text_embeds.shape[1] // 2
            return torch.cat([text_embeds[:, :half, :], prompt_embeds, text_embeds[:, half:, :]], dim=1)

    def forward(self, text_indices: torch.Tensor = None) -> torch.Tensor:
        """
        输入: text_indices（可选，固定文本的索引，如[0,2,3]表示使用第0、2、3个固定文本）
             若为None，则返回所有固定文本的特征
        输出: 特征向量 [batch_size, hidden_size]
        """
        # 1. 从缓存中获取预处理的文本嵌入和掩码
        if text_indices is not None:
            # 根据索引选择部分固定文本（如批量推理时）
            text_embeds = self.fixed_text_embeds[text_indices]
            attention_mask = self.fixed_attention_mask[text_indices]
        else:
            # 使用全部固定文本
            text_embeds = self.fixed_text_embeds
            attention_mask = self.fixed_attention_mask
        
        # 2. 插入可学习prompt
        combined_embeds = self._insert_prompt_embeds(text_embeds)
        
        # 3. 更新注意力掩码
        batch_size = text_embeds.shape[0]
        prompt_mask = torch.ones(batch_size, self.num_prompt_tokens, 
                                dtype=attention_mask.dtype, device=attention_mask.device)
        if self.prompt_position in ["front", "middle"]:
            combined_attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)
        else:
            combined_attention_mask = torch.cat([attention_mask, prompt_mask], dim=1)
        
        # 4. 基础模型前向传播（仅计算一次，复用缓存的嵌入）
        outputs = self.base_model(
            inputs_embeds=combined_embeds,
            attention_mask=combined_attention_mask,
            return_dict=True
        )
        
        # 5. 提取特征
        return outputs.last_hidden_state.mean(dim=1)


# --------------------------
# 集成到你的主模型中
# --------------------------
class YourMainModel(nn.Module):
    def __init__(self, encoder: CachedLearnablePromptEncoder, num_classes: int):
        super().__init__()
        self.encoder = encoder  # 集成优化后的编码器
        self.classifier = nn.Linear(encoder.hidden_size, num_classes)  # 你的下游任务头

    def forward(self, text_indices: torch.Tensor = None):
        # 1. 调用编码器获取文本特征（复用缓存，速度极快）
        text_features = self.encoder(text_indices)
        # 2. 下游任务计算（如分类）
        logits = self.classifier(text_features)
        return logits


# 延续之前的模型定义
if __name__ == "__main__":
    # 初始化模型
    fixed_texts = ["Sample text 1", "Sample text 2"]
    encoder = CachedLearnablePromptEncoder(
        model_path=r"/mnt/ougy/OpenModelWeight/ClinicalBERT/",
        fixed_texts=fixed_texts,
        num_prompt_tokens=3
    )
    main_model = YourMainModel(encoder, num_classes=2)
    
    # 查看模型参数（验证prompt_embeds是否在列）
    print("模型参数列表：")
    for name, param in main_model.named_parameters():
        if "prompt_embeds" in name:
            print(f"可学习参数: {name}, 形状: {param.shape}, 是否可训练: {param.requires_grad}")
    
    # 模拟训练过程
    optimizer = torch.optim.Adam(main_model.parameters(), lr=1e-5)
    criterion = nn.CrossEntropyLoss()
    
    # 记录训练前的prompt_embeds值
    prompt_before = main_model.encoder.prompt_embeds.clone()
    
    # 模拟一次前向+反向传播
    inputs = torch.tensor([0, 1])  # 文本索引
    labels = torch.tensor([0, 1])  # 标签
    outputs = main_model(inputs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    
    # 对比训练前后的prompt_embeds
    prompt_after = main_model.encoder.prompt_embeds
    print("\n训练前后prompt_embeds是否变化:", not torch.allclose(prompt_before, prompt_after, atol=1e-6))