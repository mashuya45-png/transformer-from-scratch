# src/relative_position.py
import torch
import torch.nn as nn
import math


class RelativePositionalEncoding(nn.Module):
    """相对位置编码（基于Transformer-XL和T5）"""

    def __init__(self, d_model, max_relative_distance=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_relative_distance = max_relative_distance
        self.dropout = nn.Dropout(dropout)

        # 相对位置嵌入
        self.relative_position_embeddings = nn.Embedding(2 * max_relative_distance + 1, d_model)

    def forward(self, x):
        batch_size, seq_len = x.size(0), x.size(1)

        # 生成相对位置索引
        range_vec = torch.arange(seq_len)
        range_mat = range_vec.repeat(seq_len, 1)
        distance_mat = range_mat - range_mat.transpose(0, 1)

        # 裁剪到最大相对距离
        distance_mat_clipped = torch.clamp(
            distance_mat,
            -self.max_relative_distance,
            self.max_relative_distance
        )

        # 转换为正值索引
        final_mat = distance_mat_clipped + self.max_relative_distance

        # 获取相对位置嵌入
        relative_position_embeddings = self.relative_position_embeddings(final_mat)

        # 添加到输入（广播到batch维度）
        x = x + relative_position_embeddings.unsqueeze(0)

        return self.dropout(x)


class RelativeMultiHeadAttention(nn.Module):
    """带相对位置编码的多头注意力"""

    def __init__(self, d_model, num_heads, dropout=0.1, max_relative_distance=128):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 标准注意力参数
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        # 相对位置参数
        self.relative_position_embeddings = nn.Embedding(2 * max_relative_distance + 1, self.d_k)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query, key, value, mask=None):
        batch_size, seq_len = query.size(0), query.size(1)

        # 线性变换
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 分头
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 计算注意力分数（内容相关部分）
        content_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # 计算相对位置分数
        relative_positions = self._get_relative_positions(seq_len).to(query.device)
        relative_embeddings = self.relative_position_embeddings(relative_positions)
        relative_scores = torch.matmul(Q.transpose(1, 2), relative_embeddings.transpose(-2, -1))
        relative_scores = relative_scores.transpose(1, 2)

        # 合并分数
        scores = content_scores + relative_scores

        # 应用mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # 计算注意力权重
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 应用注意力权重
        attn_output = torch.matmul(attn_weights, V)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)

        return self.W_o(attn_output)

    def _get_relative_positions(self, seq_len):
        """生成相对位置索引"""
        range_vec = torch.arange(seq_len)
        range_mat = range_vec.repeat(seq_len, 1)
        distance_mat = range_mat - range_mat.transpose(0, 1)

        # 裁剪并转换为正值索引
        distance_mat_clipped = torch.clamp(distance_mat, -128, 128)
        final_mat = distance_mat_clipped + 128

        return final_mat