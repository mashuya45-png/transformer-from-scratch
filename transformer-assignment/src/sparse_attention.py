# src/sparse_attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SparseAttention(nn.Module):
    """稀疏注意力机制 - 局部窗口注意力"""

    def __init__(self, d_model, num_heads, window_size=32, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.window_size = window_size

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, x, mask=None):
        batch_size, seq_len = x.size(0), x.size(1)

        # 线性变换
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 分头
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 计算稀疏注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # 应用稀疏mask - 只关注局部窗口
        sparse_mask = self._create_sparse_mask(seq_len).to(x.device)
        scores = scores.masked_fill(sparse_mask == 0, -1e9)

        # 应用可选的外部mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)

        return self.W_o(attn_output)

    def _create_sparse_mask(self, seq_len):
        """创建局部窗口稀疏mask"""
        mask = torch.zeros(seq_len, seq_len)
        for i in range(seq_len):
            start = max(0, i - self.window_size // 2)
            end = min(seq_len, i + self.window_size // 2 + 1)
            mask[i, start:end] = 1
        return mask.unsqueeze(0).unsqueeze(0)  # 添加头和batch维度


class LinearAttention(nn.Module):
    """线性注意力机制 - 近似标准注意力但计算复杂度为O(n)"""

    def __init__(self, d_model, num_heads, feature_dim=256, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.feature_dim = feature_dim

        # 标准投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        # 特征映射（用于线性注意力）
        self.feature_map = nn.Linear(self.d_k, feature_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size, seq_len = x.size(0), x.size(1)

        # 线性变换
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 分头
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 应用特征映射
        Q = self.feature_map(Q)
        K = self.feature_map(K)

        # 线性注意力计算
        KV = torch.matmul(K.transpose(-2, -1), V)  # (batch, heads, d_k, d_k)
        Z = 1.0 / (torch.matmul(Q, K.sum(dim=2, keepdim=True).transpose(-2, -1)) + 1e-8)
        attn_output = torch.matmul(Q, KV) * Z

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)

        return self.W_o(attn_output)