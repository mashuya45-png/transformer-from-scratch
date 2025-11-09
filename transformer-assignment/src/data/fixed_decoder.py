# src/fixed_decoder.py

import torch
import torch.nn as nn


class FixedMultiHeadAttention(nn.Module):
    """修复的MultiHeadAttention，支持mask"""

    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, query, key=None, value=None, mask=None):
        if key is None:
            key = query
        if value is None:
            value = key

        batch_size, seq_len = query.size(0), query.size(1)

        # 线性变换
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 分头
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 注意力计算
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 应用mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)

        return self.W_o(attn_output)


class FixedDecoderLayer(nn.Module):
    """修复的Decoder层"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attention = FixedMultiHeadAttention(d_model, num_heads)
        self.cross_attention = FixedMultiHeadAttention(d_model, num_heads)
        self.ffn = PositionwiseFFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _create_causal_mask(self, seq_len, device):
        """创建因果掩码"""
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        return mask.bool().to(device)

    def forward(self, x, encoder_output, tgt_mask=None):
        batch_size, seq_len, d_model = x.shape

        # 自注意力（带因果掩码）
        if tgt_mask is None:
            tgt_mask = self._create_causal_mask(seq_len, x.device)

        self_attn = self.self_attention(x, mask=tgt_mask)
        x = self.norm1(x + self.dropout(self_attn))

        # 编码器-解码器注意力
        cross_attn = self.cross_attention(x, encoder_output, encoder_output)
        x = self.norm2(x + self.dropout(cross_attn))

        # 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        return x