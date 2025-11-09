# src/decoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from model import MultiHeadAttention, PositionwiseFFN, LayerNorm, SublayerConnection


class DecoderLayer(nn.Module):
    """Decoder层"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFFN(d_model, d_ff, dropout)

        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)
        self.sublayer3 = SublayerConnection(d_model, dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # 自注意力（带掩码）
        x = self.sublayer1(x, lambda x: self.self_attention(x, x, x, tgt_mask))
        # 编码器-解码器注意力
        x = self.sublayer2(x, lambda x: self.cross_attention(x, encoder_output, encoder_output, src_mask))
        # 前馈网络
        x = self.sublayer3(x, self.feed_forward)
        return x


class TransformerDecoder(nn.Module):
    """Transformer解码器"""

    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = LayerNorm(d_model)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)


def subsequent_mask(size):
    """生成后续位置掩码"""
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)
    return subsequent_mask == 0
