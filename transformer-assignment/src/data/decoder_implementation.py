# src/decoder_implementation.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DecoderLayer(nn.Module):
    """Transformer Decoder Layer"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        # 自注意力层（带因果掩码）
        self.self_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # 编码器-解码器注意力层
        self.cross_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, tgt_mask=None, memory_mask=None):
        # 自注意力（带因果掩码）
        attn_output, _ = self.self_attention(x, x, x, attn_mask=tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # 编码器-解码器注意力
        cross_attn_output, _ = self.cross_attention(x, encoder_output, encoder_output, attn_mask=memory_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))

        # 前馈网络
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))

        return x


class TransformerDecoder(nn.Module):
    """完整的Transformer Decoder"""

    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6, d_ff=2048, dropout=0.1, max_seq_len=5000):
        super().__init__()
        self.d_model = d_model

        # 词嵌入
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # 位置编码
        self.pos_encoding = self._create_positional_encoding(max_seq_len, d_model)

        # Decoder层
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # 输出层
        self.output_layer = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def _create_positional_encoding(self, max_len, d_model):
        """创建位置编码"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        return pe

    def _create_causal_mask(self, seq_len):
        """创建因果掩码（防止看到未来信息）"""
        mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)
        return mask

    def forward(self, tgt, encoder_output, tgt_mask=None, memory_mask=None):
        # 嵌入和位置编码
        tgt_embedded = self.token_embedding(tgt) * math.sqrt(self.d_model)
        seq_len = tgt.size(1)

        # 添加位置编码
        tgt_embedded = tgt_embedded + self.pos_encoding[:seq_len, :].transpose(0, 1)
        x = self.dropout(tgt_embedded)

        # 转置以适应PyTorch的MultiheadAttention
        x = x.transpose(0, 1)  # [seq_len, batch_size, d_model]
        if encoder_output is not None:
            encoder_output = encoder_output.transpose(0, 1)

        # 创建因果掩码（如果未提供）
        if tgt_mask is None:
            tgt_mask = self._create_causal_mask(seq_len).to(x.device)

        # 通过Decoder层
        for layer in self.layers:
            x = layer(x, encoder_output, tgt_mask, memory_mask)

        # 转置回来并输出
        x = x.transpose(0, 1)  # [batch_size, seq_len, d_model]
        output = self.output_layer(x)

        return output


class TransformerSeq2Seq(nn.Module):
    """完整的Encoder-Decoder Transformer模型"""

    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                 num_encoder_layers=6, num_decoder_layers=6, d_ff=2048, dropout=0.1):
        super().__init__()

        # 编码器（使用你现有的TransformerLM）
        self.encoder = TransformerLM(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            d_ff=d_ff,
            dropout=dropout
        )

        # 解码器
        self.decoder = TransformerDecoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_decoder_layers,
            d_ff=d_ff,
            dropout=dropout
        )

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        # 编码器前向传播
        encoder_output = self.encoder(src)

        # 解码器前向传播
        decoder_output = self.decoder(tgt, encoder_output, tgt_mask, memory_mask)

        return decoder_output


def test_decoder():
    """测试Decoder实现"""
    print("=== Testing Transformer Decoder ===")

    # 参数
    vocab_size = 1000
    d_model = 512
    num_heads = 8
    num_layers = 6
    batch_size = 2
    seq_len = 10

    # 创建模型
    decoder = TransformerDecoder(vocab_size, d_model, num_heads, num_layers)

    # 测试输入
    tgt = torch.randint(0, vocab_size, (batch_size, seq_len))
    encoder_output = torch.randn(batch_size, seq_len, d_model)

    # 前向传播
    output = decoder(tgt, encoder_output)

    print(f"✅ Decoder创建成功!")
    print(f"输入形状: {tgt.shape}")
    print(f"编码器输出形状: {encoder_output.shape}")
    print(f"解码器输出形状: {output.shape}")
    print(f"参数量: {sum(p.numel() for p in decoder.parameters()):,}")

    return decoder


if __name__ == "__main__":
    test_decoder()