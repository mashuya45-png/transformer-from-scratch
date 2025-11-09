# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 线性变换
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len = x.size(0), x.size(1)

        # 线性变换
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 分头
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 注意力计算
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)

        return self.W_o(attn_output)


class PositionwiseFFN(nn.Module):
    """前馈网络"""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.linear2(self.activation(self.linear1(x)))


class TransformerBlock(nn.Module):
    """Transformer块"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionwiseFFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 注意力 + 残差 + 层归一化
        attn_output = self.attention(x)
        x = self.norm1(x + self.dropout(attn_output))

        # 前馈网络 + 残差 + 层归一化
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))

        return x


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class RelativePositionalEncoding(nn.Module):
    """相对位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        # 可学习的位置偏置
        self.position_bias = nn.Parameter(torch.randn(max_len, max_len, d_model))

    def forward(self, x):
        batch_size, seq_len, d_model = x.size()

        # 获取相对位置偏置
        relative_bias = self.position_bias[:seq_len, :seq_len, :]
        return x + relative_bias.unsqueeze(0)


class TransformerLM(nn.Module):
    """使用相对位置编码的Transformer语言模型"""

    def __init__(self, vocab_size, d_model=128, num_heads=4,
                 num_layers=2, d_ff=512, dropout=0.1, use_relative_pos=False):
        super().__init__()
        self.d_model = d_model
        self.use_relative_pos = use_relative_pos

        # 嵌入层
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # 位置编码
        if use_relative_pos:
            self.pos_encoding = RelativePositionalEncoding(d_model)
        else:
            self.pos_encoding = PositionalEncoding(d_model)

        self.dropout = nn.Dropout(dropout)

        # Transformer层
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # 输出层
        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # 嵌入 + 位置编码
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)  # 这会自动选择相对或绝对位置编码
        x = self.dropout(x)

        # 通过Transformer层
        for layer in self.layers:
            x = layer(x)

        # 输出
        logits = self.output_layer(x)
        return logits


class DecoderLayer(nn.Module):
    """Decoder层"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionwiseFFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, tgt_mask=None):
        # 自注意力（需要实现因果掩码）
        batch_size, seq_len, d_model = x.shape
        if tgt_mask is None:
            # 创建因果掩码
            tgt_mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)
            tgt_mask = tgt_mask.to(x.device)

        # 需要修改MultiHeadAttention以支持mask
        self_attn = self.self_attention(x, mask=tgt_mask)
        x = self.norm1(x + self.dropout(self_attn))

        # 编码器-解码器注意力
        cross_attn = self.cross_attention(x, encoder_output, encoder_output)
        x = self.norm2(x + self.dropout(cross_attn))

        # 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        return x


class TransformerSeq2Seq(nn.Module):
    """完整的Encoder-Decoder Transformer"""

    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                 num_encoder_layers=6, num_decoder_layers=6, d_ff=2048, dropout=0.1):
        super().__init__()

        # 编码器
        self.encoder = TransformerLM(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            d_ff=d_ff,
            dropout=dropout
        )

        # 解码器
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.decoder_pos_encoding = PositionalEncoding(d_model)

        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        ])

        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # 编码器前向传播
        encoder_output = self.encoder(src)

        # 解码器前向传播
        tgt_embedded = self.decoder_embedding(tgt) * math.sqrt(self.d_model)
        tgt_embedded = self.decoder_pos_encoding(tgt_embedded)
        tgt_embedded = self.dropout(tgt_embedded)

        for layer in self.decoder_layers:
            tgt_embedded = layer(tgt_embedded, encoder_output, tgt_mask)

        output = self.output_layer(tgt_embedded)
        return output


def test_model():
    """测试模型"""
    vocab_size = 65  # 从数据加载器获取的实际大小
    model = TransformerLM(vocab_size=vocab_size)

    # 测试输入
    x = torch.randint(0, vocab_size, (2, 16))  # (batch_size, seq_len)
    output = model(x)

    print(f"✓ 模型创建成功!")
    print(f"✓ 输入形状: {x.shape}")
    print(f"✓ 输出形状: {output.shape}")
    print(f"✓ 参数量: {sum(p.numel() for p in model.parameters()):,}")

    return model


if __name__ == "__main__":
    test_model()