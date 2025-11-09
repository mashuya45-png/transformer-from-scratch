# test_model.py
import sys
import os
# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
import torch
from model import TransformerLM


def test_transformer():
    print("Testing Transformer Model...")

    # 模型配置
    vocab_size = 100  # 测试用，实际从数据集中获取
    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512
    )

    # 测试输入
    batch_size, seq_len = 4, 32
    x = torch.randint(0, vocab_size, (batch_size, seq_len))

    # 前向传播
    with torch.no_grad():
        output = model(x)

    print(f"✓ Model created successfully!")
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {output.shape}")
    print(f"✓ Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 测试损失计算
    targets = torch.randint(0, vocab_size, (batch_size, seq_len))
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(output.view(-1, vocab_size), targets.view(-1))

    print(f"✓ Loss calculation works: {loss.item():.4f}")

    return model


if __name__ == "__main__":
    model = test_transformer()