# src/final_validation.py

import torch
import torch.nn as nn
import math
import os
from plot_utils import create_validation_plot_english


def final_validation():
    """最终的验证脚本，使用英文绘图避免字体问题"""
    print("=== 最终验证 ===")

    # 设置路径
    model_path = "/opt/data/private/msy/trans/results/final_model.pt"
    data_path = "/opt/data/private/msy/trans/transformer-assignment/data/tiny_shakespeare.txt"

    # 检查文件
    if not all(os.path.exists(p) for p in [model_path, data_path]):
        print("❌ 缺少必要文件")
        return None

    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 读取数据并构建词汇表
    with open(data_path, 'r', encoding='utf-8') as f:
        full_text = f.read()

    # 使用完整数据集构建词汇表
    chars = sorted(list(set(full_text)))
    vocab_size = len(chars)
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}

    print(f"词汇表大小: {vocab_size}")

    # 验证集（最后10%）
    split_idx = int(len(full_text) * 0.9)
    val_text = full_text[split_idx:]
    val_data = torch.tensor([char_to_idx.get(ch, 0) for ch in val_text], dtype=torch.long)

    # 创建数据加载器
    seq_len, batch_size = 64, 16

    class ValDataset(torch.utils.data.Dataset):
        def __init__(self, data, seq_len):
            self.data = data
            self.seq_len = seq_len

        def __len__(self):
            return len(self.data) - self.seq_len

        def __getitem__(self, idx):
            x = self.data[idx:idx + self.seq_len]
            y = self.data[idx + 1:idx + self.seq_len + 1]
            return x, y

    val_dataset = ValDataset(val_data, seq_len)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 加载模型
    from model import TransformerLM

    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("✅ 模型加载成功")

    # 验证评估
    criterion = nn.CrossEntropyLoss()
    total_loss, num_batches = 0, 0

    print("开始验证评估...")
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= 50:  # 限制batch数量
                break
            x, y = x.to(device), y.to(device)
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    perplexity = math.exp(avg_loss)

    print(f"\n验证Loss: {avg_loss:.4f}")
    print(f"困惑度: {perplexity:.2f}")

    # 创建验证曲线（使用英文避免字体问题）
    plot_path = create_validation_plot_english(avg_loss)

    # 保存结果
    results_dir = "/opt/data/private/msy/trans/results"
    with open(os.path.join(results_dir, "final_results.txt"), 'w') as f:
        f.write(f"Validation Loss: {avg_loss:.4f}\n")
        f.write(f"Perplexity: {perplexity:.2f}\n")
        f.write(f"Vocabulary Size: {vocab_size}\n")

    print("🎉 验证完成！")
    return avg_loss, perplexity


if __name__ == "__main__":
    final_validation()