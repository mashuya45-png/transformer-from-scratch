# src/generate.py
import torch
import torch.nn as nn
import os
from model import TransformerLM
from data_loader import get_dataloader


def generate_sample_text():
    """生成样本文本"""
    print("\n=== 样本生成实验 ===")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 获取数据加载器和词汇表
    dataloader, vocab_size = get_dataloader(batch_size=16, seq_len=64)
    dataset = dataloader.dataset

    # 创建模型
    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512
    ).to(device)

    # 检查预训练模型
    model_path = "../results/final_model.pt"
    if os.path.exists(model_path):
        print(f"加载预训练模型: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("错误: 未找到预训练模型，请先运行训练脚本")
        return None, None

    # 文本生成函数
    def generate_text(start_string, length=200, temperature=0.8):
        model.eval()
        generated = list(start_string)
        input_indices = [dataset.char_to_idx.get(ch, 0) for ch in start_string]

        with torch.no_grad():
            for i in range(length):
                input_tensor = torch.tensor(input_indices, dtype=torch.long).unsqueeze(0).to(device)
                output = model(input_tensor)
                last_logits = output[0, -1, :] / temperature
                probs = torch.nn.functional.softmax(last_logits, dim=-1)
                next_char_idx = torch.multinomial(probs, 1).item()
                next_char = dataset.idx_to_char.get(next_char_idx, '?')
                generated.append(next_char)
                input_indices.append(next_char_idx)
                input_indices = input_indices[1:]  # 保持固定长度

        return ''.join(generated)

    # 生成文本
    start_string = "ROMEO:"
    print(f"使用起始字符串: '{start_string}'")

    generated_text = generate_text(
        start_string=start_string,
        length=500,
        temperature=0.8
    )

    # 截取前50个字符用于展示
    first_50_chars = generated_text[:50]
    print(f"\n生成的文本片段（前50个字符）:")
    print(f"'{first_50_chars}'")

    # 保存结果
    with open("../results/generated_text_sample.txt", "w", encoding="utf-8") as f:
        f.write("=== 模型生成的文本样本 ===\n")
        f.write(f"起始字符串: {start_string}\n")
        f.write(f"生成长度: 500 字符\n")
        f.write(f"温度参数: 0.8\n")
        f.write(f"随机种子: 42\n\n")
        f.write("完整生成结果:\n")
        f.write(generated_text)
        f.write(f"\n\n前50个字符:\n{first_50_chars}")

    print(f"\n完整生成结果已保存到: ../results/generated_text_sample.txt")

    return generated_text, first_50_chars


if __name__ == "__main__":
    generate_sample_text()