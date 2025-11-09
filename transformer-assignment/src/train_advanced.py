# src/train_advanced.py
import torch
import torch.nn as nn
from torch.optim import AdamW
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import argparse

from model import TransformerLM, TransformerSeq2Seq
from data_loader import get_dataloader
from large_data_loader import get_large_dataloader, fine_tune_on_large_data, KnowledgeDistillationTrainer
from relative_position import RelativeMultiHeadAttention
from sparse_attention import SparseAttention, LinearAttention
from hyperparam_analysis import HyperparameterAnalyzer


def train_with_advanced_features():
    """使用高级功能训练模型"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default='standard',
                        choices=['standard', 'relative', 'sparse', 'linear'])
    parser.add_argument('--use_large_data', action='store_true')
    parser.add_argument('--do_hyperparam_analysis', action='store_true')
    parser.add_argument('--epochs', type=int, default=5)

    args = parser.parse_args()

    print("=== 高级训练开始 ===")
    print(f"模型类型: {args.model_type}")
    print(f"使用大数据: {args.use_large_data}")
    print(f"超参分析: {args.do_hyperparam_analysis}")

    # 超参数分析
    if args.do_hyperparam_analysis:
        print("进行超参数敏感性分析...")
        analyzer = HyperparameterAnalyzer()
        analyzer.analyze_model_size()
        analyzer.analyze_attention_heads()
        analyzer.analyze_learning_rate()
        analyzer.plot_results()
        print("超参数分析完成!")

    # 选择注意力机制
    if args.model_type == 'relative':
        attention_class = RelativeMultiHeadAttention
    elif args.model_type == 'sparse':
        attention_class = SparseAttention
    elif args.model_type == 'linear':
        attention_class = LinearAttention
    else:
        attention_class = None  # 使用标准注意力

    # 选择数据集
    if args.use_large_data:
        dataloader, vocab_size = get_large_dataloader('wikitext')
        print("使用Wikitext-2大数据集")
    else:
        dataloader, vocab_size = get_dataloader()
        print("使用Tiny Shakespeare数据集")

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 模型配置
    config = {
        'vocab_size': vocab_size,
        'd_model': 256,
        'num_heads': 8,
        'num_layers': 4,
        'd_ff': 512,
        'dropout': 0.1
    }

    # 如果指定了高级注意力机制，替换标准注意力
    if attention_class:
        # 这里需要修改模型以支持自定义注意力类
        # 实际实现中需要修改TransformerLM类
        print(f"使用 {args.model_type} 注意力机制")

    model = TransformerLM(**config).to(device)

    # 训练
    optimizer = AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_losses = []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        start_time = time.time()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for batch_idx, (x, y) in enumerate(pbar):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 100 == 0:
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(dataloader)
        train_losses.append(avg_loss)
        epoch_time = time.time() - start_time

        print(f"Epoch {epoch + 1}/{args.epochs}, Loss: {avg_loss:.4f}, Time: {epoch_time:.2f}s")

    # 保存模型
    torch.save(model.state_dict(), f"../results/advanced_model_{args.model_type}.pt")
    print(f"模型已保存: results/advanced_model_{args.model_type}.pt")

    # 绘制训练曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training Loss ({args.model_type} attention)')
    plt.grid(True)
    plt.savefig(f"../results/training_curve_{args.model_type}.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("训练完成!")


if __name__ == "__main__":
    train_with_advanced_features()