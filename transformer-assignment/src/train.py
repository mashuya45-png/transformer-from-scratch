# src/train.py
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import os

# 修复导入 - 直接导入当前目录的模块
from model import TransformerLM
from data_loader import get_dataloader, get_train_val_dataloader


def evaluate(model, dataloader, criterion, device, vocab_size):
    """评估模型 - 在train.py中定义"""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            total_loss += loss.item()

    return total_loss / len(dataloader)


def plot_training_curve(train_losses, val_losses=None, save_path="../results/training_curve.png"):
    """绘制训练曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, 'b-', linewidth=2, label='Training Loss')

    if val_losses:
        plt.plot(val_losses, 'r-', linewidth=2, label='Validation Loss')
        plt.title('Training and Validation Loss Curve')
    else:
        plt.title('Training Loss Curve')

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # 确保results目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 训练曲线已保存到: {save_path}")


# 在现有 train.py 基础上添加验证功能
def add_validation_to_existing():
    """在现有训练基础上添加验证功能"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载已训练模型
    model = TransformerLM(vocab_size=10000).to(device)  # 根据实际调整
    model.load_state_dict(torch.load("../results/final_model.pt"))

    # 获取验证集
    _, val_loader, vocab_size = get_train_val_dataloader(batch_size=16, seq_len=64)

    # 评估验证集
    criterion = nn.CrossEntropyLoss()
    val_loss = evaluate(model, val_loader, criterion, device, vocab_size)
    print(f"验证集Loss: {val_loss:.4f}")

    return val_loss

def train_advanced():
    """进阶训练函数"""
    print("开始训练...")

    # 首先检查GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")

    # 配置 - 使用较小的配置进行测试
    batch_size = 16  # 减小batch_size避免内存问题
    seq_len = 64  # 减小序列长度
    d_model = 128
    num_heads = 4
    num_layers = 2
    d_ff = 512
    learning_rate = 0.001
    num_epochs = 10 # 先用3个epoch测试

    # 获取数据 - 使用简单的数据加载器（不带验证集）
    dataloader, vocab_size = get_dataloader(batch_size=batch_size, seq_len=seq_len)

    # 初始化模型并移动到设备
    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff
    ).to(device)

    # 优化器和损失函数
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    # 学习率调度 - 使用更简单的StepLR
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.95)

    criterion = nn.CrossEntropyLoss()

    print(f"设备: {device}")
    print(f"词汇表大小: {vocab_size}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 记录损失
    train_losses = []

    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        start_time = time.time()

        # 使用tqdm创建进度条
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        batch_losses = []

        for batch_idx, (x, y) in enumerate(pbar):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            batch_losses.append(loss.item())

            # 更新进度条描述，显示当前loss
            if batch_idx % 100 == 0:  # 每100个batch更新一次显示
                current_avg_loss = sum(batch_losses[-50:]) / min(len(batch_losses[-50:]), 50)
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{current_avg_loss:.4f}'
                })

                # # 提前停止测试（只训练少量batch进行验证）
                # if batch_idx > 500:  # 只训练500个batch进行测试
                #     break

        # 每个epoch结束后更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # 计算平均训练损失
        avg_train_loss = total_loss / len(dataloader)  # 如果提前停止，调整分母
        train_losses.append(avg_train_loss)

        epoch_time = time.time() - start_time

        print(f"Epoch {epoch + 1}/{num_epochs}, 训练Loss: {avg_train_loss:.4f}")
        print(f"学习率: {current_lr:.6f}, 时间: {epoch_time:.2f}s")

        # 保存检查点
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': avg_train_loss,
        }, f"../results/checkpoint_epoch_{epoch + 1}.pt")

        print(f"检查点已保存到 results/checkpoint_epoch_{epoch + 1}.pt")

    # 绘制训练曲线
    plot_training_curve(train_losses)

    # 保存最终模型
    torch.save(model.state_dict(), "../results/final_model.pt")
    print("最终模型已保存到 results/final_model.pt")

    print("训练完成!")

    return train_losses


if __name__ == "__main__":
    # 首先检查GPU
    print("=== GPU检查 ===")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print("===============")

    # 确保results目录存在
    os.makedirs("../results", exist_ok=True)

    # 运行训练
    train_losses = train_advanced()