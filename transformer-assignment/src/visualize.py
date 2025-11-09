# src/visualize.py
import matplotlib.pyplot as plt
import numpy as np
import os


def plot_training_results(train_losses, val_losses=None, save_dir="results"):
    """绘制训练和验证损失曲线"""
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 5))

    # 绘制训练损失
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-', linewidth=2, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True)

    # 如果有验证损失，绘制验证损失
    if val_losses:
        plt.subplot(1, 2, 2)
        plt.plot(val_losses, 'r-', linewidth=2, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Validation Loss')
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_results.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 训练结果图已保存到: {save_dir}/training_results.png")


def plot_loss_comparison(loss_dict, save_path="results/loss_comparison.png"):
    """比较不同配置的损失曲线"""
    plt.figure(figsize=(10, 6))

    for label, losses in loss_dict.items():
        plt.plot(losses, linewidth=2, label=label)

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Comparison (Ablation Study)')
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 损失比较图已保存到: {save_path}")


# 测试可视化功能
if __name__ == "__main__":
    # 生成示例数据测试
    example_losses = [4.0, 3.5, 3.2, 2.9, 2.7, 2.5, 2.3, 2.1, 1.9, 1.8]
    plot_training_results(example_losses)

    # 示例比较数据
    comparison_data = {
        "Base Model": [4.0, 3.5, 3.2, 2.9, 2.7, 2.5],
        "No Positional Encoding": [4.0, 3.8, 3.6, 3.5, 3.4, 3.3],
        "Smaller Model": [4.0, 3.6, 3.3, 3.1, 2.9, 2.8]
    }
    plot_loss_comparison(comparison_data)