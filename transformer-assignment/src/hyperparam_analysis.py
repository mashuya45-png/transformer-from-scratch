# src/hyperparam_analysis.py
import torch
import json
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from model import TransformerLM
from data_loader import get_dataloader


class HyperparameterAnalyzer:
    """超参数敏感性分析"""

    def __init__(self):
        self.results = []

    def analyze_model_size(self):
        """分析不同模型规模的影响"""
        configs = [
            {'d_model': 64, 'num_layers': 1, 'num_heads': 2, 'd_ff': 128, 'label': 'Tiny'},
            {'d_model': 128, 'num_layers': 2, 'num_heads': 4, 'd_ff': 256, 'label': 'Small'},
            {'d_model': 256, 'num_layers': 4, 'num_heads': 8, 'd_ff': 512, 'label': 'Medium'},
            {'d_model': 512, 'num_layers': 6, 'num_heads': 8, 'd_ff': 1024, 'label': 'Large'},
        ]

        print("=== 模型规模敏感性分析 ===")
        for config in tqdm(configs):
            result = self._train_single_config(config, epochs=2)
            self.results.append(result)

    def analyze_attention_heads(self):
        """分析注意力头数的影响"""
        base_config = {'d_model': 128, 'num_layers': 2, 'd_ff': 256}

        for num_heads in [1, 2, 4, 8, 16]:
            config = base_config.copy()
            config['num_heads'] = num_heads
            config['label'] = f'{num_heads} heads'

            # 确保头数能被d_model整除
            if 128 % num_heads == 0:
                result = self._train_single_config(config, epochs=2)
                self.results.append(result)

    def analyze_learning_rate(self):
        """分析学习率的影响"""
        base_config = {'d_model': 128, 'num_layers': 2, 'num_heads': 4, 'd_ff': 256}

        for lr in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]:
            config = base_config.copy()
            config['learning_rate'] = lr
            config['label'] = f'LR {lr}'

            result = self._train_single_config(config, epochs=2)
            self.results.append(result)

    def _train_single_config(self, config, epochs=2):
        """训练单个配置"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 获取数据
        dataloader, vocab_size = get_dataloader(
            batch_size=config.get('batch_size', 16),
            seq_len=config.get('seq_len', 64)
        )

        # 初始化模型
        model = TransformerLM(
            vocab_size=vocab_size,
            d_model=config['d_model'],
            num_heads=config['num_heads'],
            num_layers=config['num_layers'],
            d_ff=config['d_ff']
        ).to(device)

        # 优化器
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-3)
        )
        criterion = torch.nn.CrossEntropyLoss()

        # 训练一个epoch获取性能指标
        model.train()
        total_loss = 0
        start_time = time.time()

        for batch_idx, (x, y) in enumerate(dataloader):
            if batch_idx > 100:  # 只训练100个batch进行快速评估
                break

            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        training_time = time.time() - start_time
        avg_loss = total_loss / min(len(dataloader), 100)

        # 计算模型参数数量
        num_params = sum(p.numel() for p in model.parameters())

        result = {
            'config': config,
            'avg_loss': avg_loss,
            'training_time': training_time,
            'num_params': num_params,
            'label': config.get('label', 'Unknown')
        }

        print(f"Config: {config['label']}, Loss: {avg_loss:.4f}, Params: {num_params:,}, Time: {training_time:.2f}s")

        return result

    def plot_results(self):
        """绘制分析结果"""
        if not self.results:
            print("没有结果可绘制")
            return

        # 转换为DataFrame
        df = pd.DataFrame(self.results)

        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 参数量 vs Loss
        axes[0, 0].scatter(df['num_params'], df['avg_loss'])
        axes[0, 0].set_xlabel('参数数量')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('模型规模 vs 性能')
        for i, row in df.iterrows():
            axes[0, 0].annotate(row['label'], (row['num_params'], row['avg_loss']))

        # 2. 训练时间 vs Loss
        axes[0, 1].scatter(df['training_time'], df['avg_loss'])
        axes[0, 1].set_xlabel('训练时间 (秒)')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('训练效率 vs 性能')

        # 3. 不同配置的Loss比较
        labels = [r['label'] for r in self.results]
        losses = [r['avg_loss'] for r in self.results]
        axes[1, 0].bar(labels, losses)
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('不同配置的性能比较')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # 4. 参数效率
        param_efficiency = [r['num_params'] / (r['avg_loss'] + 1e-8) for r in self.results]
        axes[1, 1].bar(labels, param_efficiency)
        axes[1, 1].set_ylabel('参数效率 (Params/Loss)')
        axes[1, 1].set_title('参数效率比较')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig('../results/hyperparam_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 保存详细结果
        with open('../results/hyperparam_results.json', 'w') as f:
            json.dump(self.results, f, indent=2)

        print("分析结果已保存到 results/hyperparam_analysis.png 和 results/hyperparam_results.json")


def main():
    analyzer = HyperparameterAnalyzer()
    analyzer.analyze_model_size()
    analyzer.analyze_attention_heads()
    analyzer.analyze_learning_rate()
    analyzer.plot_results()


if __name__ == "__main__":
    main()
    