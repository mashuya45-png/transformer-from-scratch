# src/fixed_hyperparam_analysis.py

import torch
import json
import time
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from model import TransformerLM
from data_loader import get_dataloader


class FixedHyperparameterAnalyzer:
    """修复的超参数敏感性分析"""

    def __init__(self):
        self.results = []
        # 设置matplotlib使用英文避免字体问题
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['font.size'] = 10

    def analyze_model_size(self):
        """分析不同模型规模的影响"""
        configs = [
            {'d_model': 64, 'num_layers': 1, 'num_heads': 2, 'd_ff': 128, 'label': 'Tiny'},
            {'d_model': 128, 'num_layers': 2, 'num_heads': 4, 'd_ff': 256, 'label': 'Small'},
            {'d_model': 256, 'num_layers': 4, 'num_heads': 8, 'd_ff': 512, 'label': 'Medium'},
            {'d_model': 512, 'num_layers': 6, 'num_heads': 8, 'd_ff': 1024, 'label': 'Large'},
        ]

        print("=== Model Size Sensitivity Analysis ===")
        for config in tqdm(configs):
            result = self._train_single_config(config, epochs=2)
            self.results.append(result)

    def analyze_attention_heads(self):
        """分析注意力头数的影响"""
        base_config = {'d_model': 128, 'num_layers': 2, 'd_ff': 256}

        for num_heads in [1, 2, 4, 8, 16]:
            config = base_config.copy()
            config['num_heads'] = num_heads
            config['label'] = f'{num_heads} Heads'

            # 确保头数能被d_model整除
            if 128 % num_heads == 0:
                result = self._train_single_config(config, epochs=2)
                self.results.append(result)

    def analyze_learning_rate(self):
        """分析学习率的影响"""
        base_config = {'d_model': 128, 'num_layers': 2, 'num_heads': 4, 'd_ff': 256}

        learning_rates = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
        for lr in learning_rates:
            config = base_config.copy()
            config['learning_rate'] = lr
            config['label'] = f'LR {lr:.0e}'

            result = self._train_single_config(config, epochs=2)
            self.results.append(result)

    def analyze_ffn_dimension(self):
        """分析FFN维度的影响"""
        base_config = {'d_model': 128, 'num_layers': 2, 'num_heads': 4}

        ffn_dims = [128, 256, 512, 1024, 2048]
        for d_ff in ffn_dims:
            config = base_config.copy()
            config['d_ff'] = d_ff
            config['label'] = f'FFN {d_ff}'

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
            lr=config.get('learning_rate', 1e-3),
            weight_decay=config.get('weight_decay', 0.01)
        )
        criterion = torch.nn.CrossEntropyLoss()

        # 训练一个epoch获取性能指标
        model.train()
        total_loss = 0
        start_time = time.time()
        num_batches = 0

        for batch_idx, (x, y) in enumerate(dataloader):
            if batch_idx > 50:  # 只训练50个batch进行快速评估
                break

            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        training_time = time.time() - start_time
        avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')

        # 计算模型参数数量
        num_params = sum(p.numel() for p in model.parameters())

        result = {
            'config': config,
            'avg_loss': avg_loss,
            'training_time': training_time,
            'num_params': num_params,
            'label': config.get('label', 'Unknown'),
            'params_millions': num_params / 1e6
        }

        print(
            f"Config: {config['label']:15} | Loss: {avg_loss:.4f} | Params: {num_params / 1e6:6.2f}M | Time: {training_time:.2f}s")

        return result

    def plot_results(self):
        """绘制分析结果"""
        if not self.results:
            print("No results to plot")
            return

        # 转换为DataFrame
        df = pd.DataFrame(self.results)

        # 确保结果目录存在
        os.makedirs("../results", exist_ok=True)

        # 创建更清晰的图表
        self._create_model_size_plot(df)
        self._create_attention_heads_plot(df)
        self._create_learning_rate_plot(df)
        self._create_comprehensive_plot(df)

        # 保存详细结果
        with open('../results/hyperparam_results.json', 'w') as f:
            # 转换numpy类型为Python原生类型
            json_results = []
            for result in self.results:
                json_result = {
                    'label': result['label'],
                    'avg_loss': float(result['avg_loss']),
                    'training_time': float(result['training_time']),
                    'num_params': int(result['num_params']),
                    'params_millions': float(result['params_millions']),
                    'config': result['config']
                }
                json_results.append(json_result)
            json.dump(json_results, f, indent=2)

        print("Analysis results saved to results/hyperparam_analysis.png and results/hyperparam_results.json")

    def _create_model_size_plot(self, df):
        """创建模型规模分析图"""
        model_size_data = df[df['label'].isin(['Tiny', 'Small', 'Medium', 'Large'])].copy()

        if len(model_size_data) == 0:
            return

        model_size_data = model_size_data.sort_values('num_params')

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 左图：参数量 vs Loss
        colors = plt.cm.viridis(np.linspace(0, 1, len(model_size_data)))
        scatter = ax1.scatter(model_size_data['params_millions'],
                              model_size_data['avg_loss'],
                              c=colors, s=200, alpha=0.7)

        # 添加标签
        for i, row in model_size_data.iterrows():
            ax1.annotate(row['label'],
                         (row['params_millions'], row['avg_loss']),
                         xytext=(5, 5), textcoords='offset points',
                         fontsize=10, fontweight='bold')

        ax1.set_xlabel('Number of Parameters (Millions)')
        ax1.set_ylabel('Training Loss')
        ax1.set_title('Model Size vs Performance')
        ax1.grid(True, alpha=0.3)

        # 右图：训练时间 vs Loss
        ax2.scatter(model_size_data['training_time'],
                    model_size_data['avg_loss'],
                    c=colors, s=200, alpha=0.7)

        for i, row in model_size_data.iterrows():
            ax2.annotate(row['label'],
                         (row['training_time'], row['avg_loss']),
                         xytext=(5, 5), textcoords='offset points',
                         fontsize=10, fontweight='bold')

        ax2.set_xlabel('Training Time (seconds)')
        ax2.set_ylabel('Training Loss')
        ax2.set_title('Training Efficiency vs Performance')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('../results/model_size_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _create_attention_heads_plot(self, df):
        """创建注意力头分析图"""
        heads_data = df[df['label'].str.contains('Heads')].copy()

        if len(heads_data) == 0:
            return

        # 提取头数
        heads_data['num_heads'] = heads_data['label'].str.extract('(\d+)').astype(int)
        heads_data = heads_data.sort_values('num_heads')

        plt.figure(figsize=(10, 6))

        # 创建条形图
        bars = plt.bar(range(len(heads_data)), heads_data['avg_loss'],
                       color=plt.cm.Set3(np.linspace(0, 1, len(heads_data))))

        # 添加数值标签
        for i, (bar, loss) in enumerate(zip(bars, heads_data['avg_loss'])):
            plt.text(i, loss + 0.01, f'{loss:.3f}',
                     ha='center', va='bottom', fontweight='bold')

        plt.xlabel('Number of Attention Heads')
        plt.ylabel('Training Loss')
        plt.title('Attention Heads vs Performance')
        plt.xticks(range(len(heads_data)), heads_data['num_heads'])
        plt.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('../results/attention_heads_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _create_learning_rate_plot(self, df):
        """创建学习率分析图"""
        lr_data = df[df['label'].str.contains('LR')].copy()

        if len(lr_data) == 0:
            return

        # 提取学习率
        lr_data['learning_rate'] = lr_data['config'].apply(lambda x: x.get('learning_rate', 0))
        lr_data = lr_data.sort_values('learning_rate')

        plt.figure(figsize=(10, 6))

        # 使用对数x轴
        plt.semilogx(lr_data['learning_rate'], lr_data['avg_loss'], 'o-',
                     linewidth=3, markersize=10, markerfacecolor='red')

        # 添加数值标签
        for lr, loss in zip(lr_data['learning_rate'], lr_data['avg_loss']):
            plt.annotate(f'{loss:.3f}', (lr, loss),
                         xytext=(0, 10), textcoords='offset points',
                         ha='center', fontweight='bold')

        plt.xlabel('Learning Rate (log scale)')
        plt.ylabel('Training Loss')
        plt.title('Learning Rate Sensitivity Analysis')
        plt.grid(True, alpha=0.3)

        # 标记最佳学习率
        best_idx = lr_data['avg_loss'].idxmin()
        best_lr = lr_data.loc[best_idx, 'learning_rate']
        best_loss = lr_data.loc[best_idx, 'avg_loss']

        plt.axvline(best_lr, color='red', linestyle='--', alpha=0.7)
        plt.annotate(f'Best LR: {best_lr:.0e}\nLoss: {best_loss:.3f}',
                     (best_lr, best_loss),
                     xytext=(10, 30), textcoords='offset points',
                     arrowprops=dict(arrowstyle='->', color='red'),
                     fontweight='bold', color='red')

        plt.tight_layout()
        plt.savefig('../results/learning_rate_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _create_comprehensive_plot(self, df):
        """创建综合分析图"""
        plt.figure(figsize=(15, 10))

        # 1. 参数量 vs Loss (所有配置)
        plt.subplot(2, 2, 1)
        colors = plt.cm.plasma(np.linspace(0, 1, len(df)))
        scatter = plt.scatter(df['params_millions'], df['avg_loss'],
                              c=colors, s=150, alpha=0.7)

        for i, row in df.iterrows():
            plt.annotate(row['label'],
                         (row['params_millions'], row['avg_loss']),
                         xytext=(5, 5), textcoords='offset points',
                         fontsize=8)

        plt.xlabel('Parameters (Millions)')
        plt.ylabel('Loss')
        plt.title('All Configurations: Size vs Performance')
        plt.grid(True, alpha=0.3)

        # 2. 训练时间 vs Loss
        plt.subplot(2, 2, 2)
        plt.scatter(df['training_time'], df['avg_loss'],
                    c=colors, s=150, alpha=0.7)

        for i, row in df.iterrows():
            plt.annotate(row['label'],
                         (row['training_time'], row['avg_loss']),
                         xytext=(5, 5), textcoords='offset points',
                         fontsize=8)

        plt.xlabel('Training Time (s)')
        plt.ylabel('Loss')
        plt.title('All Configurations: Time vs Performance')
        plt.grid(True, alpha=0.3)

        # 3. 性能比较条形图
        plt.subplot(2, 2, 3)
        # 按性能排序
        df_sorted = df.sort_values('avg_loss')
        bars = plt.bar(range(len(df_sorted)), df_sorted['avg_loss'],
                       color=plt.cm.viridis(np.linspace(0, 1, len(df_sorted))))

        plt.xlabel('Configuration')
        plt.ylabel('Loss')
        plt.title('Performance Comparison (Sorted)')
        plt.xticks(range(len(df_sorted)), df_sorted['label'], rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')

        # 4. 参数效率
        plt.subplot(2, 2, 4)
        param_efficiency = df_sorted['params_millions'] / (df_sorted['avg_loss'] + 1e-8)
        bars = plt.bar(range(len(df_sorted)), param_efficiency,
                       color=plt.cm.cool(np.linspace(0, 1, len(df_sorted))))

        plt.xlabel('Configuration')
        plt.ylabel('Parameter Efficiency (Params/Loss)')
        plt.title('Parameter Efficiency Comparison')
        plt.xticks(range(len(df_sorted)), df_sorted['label'], rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('../results/comprehensive_hyperparam_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

    def generate_analysis_report(self):
        """生成分析报告"""
        if not self.results:
            return

        # 找到最佳配置
        best_config = min(self.results, key=lambda x: x['avg_loss'])
        worst_config = max(self.results, key=lambda x: x['avg_loss'])

        report = f"""
HYPERPARAMETER SENSITIVITY ANALYSIS REPORT
==========================================

SUMMARY:
--------
Total configurations tested: {len(self.results)}
Best configuration: {best_config['label']}
Worst configuration: {worst_config['label']}

BEST CONFIGURATION DETAILS:
--------------------------
Label: {best_config['label']}
Loss: {best_config['avg_loss']:.4f}
Parameters: {best_config['num_params']:,}
Training Time: {best_config['training_time']:.2f}s
Configuration: {json.dumps(best_config['config'], indent=2)}

PERFORMANCE RANGE:
-----------------
Minimum Loss: {best_config['avg_loss']:.4f}
Maximum Loss: {worst_config['avg_loss']:.4f}
Range: {worst_config['avg_loss'] - best_config['avg_loss']:.4f}

DETAILED RESULTS:
----------------
"""

        # 按性能排序
        sorted_results = sorted(self.results, key=lambda x: x['avg_loss'])

        for i, result in enumerate(sorted_results, 1):
            report += f"\n{i:2d}. {result['label']:15} | Loss: {result['avg_loss']:.4f} | Params: {result['num_params'] / 1e6:6.2f}M | Time: {result['training_time']:.2f}s\n"

        report += f"""

OBSERVATIONS:
------------
1. The analysis tested various model configurations for sensitivity.
2. Performance was measured by training loss after limited training.
3. Parameter counts range from {min(r['num_params'] for r in self.results):,} to {max(r['num_params'] for r in self.results):,}.
4. Training times range from {min(r['training_time'] for r in self.results):.2f}s to {max(r['training_time'] for r in self.results):.2f}s.

CONCLUSIONS:
-----------
- Best performance was achieved with: {best_config['label']}
- Consider trade-offs between model size, training time, and performance.
- Further tuning of the best configuration is recommended.
"""

        # 保存报告
        with open('../results/hyperparam_analysis_report.txt', 'w') as f:
            f.write(report)

        print(f"✅ Analysis report saved to: ../results/hyperparam_analysis_report.txt")


def main():
    analyzer = FixedHyperparameterAnalyzer()

    print("Starting Hyperparameter Sensitivity Analysis...")
    print("This will test multiple model configurations.")
    print("Each configuration will be trained for a short time to assess performance.\n")

    analyzer.analyze_model_size()
    analyzer.analyze_attention_heads()
    analyzer.analyze_learning_rate()
    analyzer.analyze_ffn_dimension()

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

    analyzer.plot_results()
    analyzer.generate_analysis_report()

    print("\nAll results saved to the 'results' directory.")


if __name__ == "__main__":
    main()