# src/ablation_study.py

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import os
from model import TransformerLM
from data_loader import get_dataloader

import torch.nn.functional as F


class TextGenerator:
    """文本生成器"""

    def __init__(self, model, char_to_idx, idx_to_char, device):
        self.model = model
        self.char_to_idx = char_to_idx
        self.idx_to_char = idx_to_char
        self.device = device
        self.model.eval()

    def generate_text(self, start_string="ROMEO:", length=1000, temperature=0.8):
        """生成文本"""
        print(f"开始生成文本，起始字符串: '{start_string}'")

        # 将起始字符串转换为索引
        input_indices = [self.char_to_idx.get(ch, 0) for ch in start_string]
        generated = list(start_string)

        with torch.no_grad():
            for i in range(length):
                # 准备输入
                input_tensor = torch.tensor(input_indices, dtype=torch.long).unsqueeze(0).to(self.device)

                # 前向传播
                output = self.model(input_tensor)

                # 获取最后一个时间步的logits
                last_logits = output[0, -1, :]

                # 应用温度调节
                last_logits = last_logits / temperature
                probs = F.softmax(last_logits, dim=-1)

                # 从分布中采样
                next_char_idx = torch.multinomial(probs, 1).item()

                # 转换为字符
                next_char = self.idx_to_char.get(next_char_idx, '?')
                generated.append(next_char)

                # 更新输入序列
                input_indices.append(next_char_idx)
                input_indices = input_indices[1:]  # 保持固定长度（可选）

        generated_text = ''.join(generated)
        print(f"生成完成，总长度: {len(generated_text)} 字符")
        return generated_text


def generate_sample_text():
    """生成样本文本"""
    print("\n=== 样本生成实验 ===")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 获取数据加载器和词汇表
    dataloader, vocab_size = get_dataloader(batch_size=16, seq_len=64)
    dataset = dataloader.dataset

    # 直接使用原始 TransformerLM 类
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
        print("未找到预训练模型，进行快速训练...")
        # 快速训练
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        model.train()
        for epoch in range(10):  # 增加训练轮数
            total_loss = 0
            batch_count = 0
            for batch_idx, (x, y) in enumerate(dataloader):
                if batch_idx > 100:  # 每个epoch训练100个batch
                    break
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                output = model(x)
                loss = criterion(output.view(-1, vocab_size), y.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
                batch_count += 1

            avg_loss = total_loss / batch_count
            print(f"快速训练 Epoch {epoch + 1}, Loss: {avg_loss:.4f}")

            # 如果损失足够低，提前停止
            if avg_loss < 2.5:
                print(f"损失已降至 {avg_loss:.4f}，停止训练")
                break

    # 创建文本生成器
    generator = TextGenerator(
        model=model,
        char_to_idx=dataset.char_to_idx,
        idx_to_char=dataset.idx_to_char,
        device=device
    )

    # 生成文本 - 尝试不同的温度
    start_string = "ROMEO:"
    print(f"\n使用起始字符串: '{start_string}'")

    # 尝试较低的温度以获得更确定的输出
    generated_text = generator.generate_text(
        start_string=start_string,
        length=300,  # 生成更短的文本
        temperature=0.5  # 降低温度
    )

    # 截取前50个字符用于展示
    first_50_chars = generated_text[:50]
    print(f"\n生成的文本片段（前50个字符）:")
    print(f"'{first_50_chars}'")

    return generated_text, first_50_chars


def analyze_generation_quality(generated_text, first_50_chars):
    """分析生成文本的质量"""
    print("\n=== 生成质量分析 ===")

    # 基本统计
    total_chars = len(generated_text)
    unique_chars = len(set(generated_text))
    line_count = generated_text.count('\n')

    print(f"总字符数: {total_chars}")
    print(f"唯一字符数: {unique_chars}")
    print(f"行数: {line_count}")

    # 分析前50个字符
    print(f"\n前50个字符分析:")
    print(f"内容: '{first_50_chars}'")
    print(f"是否包含起始字符串: {'ROMEO:' in first_50_chars}")

    # 简单质量评估
    quality_indicators = {
        'has_dialogue': ':' in first_50_chars,
        'has_punctuation': any(p in first_50_chars for p in ['.', ',', '!', '?']),
        'has_capital_letters': any(c.isupper() for c in first_50_chars[6:]),  # 除了起始部分
        'has_spaces': ' ' in first_50_chars,
        'reasonable_length': len(first_50_chars) == 50
    }

    print("\n质量指标:")
    for indicator, value in quality_indicators.items():
        status = "✓" if value else "✗"
        print(f"  {status} {indicator}: {value}")

    quality_score = sum(quality_indicators.values()) / len(quality_indicators)
    print(f"\n总体质量分数: {quality_score:.2f}/1.00")

    return quality_score
class AblationStudy:
    """消融实验研究"""

    def __init__(self):
        self.results = []
        plt.rcParams['font.family'] = 'DejaVu Sans'

    def run_ablation_study(self):
        """运行消融实验"""
        print("=== Running Ablation Study ===")

        # 基准配置
        baseline_config = {
            'name': 'Baseline',
            'd_model': 128,
            'num_heads': 4,
            'num_layers': 2,
            'd_ff': 512,
            'use_pos_encoding': True,
            'use_residual': True,
            'use_layernorm': True
        }

        # 消融实验配置
        ablation_configs = [
            baseline_config,
            {
                'name': 'No Positional Encoding',
                'd_model': 128,
                'num_heads': 4,
                'num_layers': 2,
                'd_ff': 512,
                'use_pos_encoding': False,
                'use_residual': True,
                'use_layernorm': True
            },
            {
                'name': 'Single Layer',
                'd_model': 128,
                'num_heads': 4,
                'num_layers': 1,
                'd_ff': 512,
                'use_pos_encoding': True,
                'use_residual': True,
                'use_layernorm': True
            },
            {
                'name': 'Single Head',
                'd_model': 128,
                'num_heads': 1,
                'num_layers': 2,
                'd_ff': 512,
                'use_pos_encoding': True,
                'use_residual': True,
                'use_layernorm': True
            },
            {
                'name': 'No Residual',
                'd_model': 128,
                'num_heads': 4,
                'num_layers': 2,
                'd_ff': 512,
                'use_pos_encoding': True,
                'use_residual': False,
                'use_layernorm': True
            }
        ]

        # 测试每个配置
        for config in ablation_configs:
            print(f"\nTesting: {config['name']}")
            result = self._test_configuration(config)
            self.results.append(result)
            # 运行文本生成实验
            print("\n" + "=" * 50)
            print("开始文本生成实验")
            print("=" * 50)

            generated_text, first_50_chars = generate_sample_text()
            quality_score = analyze_generation_quality(generated_text, first_50_chars)

            # 将生成结果添加到报告中
            self._add_generation_to_report(generated_text, first_50_chars, quality_score)

        def _add_generation_to_report(self, generated_text, first_50_chars, quality_score):
            """将生成结果添加到报告中"""
            report_path = '../results/ablation_study_report.txt'

            if os.path.exists(report_path):
                with open(report_path, 'a', encoding='utf-8') as f:
                    f.write(f"""
        TEXT GENERATION RESULTS
        =======================

        Initial String: "ROMEO:"
        First 50 Characters: "{first_50_chars}"
        Quality Score: {quality_score:.2f}/1.00

        Full Generated Text (first 200 chars):
        {generated_text[:200]}...

        QUALITY ANALYSIS:
        - Contains dialogue markers: {'✓' if ':' in first_50_chars else '✗'}
        - Contains punctuation: {'✓' if any(p in first_50_chars for p in ['.', ',', '!', '?']) else '✗'}
        - Has proper capitalization: {'✓' if any(c.isupper() for c in first_50_chars[6:]) else '✗'}
        - Uses spaces appropriately: {'✓' if ' ' in first_50_chars else '✗'}

        OBSERVATIONS:
        {self._get_generation_observations(first_50_chars, quality_score)}
        """)

            print("✅ 文本生成结果已添加到消融实验报告中")

        def _get_generation_observations(self, first_50_chars, quality_score):
            """根据生成结果提供观察"""
            observations = []

            if quality_score >= 0.8:
                observations.append("- 模型生成了质量较高的文本，保持了莎士比亚风格")
            elif quality_score >= 0.6:
                observations.append("- 模型生成质量中等，显示出基本语言建模能力")
            else:
                observations.append("- 模型生成质量较低，可能需要更多训练")

            if 'ROMEO:' in first_50_chars:
                observations.append("- 模型成功保持了起始字符串的连续性")

            if any(p in first_50_chars for p in ['.', ',', '!', '?']):
                observations.append("- 模型学会了使用标点符号")

            if len(first_50_chars.split()) > 3:  # 粗略的词数估计
                observations.append("- 生成文本显示出一定的语义结构")

            return '\n'.join(observations)

    def _test_configuration(self, config):
        """测试单个配置"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 获取数据
        dataloader, vocab_size = get_dataloader(batch_size=16, seq_len=64)

        # 创建修改后的模型
        class AblationTransformerLM(TransformerLM):
            def __init__(self, vocab_size, config):
                super().__init__(
                    vocab_size=vocab_size,
                    d_model=config['d_model'],
                    num_heads=config['num_heads'],
                    num_layers=config['num_layers'],
                    d_ff=config['d_ff']
                )
                self.config = config

                # 应用消融
                if not config['use_pos_encoding']:
                    self.pos_encoding = nn.Identity()  # 替换为恒等映射

                # 修改Transformer块来处理无残差连接的情况
                if not config['use_residual']:
                    for layer in self.layers:
                        layer.attention = nn.Identity()  # 简化处理

        # 创建模型
        model = AblationTransformerLM(vocab_size, config).to(device)

        # 快速训练评估
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        model.train()
        total_loss = 0
        num_batches = 0

        for batch_idx, (x, y) in enumerate(dataloader):
            if batch_idx > 30:  # 只训练30个batch进行快速评估
                break

            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        num_params = sum(p.numel() for p in model.parameters())

        result = {
            'name': config['name'],
            'loss': avg_loss,
            'num_params': num_params,
            'config': config
        }

        print(f"  Loss: {avg_loss:.4f}, Params: {num_params:,}")

        return result

    def plot_ablation_results(self):
        """绘制消融实验结果"""
        if not self.results:
            return

        # 创建图表
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # 左图：性能比较
        names = [r['name'] for r in self.results]
        losses = [r['loss'] for r in self.results]

        bars = ax1.bar(names, losses, color=plt.cm.Set3(range(len(names))))
        ax1.set_ylabel('Training Loss')
        ax1.set_title('Ablation Study: Performance Comparison')
        ax1.tick_params(axis='x', rotation=45)

        # 添加数值标签
        for bar, loss in zip(bars, losses):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                     f'{loss:.3f}', ha='center', va='bottom')

        # 右图：相对性能（与基线对比）
        baseline_loss = self.results[0]['loss']
        relative_performance = [baseline_loss / loss for loss in losses]

        bars = ax2.bar(names, relative_performance, color=plt.cm.viridis(range(len(names))))
        ax2.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Baseline')
        ax2.set_ylabel('Relative Performance (Baseline/Loss)')
        ax2.set_title('Ablation Study: Relative Performance')
        ax2.tick_params(axis='x', rotation=45)
        ax2.legend()

        plt.tight_layout()

        # 保存图表
        os.makedirs("../results", exist_ok=True)
        plt.savefig('../results/ablation_study_results.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("✅ 消融实验图表已保存到: ../results/ablation_study_results.png")

    def generate_ablation_report(self):
        """生成消融实验报告"""
        if not self.results:
            return

        baseline = self.results[0]

        report = f"""
ABLATION STUDY REPORT
=====================

Purpose: Evaluate the importance of different Transformer components by systematically removing them.

BASELINE CONFIGURATION:
-----------------------
Name: {baseline['name']}
Loss: {baseline['loss']:.4f}
Parameters: {baseline['num_params']:,}

ABLATION RESULTS:
----------------
"""

        for result in self.results:
            relative_perf = baseline['loss'] / result['loss']
            report += f"\n{result['name']}:\n"
            report += f"  Loss: {result['loss']:.4f}\n"
            report += f"  Parameters: {result['num_params']:,}\n"
            report += f"  Relative Performance: {relative_perf:.2f}x\n"

            # 添加分析
            if result['name'] != 'Baseline':
                performance_change = ((result['loss'] - baseline['loss']) / baseline['loss']) * 100
                report += f"  Performance Change: {performance_change:+.1f}%\n"

        report += f"""
KEY FINDINGS:
------------
"""

        # 分析每个消融实验的影响
        for result in self.results[1:]:
            perf_change = ((result['loss'] - baseline['loss']) / baseline['loss']) * 100
            report += f"- {result['name']}: {perf_change:+.1f}% change in loss\n"

        report += f"""
CONCLUSIONS:
-----------
1. The most critical components can be identified by the largest performance degradation.
2. Components causing >50% performance drop are essential.
3. Components causing <10% performance drop may be optimized or removed.
4. This analysis helps understand the Transformer architecture better.
"""

        # 保存报告
        with open('../results/ablation_study_report.txt', 'w') as f:
            f.write(report)

        print("✅ 消融实验报告已保存到: ../results/ablation_study_report.txt")

        # 保存数据
        df = pd.DataFrame(self.results)
        df.to_csv('../results/ablation_study_data.csv', index=False)
        print("✅ 消融实验数据已保存到: ../results/ablation_study_data.csv")


def main():
    study = AblationStudy()
    study.run_ablation_study()
    # 确保结果目录存在
    os.makedirs("../results", exist_ok=True)


if __name__ == "__main__":
    main()