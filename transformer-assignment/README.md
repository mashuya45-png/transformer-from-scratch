# Transformer Language Model Assignment

基于Transformer架构的语言模型实现，在Tiny Shakespeare数据集上进行训练和评估。

## 📋 项目概述

本项目实现了一个完整的Transformer语言模型，包括：
- Transformer编码器架构
- 多头自注意力机制
- 位置编码（绝对和相对）
- 完整的训练和评估流程
- 消融实验分析
- 文本生成功能

## 🛠️ 环境要求

### 硬件要求
- **GPU**: NVIDIA GPU with ≥ 4GB VRAM (推荐)
- **内存**: ≥ 8GB RAM
- **存储**: ≥ 1GB 可用空间

### 软件要求
- Python 3.7+
- PyTorch 1.9+
- 其他依赖见 `requirements.txt`

## 🚀 快速开始

### 1. 克隆仓库
```bash
git clone https://github.com/your-username/transformer-assignment.git
cd transformer-assignment
### 2. 安装依赖
```bash
pip install -r requirements.txt
###3. 运行完整实验（推荐）
chmod +x scripts/run.sh
./scripts/run.sh
###4. 或分步运行
训练模型
python src/train.py
运行消融实验
python src/ablation_study.py
生成文本样本
python src/generate.py
###5.实验结果
所有实验结果将保存在 results/ 目录中：
training_curve.png: 训练损失曲线
ablation_study_results.png: 消融实验结果图
ablation_study_report.txt: 消融实验详细报告
generated_text_sample.txt: 模型生成的文本样本
###6.精确重现
# 设置随机种子并运行
export PYTHONHASHSEED=42
export CUDA_LAUNCH_BLOCKING=1
python src/train.py
python src/ablation_study.py
python src/generate.py

项目结构：
transformer-assignment/
├── src/                          # 源代码
│   ├── model.py                  # Transformer模型定义
│   ├── train.py                  # 训练脚本
│   ├── data_loader.py            # 数据加载和处理
│   ├── ablation_study.py         # 消融实验
│   └── generate.py               # 文本生成
├── scripts/
│   └── run_ablation.sh           # 一键运行脚本
├── results/                      # 实验结果
├── requirements.txt              # Python依赖
└── README.md                     # 项目说明

🎯 主要功能
模型架构

MultiHeadAttention: 多头自注意力机制
PositionwiseFFN: 位置前馈网络
PositionalEncoding: 正弦位置编码
RelativePositionalEncoding: 相对位置编码
TransformerBlock: Transformer编码器块

训练特性

自动下载Tiny Shakespeare数据集
学习率调度和梯度裁剪
训练和验证损失监控
模型检查点保存

实验分析

完整的消融实验框架
组件重要性分析
性能对比和可视化

📈 性能指标

在Tiny Shakespeare数据集上的基准性能：

训练损失: ~2.5-3.0
验证损失: ~2.8-3.2
参数量: ~400K
🤝 贡献

欢迎提交Issue和Pull Request来改进本项目。

📄 许可证

MIT License


