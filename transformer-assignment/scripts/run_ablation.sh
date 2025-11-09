#!/bin/bash

# 设置随机种子
export PYTHONHASHSEED=42
export CUDA_LAUNCH_BLOCKING=1

echo "=== Transformer Language Model Assignment ==="
echo "随机种子: 42"

# 创建结果目录
mkdir -p results

# 安装依赖
echo "=== 安装依赖包 ==="
pip install -r requirements.txt

# 运行主训练
echo "Running main training..."
python src/train.py

# 运行消融实验
echo "Running ablation study..."
python src/ablation_study.py

# 生成文本样本
echo "=== 生成文本样本 ==="
python src/generate.py

# 运行超参数敏感性分析
echo "Running hyperparameter analysis..."
python src/fixed_hyperparam_analysis.py

echo "=== 所有实验完成 ==="
echo "结果保存在 results/ 目录中"
