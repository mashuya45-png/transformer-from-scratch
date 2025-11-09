# test_all.py
import sys
import os

# 添加src到路径
sys.path.append('src')


def test_all():
    print("=== 开始完整测试 ===")

    # 测试数据加载
    try:
        from data_loader import test_data_loader
        test_data_loader()
        print("✓ 数据加载测试通过")
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        return False

    # 测试模型
    try:
        from model import test_model
        test_model()
        print("✓ 模型测试通过")
    except Exception as e:
        print(f"✗ 模型测试失败: {e}")
        return False

    print("=== 所有测试通过! 可以开始训练 ===")
    print("运行: python src/train.py")
    return True


if __name__ == "__main__":
    test_all()