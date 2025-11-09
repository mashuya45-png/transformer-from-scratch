# src/find_generated_files.py

import os
import glob


def find_all_results():
    """查找所有生成的结果文件"""
    print("=== 查找所有生成的文件 ===")

    # 可能的目录路径
    possible_paths = [
        "/opt/data/private/msy/trans/transformer-assignment/results",
        "/opt/data/private/msy/trans/results",
        "./results",
        "../results",
        "results"
    ]

    found_files = {}

    for path in possible_paths:
        if os.path.exists(path):
            print(f"\n✅ 找到目录: {path}")
            files = os.listdir(path)
            found_files[path] = files
            print(f"   包含 {len(files)} 个文件:")
            for file in sorted(files):
                file_path = os.path.join(path, file)
                file_size = os.path.getsize(file_path) / 1024  # KB
                print(f"   - {file} ({file_size:.1f} KB)")
        else:
            print(f"❌ 目录不存在: {path}")

    return found_files


def create_file_map():
    """创建文件位置映射"""
    print("\n=== 创建文件位置映射 ===")

    # 查找所有可能的文件模式
    file_patterns = [
        "*ablation*",
        "*hyperparam*",
        "*validation*",
        "*training*",
        "*results*",
        "*checkpoint*",
        "*.png",
        "*.txt",
        "*.json",
        "*.csv"
    ]

    file_map = {}

    for pattern in file_patterns:
        # 在当前目录和父目录中搜索
        search_paths = [
            ".",
            "..",
            "../results",
            "./results",
            "/opt/data/private/msy/trans/transformer-assignment/results",
            "/opt/data/private/msy/trans/results"
        ]

        for search_path in search_paths:
            full_pattern = os.path.join(search_path, pattern)
            matches = glob.glob(full_pattern)

            for match in matches:
                if os.path.isfile(match):
                    file_size = os.path.getsize(match) / 1024
                    file_map[os.path.basename(match)] = {
                        'path': match,
                        'size_kb': file_size,
                        'type': match.split('.')[-1]
                    }

    # 输出文件映射
    print("\n找到的文件:")
    print("-" * 80)
    print(f"{'文件名':<30} {'路径':<40} {'大小':<8}")
    print("-" * 80)

    for filename, info in sorted(file_map.items()):
        print(f"{filename:<30} {info['path']:<40} {info['size_kb']:.1f} KB")

    return file_map


def check_specific_files():
    """检查特定的关键文件"""
    print("\n=== 检查关键文件 ===")

    key_files = [
        "ablation_study_results.png",
        "ablation_study_report.txt",
        "ablation_study_data.csv",
        "validation_curve.png",
        "training_curve.png",
        "hyperparam_analysis.png",
        "final_model.pt"
    ]

    missing_files = []
    found_files = []

    for file in key_files:
        # 在多个可能的位置查找
        possible_locations = [
            f"./{file}",
            f"../{file}",
            f"./results/{file}",
            f"../results/{file}",
            f"/opt/data/private/msy/trans/transformer-assignment/results/{file}",
            f"/opt/data/private/msy/trans/results/{file}"
        ]

        found = False
        for location in possible_locations:
            if os.path.exists(location):
                size = os.path.getsize(location) / 1024
                print(f"✅ {file} - {location} ({size:.1f} KB)")
                found_files.append((file, location, size))
                found = True
                break

        if not found:
            print(f"❌ {file} - 未找到")
            missing_files.append(file)

    return found_files, missing_files


def create_navigation_guide():
    """创建导航指南"""
    print("\n=== 文件导航指南 ===")

    current_dir = os.getcwd()
    print(f"当前目录: {current_dir}")

    # 尝试常见的导航命令
    navigation_commands = [
        "cd /opt/data/private/msy/trans/transformer-assignment",
        "cd ..",
        "cd results",
        "ls -la",
        "find . -name \"*ablation*\" -type f",
        "find . -name \"*.png\" -type f"
    ]

    print("\n建议的导航命令:")
    for cmd in navigation_commands:
        print(f"  {cmd}")


if __name__ == "__main__":
    # 查找所有文件
    found_dirs = find_all_results()

    # 创建文件映射
    file_map = create_file_map()

    # 检查关键文件
    found_files, missing_files = check_specific_files()

    # 创建导航指南
    create_navigation_guide()

    # 总结
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print(f"找到的目录: {len(found_dirs)}")
    print(f"找到的文件: {len(file_map)}")
    print(f"关键文件找到: {len(found_files)}")
    print(f"关键文件缺失: {len(missing_files)}")

    if missing_files:
        print("\n缺失的关键文件:")
        for file in missing_files:
            print(f"  - {file}")