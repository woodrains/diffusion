#!/usr/bin/env python3
"""
调试配置文件差异，找出YAML格式问题
"""

import os
import yaml
import difflib
from pathlib import Path


def load_yaml_file(filepath: str) -> dict:
    """加载YAML文件"""
    try:
        with open(filepath, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"错误: 无法加载 {filepath}: {e}")
        return None


def compare_yaml_files(file1: str, file2: str, name1: str, name2: str):
    """对比两个YAML文件"""
    print(f"\n=== 对比 {name1} vs {name2} ===")
    
    # 加载文件
    yaml1 = load_yaml_file(file1)
    yaml2 = load_yaml_file(file2)
    
    if yaml1 is None or yaml2 is None:
        return
    
    # 转换为字符串进行比较
    str1 = yaml.dump(yaml1, default_flow_style=False, sort_keys=False)
    str2 = yaml.dump(yaml2, default_flow_style=False, sort_keys=False)
    
    # 按行分割
    lines1 = str1.splitlines()
    lines2 = str2.splitlines()
    
    print(f"{name1}: {len(lines1)} 行")
    print(f"{name2}: {len(lines2)} 行")
    
    # 使用difflib进行对比
    diff = difflib.unified_diff(lines1, lines2, 
                               fromfile=name1, tofile=name2, 
                               lineterm='', n=3)
    
    diff_lines = list(diff)
    if diff_lines:
        print(f"\n发现 {len(diff_lines)} 行差异:")
        for line in diff_lines:
            print(line)
    else:
        print("✅ 文件内容完全一致")


def analyze_line_by_line(file1: str, file2: str, name1: str, name2: str):
    """逐行分析文件差异"""
    print(f"\n=== 逐行分析 {name1} vs {name2} ===")
    
    try:
        with open(file1, 'r') as f1, open(file2, 'r') as f2:
            lines1 = f1.readlines()
            lines2 = f2.readlines()
        
        print(f"{name1}: {len(lines1)} 行")
        print(f"{name2}: {len(lines2)} 行")
        
        # 找出差异的行
        min_lines = min(len(lines1), len(lines2))
        differences = []
        
        for i in range(min_lines):
            if lines1[i].strip() != lines2[i].strip():
                differences.append((i+1, lines1[i].strip(), lines2[i].strip()))
        
        if differences:
            print(f"\n发现 {len(differences)} 行差异:")
            for line_num, line1, line2 in differences[:10]:  # 只显示前10个差异
                print(f"第{line_num}行:")
                print(f"  {name1}: {line1}")
                print(f"  {name2}: {line2}")
                print()
        else:
            print("✅ 文件内容完全一致")
            
    except Exception as e:
        print(f"错误: {e}")


def test_timeloop_with_soter_configs():
    """使用Soter的配置文件测试Timeloop"""
    print("\n=== 使用Soter配置文件测试 ===")
    
    # Soter成功的配置文件路径
    soter_dir = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss/sampled_episodes_32/resnet50_input1/layer-0"
    
    # 我们的配置文件路径（临时生成）
    our_dir = "/tmp/debug_configs"
    os.makedirs(our_dir, exist_ok=True)
    
    # 生成我们的配置文件
    from test_timeloop_integration import TimeloopIntegrationTester
    import tempfile
    
    # 创建测试器
    tester = TimeloopIntegrationTester("dummy_path", "cpu")  # 不需要真实模型
    
    # 生成测试映射
    test_mapping = np.random.randn(42, 8).astype(np.float32)
    
    # 创建配置文件
    tester.create_timeloop_files(test_mapping, our_dir)
    
    # 对比配置文件
    print("\n=== 配置文件对比 ===")
    
    # 对比problem.yaml
    compare_yaml_files(
        os.path.join(our_dir, "problem.yaml"),
        os.path.join(soter_dir, "problem.yaml"),
        "我们的problem.yaml",
        "Soter的problem.yaml"
    )
    
    # 对比map.yaml
    compare_yaml_files(
        os.path.join(our_dir, "map.yaml"),
        os.path.join(soter_dir, "map.yaml"),
        "我们的map.yaml",
        "Soter的map.yaml"
    )
    
    # 逐行分析
    analyze_line_by_line(
        os.path.join(our_dir, "problem.yaml"),
        os.path.join(soter_dir, "problem.yaml"),
        "我们的problem.yaml",
        "Soter的problem.yaml"
    )
    
    analyze_line_by_line(
        os.path.join(our_dir, "map.yaml"),
        os.path.join(soter_dir, "map.yaml"),
        "我们的map.yaml",
        "Soter的map.yaml"
    )


def main():
    print("=== 配置文件调试分析 ===")
    
    # 直接对比已知的配置文件
    soter_dir = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss/sampled_episodes_32/resnet50_input1/layer-0"
    
    # 检查文件是否存在
    if not os.path.exists(os.path.join(soter_dir, "problem.yaml")):
        print(f"错误: 未找到Soter配置文件: {soter_dir}")
        return
    
    print(f"使用Soter配置文件目录: {soter_dir}")
    
    # 对比problem.yaml
    compare_yaml_files(
        os.path.join(soter_dir, "problem.yaml"),
        os.path.join(soter_dir, "problem.yaml"),  # 暂时用同一个文件
        "Soter problem.yaml",
        "Soter problem.yaml"
    )
    
    # 对比map.yaml
    compare_yaml_files(
        os.path.join(soter_dir, "map.yaml"),
        os.path.join(soter_dir, "map.yaml"),  # 暂时用同一个文件
        "Soter map.yaml",
        "Soter map.yaml"
    )
    
    print("\n=== 调试完成 ===")


if __name__ == "__main__":
    main() 