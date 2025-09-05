import yaml

# 读取架构文件
with open('arch.yaml') as f:
    arch = yaml.safe_load(f)

# 读取映射文件
with open('map.yaml') as f:
    mapping = yaml.safe_load(f)

# 提取架构中的所有存储层级名称
arch_names = set()

def extract_names(node):
    if isinstance(node, list):
        for item in node:
            if isinstance(item, dict):
                if 'name' in item:
                    arch_names.add(item['name'])
                # 提取local中的存储组件名称
                if 'local' in item:
                    for local_item in item['local']:
                        if isinstance(local_item, dict) and 'name' in local_item:
                            arch_names.add(local_item['name'])
                if 'subtree' in item:
                    extract_names(item['subtree'])

extract_names(arch['architecture']['subtree'])

# 提取映射中的目标名称
map_targets = set([item['target'] for item in mapping['mapping']])

print('架构层级名称:')
for name in sorted(arch_names):
    print(f'  {name}')

print('\n映射目标名称:')
for target in sorted(map_targets):
    print(f'  {target}')

print('\n名称匹配检查:')
unmatched = map_targets - arch_names
if unmatched:
    print(f'不匹配的映射目标: {unmatched}')
else:
    print('所有映射目标都在架构中找到 ✓')

# 检查是否有重复的映射目标
from collections import Counter
target_counts = Counter([item['target'] for item in mapping['mapping']])
duplicated = {target: count for target, count in target_counts.items() if count > 3}  # 每个层级最多3个映射(temporal, spatial, datatype)
if duplicated:
    print(f'\n重复的映射目标: {duplicated}')
else:
    print('\n映射目标数量正常 ✓')