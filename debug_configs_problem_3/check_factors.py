import yaml

# 读取问题大小
with open('problem.yaml') as f:
    problem = yaml.safe_load(f)
prob = problem['problem']['instance']
print('问题大小:')
print(f'C={prob["C"]} K={prob["K"]} N={prob["N"]} P={prob["P"]} Q={prob["Q"]} R={prob["R"]} S={prob["S"]}')

# 读取映射因子
with open('map.yaml') as f:
    mapping = yaml.safe_load(f)

# 计算各维度因子乘积
factor_products = {'C': 1, 'K': 1, 'N': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1}

for item in mapping['mapping']:
    if item.get('type') == 'temporal' and 'factors' in item:
        factors_str = item['factors']
        print(f"解析因子: {factors_str}")
        # 解析因子字符串，格式如 "N=1 K=4 C=2 P=4 Q=4 R=1 S=1"
        for factor_pair in factors_str.split():
            if '=' in factor_pair:
                dim, value = factor_pair.split('=')
                if dim in factor_products:
                    factor_products[dim] *= int(value)

print('\n映射因子乘积:')
for dim, product in factor_products.items():
    expected = prob[dim]
    match = '✓' if product == expected else '✗'
    print(f'{dim}: {product} (期望: {expected}) {match}')

print('\n验证结果:')
all_match = all(factor_products[dim] == prob[dim] for dim in factor_products)
print(f'所有维度匹配: {all_match}')