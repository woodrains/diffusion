import yaml

# Load problem and mapping
with open('test_problem.yaml', 'r') as f:
    problem = yaml.safe_load(f)
with open('test_output/map.yaml', 'r') as f:
    mapping = yaml.safe_load(f)

print('Problem instance:')
for dim, val in problem['problem']['instance'].items():
    if dim in ['N', 'K', 'C', 'P', 'Q', 'R', 'S']:
        print(f'  {dim}: {val}')

# Calculate total factors
total_factors = {'N': 1, 'K': 1, 'C': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1}
for entry in mapping['mapping']:
    if entry.get('type') == 'temporal':
        factors_str = entry['factors']
        for factor in factors_str.split():
            dim, val = factor.split('=')
            total_factors[dim] *= int(val)

print('\nTotal factors vs Problem:')
all_match = True
for dim in ['N', 'K', 'C', 'P', 'Q', 'R', 'S']:
    problem_val = problem['problem']['instance'].get(dim, 1)
    total_val = total_factors[dim]
    status = '✅' if total_val == problem_val else '❌'
    if total_val != problem_val:
        all_match = False
    print(f'  {dim}: {total_val} vs {problem_val} {status}')

print('\n整体状态:', '✅ 所有维度匹配' if all_match else '❌ 存在不匹配')