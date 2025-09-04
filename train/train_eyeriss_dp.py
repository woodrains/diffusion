import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from easydict import EasyDict

# 将 GenerativeRL 放入路径（若需要）
sys.path.append('/root/GRL-tensortuing/GenerativeRL')
# 将工程根目录加入路径，便于以 experiment930 作为包导入
if '/root/GRL-tensortuing' not in sys.path:
    sys.path.append('/root/GRL-tensortuing')

sys.path.append('/root/GRL-tensortuing/experiment930')
from config.eyeriss_dp_config import config as base_cfg
from adapters.soter_eyeriss_input import EyerissStateBuilder
from adapters.soter_eyeriss_output import EyerissOutputAdapter
from runner.timeloop_runner import TimeloopRunner
from runner.timeloop_simulator import TimeloopSimulator
from reward.reward_fn import compute_reward
from data.pretrain_builder import list_arch_files, list_problem_files
from policy.policy_bridge import BaselinePolicy



def smoke_evaluate_one():
    # 使用同一层目录的 arch/problem/map 三件套，避免维度不匹配
    layer_dir = "/root/Soter_v4/Soter_v4/Soter/SpatialAccelerators/Eyeriss/report/eyeriss_4x/sampled_episodes_32/resnet50_input1/layer-0"
    workdir = f"/root/GRL-tensortuing/experiment930/tmp/smoke_{int(time.time())}"
    os.makedirs(workdir, exist_ok=True)
    import shutil
    for fn in ["arch.yaml", "problem.yaml", "map.yaml"]:
        shutil.copy2(os.path.join(layer_dir, fn), os.path.join(workdir, fn))
    
    print(f"[Smoke] 使用原始配置文件进行测试")
    print(f"[Smoke] 工作目录: {workdir}")

    runner = TimeloopRunner(
        workdir=workdir,
        timeout_seconds=base_cfg.timeloop.timeout_seconds,
        max_retries=base_cfg.timeloop.max_retries,
        timeloop_root=base_cfg.timeloop.root,
    )

    metrics = runner.run()
    print(f"[Smoke] Timeloop metrics: {metrics}")

    if base_cfg.reward.type == 'edp':
        r = compute_reward(metrics, mode='edp')
    else:
        r = compute_reward(metrics, mode='weighted_sum', alpha=base_cfg.reward.alpha, beta=base_cfg.reward.beta, gamma=base_cfg.reward.gamma)
    print(f"[Smoke] Reward: {r}")


def main():
    print(f"[Experiment930] Device: {base_cfg.device}")
    print(f"[Experiment930] Timeloop root: {base_cfg.timeloop.root}")
    print(f"[Experiment930] Eyeriss root: {base_cfg.paths.eyeriss_root}")
    print(f"[Experiment930] TensorComputations: {base_cfg.paths.tensor_computations_root}")

    if os.environ.get('EX930_SMOKE', '0') == '1':
        smoke_evaluate_one()
        return

    if os.environ.get('EX930_SIM', '0') == '1':
        # 使用TimeloopSimulator和一个dummy策略（返回state['trg_seq_disorder']）进行评估
        sim = TimeloopSimulator(in_config_dir=os.path.join(base_cfg.paths.eyeriss_root, 'in_config'), arch_file='eyeriss')
        def dummy_policy(obs):
            return obs.get('trg_seq_disorder')
        results = sim.evaluate(dummy_policy, num_episodes=1)
        print(f"[SIM] Results: {results}")
        return

    if os.environ.get('EX930_BASELINE', '0') == '1':
        # 使用策略桥接+BaselinePolicy评估
        sim = TimeloopSimulator(in_config_dir=os.path.join(base_cfg.paths.eyeriss_root, 'in_config'), arch_file='eyeriss')
        policy = BaselinePolicy()
        results = sim.evaluate(policy.act, num_episodes=1)
        print(f"[BASELINE] Results: {results}")
        return

    if os.environ.get('EX930_EVAL_DNN', '0') == '1':
        # 按layers.yaml逐层评估（Eyeriss/resnet50示例）
        import yaml
        import numpy as np
        dnn = os.getenv('EX930_DNN', 'resnet50')
        in_config_dir = os.path.join(base_cfg.paths.eyeriss_root, 'in_config')
        tc_root = base_cfg.paths.tensor_computations_root
        layers_yaml = os.path.join(tc_root, f"{dnn}_problems/layers.yaml")
        with open(layers_yaml, 'r') as f:
            layers = yaml.load(f, Loader=yaml.SafeLoader)
        sim = TimeloopSimulator(in_config_dir=in_config_dir, arch_file='eyeriss')
        policy = BaselinePolicy()
        import csv
        out_csv = os.path.join('/root/GRL-tensortuing/experiment930/tmp', f'eval_{dnn}_{int(time.time())}.csv')
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['layer', 'latency', 'energy', 'edp', 'reward'])
            for layer in layers[:int(os.getenv('EX930_MAX_LAYERS', '2'))]:
                problem_path = os.path.join(tc_root, f"{dnn}_problems/{layer}.yaml")
                results = sim.evaluate(policy.act, num_episodes=1, problem_path=problem_path)
                r = results[0]
                writer.writerow([layer, r['latency'], r['energy'], r['edp'], r['total_return']])
                print(f"[EVAL] layer={layer} latency={r['latency']} energy={r['energy']} edp={r['edp']} reward={r['total_return']}")
        print(f"[EVAL] CSV written: {out_csv}")
        return

    if os.environ.get('EX930_BASELINE_TRAIN', '0') == '1':
        # 最小基线训练循环（用于打通训练驱动层与评估层）
        sim = TimeloopSimulator(in_config_dir=os.path.join(base_cfg.paths.eyeriss_root, 'in_config'), arch_file='eyeriss')
        policy = BaselinePolicy()
        epochs = int(os.getenv('EX930_EPOCHS', '2'))
        episodes_per_epoch = int(os.getenv('EX930_EPISODES', '2'))
        for ep in range(epochs):
            rewards = []
            lat_list, eng_list, edp_list = [], [], []
            for _ in range(episodes_per_epoch):
                results = sim.evaluate(policy.act, num_episodes=1)
                r = results[0]['total_return']
                rewards.append(r)
                lat_list.append(results[0]['latency'])
                eng_list.append(results[0]['energy'])
                edp_list.append(results[0]['edp'])
            avg_r = sum(rewards)/len(rewards)
            avg_lat = sum(lat_list)/len(lat_list)
            avg_eng = sum(eng_list)/len(eng_list)
            avg_edp = sum(edp_list)/len(edp_list)
            print(f"[BASELINE_TRAIN] epoch={ep} avg_reward={avg_r:.4f} avg_latency={avg_lat:.2f} avg_energy={avg_eng:.2f} avg_edp={avg_edp:.2f}")
        return

    if os.environ.get('EX930_QGPO_SAMPLE', '0') == '1':
        # 从GenerativeRL加载QGPO策略，若失败请检查EX930_QGPO_CONFIG/EX930_QGPO_CHECKPOINT
        try:
            sim = TimeloopSimulator(in_config_dir=os.path.join(base_cfg.paths.eyeriss_root, 'in_config'), arch_file='eyeriss')
            # 惰性导入，避免环境缺依赖时报错中断
            from policy.qgpo_policy_bridge import QGPOPolicyBridge
            qgpo = QGPOPolicyBridge(device=base_cfg.device)
            results = sim.evaluate(qgpo.act, num_episodes=1)
            print(f"[QGPO] Results: {results}")
        except Exception as e:
            print(f"[QGPO] 加载或采样失败，回退Baseline。err={e}")
            sim = TimeloopSimulator(in_config_dir=os.path.join(base_cfg.paths.eyeriss_root, 'in_config'), arch_file='eyeriss')
            policy = BaselinePolicy()
            results = sim.evaluate(policy.act, num_episodes=1)
            print(f"[QGPO->Baseline] Results: {results}")
        return

    if os.environ.get('EX930_DIFF_SAMPLE', '0') == '1':
        # 使用预训练的Diffusion冷启动策略进行一次端到端评估
        from policy.diffusion_policy import DiffusionColdStartPolicy
        sim = TimeloopSimulator(in_config_dir=os.path.join(base_cfg.paths.eyeriss_root, 'in_config'), arch_file='eyeriss')
        policy = DiffusionColdStartPolicy(device=base_cfg.device)
        results = sim.evaluate(policy.act, num_episodes=1)
        print(f"[DIFF] Results: {results}")
        return

    if os.environ.get('EX930_DIFF_EVAL', '0') == '1':
        # 跨多层进行端到端评估，统计平均指标
        import yaml
        from policy.diffusion_policy import DiffusionColdStartPolicy
        dnn = os.getenv('EX930_DNN', 'resnet50')
        max_layers = int(os.getenv('EX930_MAX_LAYERS', '5'))
        in_config_dir = os.path.join(base_cfg.paths.eyeriss_root, 'in_config')
        tc_root = base_cfg.paths.tensor_computations_root
        layers_yaml = os.path.join(tc_root, f"{dnn}_problems/layers.yaml")
        with open(layers_yaml, 'r') as f:
            layers = yaml.load(f, Loader=yaml.SafeLoader)
        sim = TimeloopSimulator(in_config_dir=in_config_dir, arch_file='eyeriss')
        policy = DiffusionColdStartPolicy(device=base_cfg.device)
        lat_list, eng_list, edp_list, rew_list = [], [], [], []
        for layer in layers[:max_layers]:
            problem_path = os.path.join(tc_root, f"{dnn}_problems/{layer}.yaml")
            res = sim.evaluate(policy.act, num_episodes=1, problem_path=problem_path)[0]
            lat_list.append(res['latency'])
            eng_list.append(res['energy'])
            edp_list.append(res['edp'])
            rew_list.append(res['total_return'])
            print(f"[DIFF_EVAL] layer={layer} latency={res['latency']} energy={res['energy']} edp={res['edp']} reward={res['total_return']}")
        def _avg(xs):
            xs = [x for x in xs if x is not None]
            return sum(xs)/len(xs) if xs else None
        print(f"[DIFF_EVAL] avg_latency={_avg(lat_list)} avg_energy={_avg(eng_list)} avg_edp={_avg(edp_list)} avg_reward={_avg(rew_list)}")
        return

    if os.environ.get('EX930_DIFF_TRAIN', '0') == '1':
        # 简易迭代：多次采样-仿真-根据edp选择正样/负样，微调index_head（仅分类头），快速改善选择维度
        import yaml
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from policy.diffusion_policy import DiffusionColdStartPolicy
        dnn = os.getenv('EX930_DNN', 'resnet50')
        max_layers = int(os.getenv('EX930_MAX_LAYERS', '3'))
        iters = int(os.getenv('EX930_ITERS', '10'))
        samples = int(os.getenv('EX930_MULTI', '3'))
        in_config_dir = os.path.join(base_cfg.paths.eyeriss_root, 'in_config')
        tc_root = base_cfg.paths.tensor_computations_root
        layers_yaml = os.path.join(tc_root, f"{dnn}_problems/layers.yaml")
        with open(layers_yaml, 'r') as f:
            layers = yaml.load(f, Loader=yaml.SafeLoader)
        sim = TimeloopSimulator(in_config_dir=in_config_dir, arch_file='eyeriss')
        policy = DiffusionColdStartPolicy(device=base_cfg.device)
        optimizer = optim.AdamW(policy.index_head.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()

        for it in range(iters):
            xs, ys = [], []
            for layer in layers[:max_layers]:
                problem_path = os.path.join(tc_root, f"{dnn}_problems/{layer}.yaml")
                # 采样多次，记录每次idx与reward
                cand = []
                for _ in range(samples):
                    x_vec, final, idx = policy.sample_raw({})
                    if x_vec is None:
                        continue
                    res = sim.evaluate(lambda _obs: final, num_episodes=1, problem_path=problem_path)[0]
                    cand.append((x_vec, idx, res['total_return']))
                if not cand:
                    continue
                # 取最优与最差作为正负例
                cand.sort(key=lambda t: t[2], reverse=True)
                best_x, best_idx, _ = cand[0]
                worst_x, worst_idx, _ = cand[-1]
                xs.append(best_x); ys.append(best_idx)
                xs.append(worst_x); ys.append(worst_idx)
            if not xs:
                print(f"[DIFF_TRAIN] iter={it} no samples")
                continue
            X = torch.tensor(np.stack(xs, axis=0), dtype=torch.float32, device=base_cfg.device)
            Y = torch.tensor(np.array(ys), dtype=torch.long, device=base_cfg.device)
            optimizer.zero_grad()
            logits = policy.index_head(X)
            loss = loss_fn(logits, Y)
            loss.backward()
            optimizer.step()
            print(f"[DIFF_TRAIN] iter={it} cls_loss={loss.item():.4f}")
        # 训练结束，做一次评估
        os.environ['EX930_DIFF_EVAL'] = '1'
        main()
        return

    # 这里后续将：
    # 1) 构建预训练数据（枚举 arch×problem）
    # 2) 对齐策略 I/O（适配器）
    # 3) 接入 QGPO 算法训练循环（复用 GenerativeRL 的 qgpo.py）

    print("[Experiment930] 初始化完成，后续实现将补充训练与评估流程。设置 EX930_SMOKE=1 可运行最小烟测。")


if __name__ == '__main__':
    main() 