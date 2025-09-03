import torch
from easydict import EasyDict

# 问题参数
action_size = 2  # 动作维度：参数更新方向
state_size = 2   # 状态维度：当前参数位置
env_id = "QuadraticOptimization"
action_augment_num = 8  # 减少augment数量以降低计算复杂度

# 算法参数
algorithm_type = "QGPO"
solver_type = "DPMSolver"
model_type = "DiffusionModel"
generative_model_type = "VPSDE"

# 扩散过程路径配置
path = dict(
    type="linear_vp_sde",
    beta_0=0.1,
    beta_1=20.0,
)

model_loss_type = "score_matching"
project_name = f"{env_id}-{algorithm_type}-{generative_model_type}"

# 根据内存使用GPU4
device = torch.device("cuda:4") if torch.cuda.is_available() else torch.device("cpu")

# 时间编码参数
t_embedding_dim = 32
t_encoder = dict(
    type="GaussianFourierProjectionTimeEncoder",
    args=dict(
        embed_dim=t_embedding_dim,
        scale=30.0,
    ),
)

def make_config(device):
    return EasyDict(
        train=dict(
            project=project_name,
            device=device,
            wandb=dict(
                project=f"GRL-{env_id}-{algorithm_type}-{generative_model_type}",
                mode="offline"  # 离线模式，避免需要wandb登录
            ),
            simulator=dict(
                type="QuadraticOptimizationEnv",  # 使用我们的自定义环境
                args=dict(
                    dim=state_size,
                    target=[1.0, -0.5],  # 目标最优点
                    max_steps=50,
                ),
            ),
            model=dict(
                QGPOPolicy=dict(
                    device=device,
                    critic=dict(
                        device=device,
                        q_alpha=1.0,
                        DoubleQNetwork=dict(
                            backbone=dict(
                                type="ConcatenateMLP",
                                args=dict(
                                    hidden_sizes=[action_size + state_size, 128, 128],  # 简化网络
                                    output_size=1,
                                    activation="relu",
                                ),
                            ),
                        ),
                    ),
                    diffusion_model=dict(
                        device=device,
                        x_size=action_size,
                        alpha=1.0,
                        solver=dict(
                            type="DPMSolver",
                            args=dict(
                                order=2,
                                device=device,
                                steps=10,  # 减少求解步数
                            ),
                        ),
                        path=path,
                        reverse_path=path,
                        model=dict(
                            type="noise_function",
                            args=dict(
                                t_encoder=t_encoder,
                                backbone=dict(
                                    type="TemporalSpatialResidualNet",
                                    args=dict(
                                        hidden_sizes=[256, 128, 64],  # 简化网络
                                        output_dim=action_size,
                                        t_dim=t_embedding_dim,
                                        condition_dim=state_size,
                                        condition_hidden_dim=16,  # 简化
                                        t_condition_hidden_dim=64,  # 简化
                                    ),
                                ),
                            ),
                        ),
                        energy_guidance=dict(
                            t_encoder=t_encoder,
                            backbone=dict(
                                type="ConcatenateMLP",
                                args=dict(
                                    hidden_sizes=[
                                        action_size + state_size + t_embedding_dim,
                                        128,
                                        64,  # 简化网络
                                    ],
                                    output_size=1,
                                    activation="silu",
                                ),
                            ),
                        ),
                    ),
                )
            ),
            parameter=dict(
                behaviour_policy=dict(
                    batch_size=256,  # 减少batch size
                    learning_rate=1e-4,
                    epochs=200,  # 减少epochs
                ),
                action_augment_num=action_augment_num,
                fake_data_t_span=None,  # DPMSolver使用None
                energy_guided_policy=dict(
                    batch_size=128,  # 减少batch size
                ),
                critic=dict(
                    stop_training_epochs=200,  # 减少epochs
                    learning_rate=1e-4,
                    discount_factor=0.99,
                    update_momentum=0.005,
                ),
                energy_guidance=dict(
                    epochs=300,  # 减少epochs
                    learning_rate=1e-4,
                ),
                evaluation=dict(
                    evaluation_interval=50,
                    guidance_scale=[0.0, 1.0, 2.0],
                ),
                checkpoint_path=f"./checkpoints/{env_id}-{algorithm_type}",
            ),
        ),
        deploy=dict(
            device=device,
            env=dict(
                dim=state_size,
                target=[1.0, -0.5],
                max_steps=50,
            ),
            num_deploy_steps=100,
            t_span=None,  # DPMSolver使用None
        ),
    )

# 创建配置实例
config = make_config(device) 