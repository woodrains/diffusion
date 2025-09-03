from easydict import EasyDict
import torch

# Eyeriss mapping dimensions
NUM_LEVELS = 6
STEPS_PER_LEVEL = 7
NUM_PRIMES = 3
LENGTH_PER_STEP = 2 * NUM_PRIMES + 2  # tile primes x2 + order + parallel -> 8
X_SIZE = NUM_LEVELS * STEPS_PER_LEVEL * LENGTH_PER_STEP  # 6*7*8 = 336

# Common
DEVICE = "cuda:4" if torch.cuda.is_available() else "cpu"
T_EMBED_DIM = 64

# Encoders
t_encoder = dict(
    type="GaussianFourierProjectionTimeEncoder",
    args=dict(
        embed_dim=T_EMBED_DIM,
        scale=30.0,
    ),
)

# QGPO configuration structure expected by grl.algorithms.qgpo
config = EasyDict(
    train=EasyDict(
        model=EasyDict(
            QGPOPolicy=EasyDict(
                device=DEVICE,
                # Critic: DoubleQNetwork over (action,state) both R^{X_SIZE}
                critic=EasyDict(
                    q_alpha=1.0,
                    DoubleQNetwork=EasyDict(
                        action_encoder=EasyDict(
                            type="GaussianFourierProjectionEncoder",
                            args=dict(embed_dim=128, x_shape=[X_SIZE], scale=0.5),
                        ),
                        state_encoder=EasyDict(
                            type="GaussianFourierProjectionEncoder",
                            args=dict(embed_dim=128, x_shape=[X_SIZE], scale=0.5),
                        ),
                        backbone=EasyDict(
                            type="ConcatenateMLP",
                            args=dict(
                                hidden_sizes=[256, 256, 256],
                                output_size=1,
                                activation="silu",
                            ),
                        ),
                    ),
                ),
                # Diffusion model over x in R^{X_SIZE}
                diffusion_model=EasyDict(
                    device=DEVICE,
                    x_size=X_SIZE,
                    alpha=1.0,
                    solver=EasyDict(
                        type="ODESolver",
                        args=EasyDict(library="torchdyn"),
                    ),
                    path=EasyDict(
                        type="linear_vp_sde",
                        beta_0=0.1,
                        beta_1=20.0,
                    ),
                    model=EasyDict(
                        type="noise_function",
                        args=EasyDict(
                            t_encoder=t_encoder,
                            # 无条件：使用ConcatenateMLP，将[t_embed || x]作为输入
                            backbone=EasyDict(
                                type="ConcatenateMLP",
                                args=EasyDict(
                                    hidden_sizes=[T_EMBED_DIM + X_SIZE, 512, 256],
                                    output_size=X_SIZE,
                                    activation="silu",
                                ),
                            ),
                        ),
                    ),
                    energy_guidance=EasyDict(
                        t_encoder=t_encoder,
                        backbone=EasyDict(
                            type="ConcatenateMLP",
                            args=EasyDict(
                                hidden_sizes=[X_SIZE + T_EMBED_DIM, 256, 256],
                                output_size=1,
                                activation="silu",
                            ),
                        ),
                    ),
                ),
            )
        ),
        # Provide minimal parameter to bypass __init__ checks
        parameter=EasyDict(
            checkpoint_path=None,
            fake_data_t_span=None,
        ),
    ),
    deploy=EasyDict(device=DEVICE),
) 