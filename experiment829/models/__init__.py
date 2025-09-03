# -*- coding: utf-8 -*-
"""
Models模块 - 包含QGPO算法的所有神经网络模型
Models Module - Contains all neural network models for QGPO algorithm
"""

from .diffusion_policy import (
    DiffusionPolicy,
    UNet1D,
    TransformerBackbone,
    SinusoidalPositionEmbedding,
    ResidualBlock,
    TransformerBlock
)

from .q_network import (
    QNetwork,
    DoubleQNetwork,
    EnsembleQNetwork,
    QGPOCritic,
    MLPBlock,
    AttentionBlock,
    DuelingHead
)

__all__ = [
    # Diffusion Policy
    'DiffusionPolicy',
    'UNet1D',
    'TransformerBackbone',
    'SinusoidalPositionEmbedding',
    'ResidualBlock',
    'TransformerBlock',
    
    # Q Network
    'QNetwork',
    'DoubleQNetwork',
    'EnsembleQNetwork',
    'QGPOCritic',
    'MLPBlock',
    'AttentionBlock',
    'DuelingHead'
]

# 版本信息
__version__ = '1.0.0'
__author__ = 'QGPO-Soter Team'
__description__ = 'Neural network models for QGPO-based Soter optimization'