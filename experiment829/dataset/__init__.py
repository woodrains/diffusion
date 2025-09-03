# -*- coding: utf-8 -*-
"""
Dataset模块 - 包含QGPO算法的数据集处理组件
Dataset Module - Contains dataset processing components for QGPO algorithm
"""

from .qgpo_dataset import (
    QGPODataset,
    TrajectoryBuffer,
    DatasetManager
)

__all__ = [
    'QGPODataset',
    'TrajectoryBuffer', 
    'DatasetManager'
]

# 版本信息
__version__ = '1.0.0'
__author__ = 'QGPO-Soter Team'
__description__ = 'Dataset processing components for QGPO-based Soter optimization'