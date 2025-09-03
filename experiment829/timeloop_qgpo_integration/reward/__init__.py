"""Reward module for Timeloop-QGPO integration.

This module provides:
- TimeloopRewardCalculator: Main reward bridge between QGPO and Timeloop
- PerformanceMetrics: Data structure for performance results
- Utility functions for reward calculation and caching
"""

from .timeloop_reward import (
    TimeloopRewardCalculator,
    PerformanceMetrics
)

__all__ = [
    'TimeloopRewardCalculator',
    'PerformanceMetrics'
]