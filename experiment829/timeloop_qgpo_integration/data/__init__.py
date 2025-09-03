"""Data processing module for Timeloop-QGPO integration.

This module provides:
- SoterDatasetProcessor: For loading and processing Soter benchmark data
- TimeloopQGPODataset: PyTorch dataset wrapper
- Utility functions for data loading and preprocessing
"""

from .dataset_processor import (
    SoterDatasetProcessor,
    TimeloopQGPODataset,
    create_dataloader
)

__all__ = [
    'SoterDatasetProcessor',
    'TimeloopQGPODataset', 
    'create_dataloader'
]