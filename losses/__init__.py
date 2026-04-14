"""
LF-SwinNet Losses Package
"""
from .loss import (
    GradientLoss,
    FrequencyLoss,
    SparsityLoss,
    TotalLoss
)

__all__ = ['GradientLoss', 'FrequencyLoss', 'SparsityLoss', 'TotalLoss']