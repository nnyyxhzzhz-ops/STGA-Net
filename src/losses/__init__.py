"""Loss Functions — STGA-Net Active Losses"""

from .csab_loss import CSABLoss
from .supervised_loss import SupervisedLoss

__all__ = [
    "CSABLoss",
    "SupervisedLoss",
]
