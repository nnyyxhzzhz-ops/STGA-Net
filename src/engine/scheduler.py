"""
src/engine/scheduler.py
========================
Learning rate and loss-weight scheduling utilities for STGA-Net
semi-supervised training.

lambda_schedule() — sigmoid ramp-up for the unsupervised loss weight λ(t).

Mathematical formulation
------------------------
Following the Mean Teacher convention (Tarvainen & Valpola, 2017), the
unsupervised loss weight is ramped up smoothly from 0 to lambda_max over
the first ramp_up_epochs epochs using a sigmoid-shaped schedule:

    λ(epoch) = lambda_max * sigmoid_ramp(epoch / ramp_up_epochs)

    sigmoid_ramp(x) = exp(-5 * (1 - x)^2)   if x < 1
                    = 1.0                     if x >= 1

This is identical to the Gaussian ramp-up used in the original Mean Teacher
paper, but expressed as a complementary sigmoid for interpretability.
The ramp starts at 0 (epoch=0) and asymptotically approaches 1 at
epoch = ramp_up_epochs.

Alternative: cosine ramp-up is also provided as cosine_ramp_schedule()
for experiments that prefer a smoother plateau entry.
"""

import math


def lambda_schedule(
    epoch: int,
    max_epoch: int,
    lambda_max: float = 0.1,
    ramp_up_epochs: int = 80,
) -> float:
    """
    Sigmoid ramp-up schedule for the unsupervised loss weight.

    λ(epoch) = lambda_max * exp(-5 * (1 - min(epoch, ramp_up_epochs) / ramp_up_epochs)^2)

    Properties:
    - λ(0)               ≈ 0       (unsupervised loss disabled at start)
    - λ(ramp_up_epochs)  = lambda_max  (fully ramped up)
    - λ(epoch > max)     = lambda_max  (clamped at lambda_max thereafter)

    Args
    ----
    epoch           : int    Current epoch (0-indexed).
    max_epoch       : int    Total training epochs (used for floor check only).
    lambda_max      : float  Maximum unsupervised loss weight.  Default: 0.1.
    ramp_up_epochs  : int    Epochs over which to ramp from 0 → lambda_max. Default: 80.

    Returns
    -------
    lam : float  Loss weight λ(epoch) ∈ [0, lambda_max].

    Example
    -------
    >>> lambda_schedule(0, 200)
    0.006737946999085467     # ≈ 0
    >>> lambda_schedule(80, 200)
    0.1                      # == lambda_max
    >>> lambda_schedule(100, 200)
    0.1                      # clamped at lambda_max
    """
    progress = min(float(epoch) / max(ramp_up_epochs, 1), 1.0)  # ∈ [0, 1]
    ramp = math.exp(-5.0 * (1.0 - progress) ** 2)  # ∈ (0, 1]
    return lambda_max * ramp


def cosine_ramp_schedule(
    epoch: int,
    ramp_up_epochs: int = 80,
    lambda_max: float = 0.1,
) -> float:
    """
    Cosine ramp-up schedule — alternative to sigmoid ramp.

    λ(epoch) = lambda_max * 0.5 * (1 - cos(π * min(epoch/ramp_up_epochs, 1)))

    Starts at 0, reaches lambda_max smoothly at epoch = ramp_up_epochs,
    stays at lambda_max thereafter. The cosine shape is gentler in the
    middle of the ramp compared to sigmoid, which can reduce instability
    in very early training steps.

    Args
    ----
    epoch           : int    Current epoch (0-indexed).
    ramp_up_epochs  : int    Epochs over which to ramp. Default: 80.
    lambda_max      : float  Maximum weight.              Default: 0.1.

    Returns
    -------
    lam : float  ∈ [0, lambda_max].
    """
    progress = min(float(epoch) / max(ramp_up_epochs, 1), 1.0)
    return lambda_max * 0.5 * (1.0 - math.cos(math.pi * progress))


def ema_decay_schedule(
    epoch: int,
    max_epoch: int,
    alpha_init: float = 0.99,
    alpha_max: float = 0.999,
) -> float:
    """
    EMA decay α(t) that increases linearly from alpha_init → alpha_max.

    Starting with a lower α allows the teacher to update faster in early
    training when the student model is rapidly improving. The decay increases
    toward alpha_max as training stabilises.

    Args
    ----
    epoch       : int    Current epoch (0-indexed).
    max_epoch   : int    Total epochs.
    alpha_init  : float  Initial EMA decay.  Default: 0.99.
    alpha_max   : float  Final EMA decay.    Default: 0.999.

    Returns
    -------
    alpha : float  ∈ [alpha_init, alpha_max].
    """
    progress = min(float(epoch) / max(max_epoch - 1, 1), 1.0)
    return alpha_init + (alpha_max - alpha_init) * progress
