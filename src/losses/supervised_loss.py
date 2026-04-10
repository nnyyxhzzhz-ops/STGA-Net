"""
src/losses/supervised_loss.py
=============================
Combined supervised loss: Dice + Binary Cross-Entropy (BCE) joint loss.

Mathematical formulation
------------------------
L_sup(P, Y) = w_dice * L_dice(P, Y)  +  w_bce * L_bce(P, Y)

where:
  L_dice = 1 - (2 * |P ∩ Y| + ε) / (|P| + |Y| + ε)
           Smooth Dice loss. Uses the differentiable "soft" version operating
           on sigmoid probabilities (not hard thresholded predictions).
           The smoothing constant ε=1e-6 prevents 0/0 on empty masks.

  L_bce  = BCE with logits applied pixelwise.
           NOTE: expects **logits** (pre-sigmoid) for numerical stability.
           torch.nn.BCEWithLogitsLoss uses the log-sum-exp trick internally,
           which is more numerically stable than log(sigmoid(x)).

Design notes
------------
- The forward() method accepts the raw logit Z (before sigmoid), NOT the
  sigmoid probability P. This is consistent with PyTorch convention for
  numerically stable losses and matches the STGANet output interface.
- Dice is computed on the sigmoid of Z.
- BCE uses Z directly via BCEWithLogitsLoss.
- Both losses are pixel-level (no reduction to a scalar Dice per image first)
  to give unbiased gradients on class-imbalanced datasets like HC18.
- Deep supervision: the same loss is applied independently to each auxiliary
  head output; the caller is responsible for summing with appropriate weights.

Args
----
w_dice   : float  Weight on Dice term.       Default: 1.0
w_bce    : float  Weight on BCE term.        Default: 1.0
from_logits : bool  If True (default), forward() expects raw logits Z.
                    If False, expects sigmoid probability P and a small eps
                    is added before log() in BCE to prevent log(0).
eps      : float  Dice smoothing constant.   Default: 1e-6

Forward
-------
    loss = sup_loss(Z, Y)

    Z : Tensor  [B, 1, H, W]  — raw logit (if from_logits=True) or
                                 sigmoid probability (if from_logits=False)
    Y : Tensor  [B, 1, H, W]  — binary ground-truth mask ∈ {0, 1}
    Returns: scalar Tensor (differentiable w.r.t. Z)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupervisedLoss(nn.Module):
    """
    Joint Dice + BCE supervised segmentation loss.

    Designed for binary segmentation (C=1 output channel, sigmoid activation).
    Compatible with the deep supervision output format of STGANet:
        L_total_sup = SupervisedLoss(P_main, Y)
                    + γ_3 * SupervisedLoss(P_aux3, Y_ds3)
                    + γ_2 * SupervisedLoss(P_aux2, Y_ds2)
                    + γ_1 * SupervisedLoss(P_aux1, Y_ds1)
    where Y_dsk is Y downsampled to the auxiliary head resolution.
    """

    def __init__(
        self,
        w_dice: float = 1.0,
        w_bce: float = 1.0,
        from_logits: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        self.w_dice = w_dice
        self.w_bce = w_bce
        self.from_logits = from_logits
        self.eps = eps

        # BCEWithLogitsLoss applies sigmoid internally using the log-sum-exp
        # trick: loss = max(Z,0) - Z*Y + log(1+exp(-|Z|))
        # This is significantly more numerically stable than
        # BCELoss(sigmoid(Z), Y) when Z is very large or very small.
        self._bce = nn.BCEWithLogitsLoss(reduction="mean")

    # ---------------------------------------------------------------------- #
    # Dice loss (soft, differentiable)                                         #
    # ---------------------------------------------------------------------- #

    def _dice_loss(self, P: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Compute soft Dice loss.

        L_dice = 1 - (2 * sum(P*Y) + ε) / (sum(P) + sum(Y) + ε)

        Summation over all pixels in the batch (not per-image, to give
        stable gradients when some images have very small or empty foregrounds).

        Args
        ----
        P : Tensor  [B, 1, H, W]  — sigmoid probability ∈ [0, 1]
        Y : Tensor  [B, 1, H, W]  — binary ground truth ∈ {0, 1}

        Returns
        -------
        loss : scalar Tensor  ∈ [0, 1]
        """
        # Flatten across all spatial and batch dimensions
        P_flat = P.contiguous().view(-1)  # [B*1*H*W]
        Y_flat = Y.contiguous().view(-1)  # [B*1*H*W]

        intersection = (P_flat * Y_flat).sum()  # scalar ≥ 0
        cardinality = P_flat.sum() + Y_flat.sum()  # scalar ≥ 0

        dice_coeff = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        return 1.0 - dice_coeff  # scalar ∈ [0, 1]

    # ---------------------------------------------------------------------- #
    # BCE loss (numerically stable via BCEWithLogitsLoss)                     #
    # ---------------------------------------------------------------------- #

    def _bce_loss(self, Z: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Compute numerically stable binary cross-entropy.

        If from_logits=True: uses BCEWithLogitsLoss (recommended, log-sum-exp stable).
        If from_logits=False: uses standard BCELoss with eps-clamped probabilities.

        Args
        ----
        Z : Tensor  [B, 1, H, W]  — logit OR probability (depends on from_logits)
        Y : Tensor  [B, 1, H, W]  — binary ground truth ∈ {0, 1}

        Returns
        -------
        loss : scalar Tensor ≥ 0
        """
        Y = Y.float()  # ensure float dtype
        if self.from_logits:
            return self._bce(Z, Y)  # log-sum-exp stable
        else:
            # Clamp to [eps, 1-eps] to prevent log(0)
            P_clamped = Z.clamp(self.eps, 1.0 - self.eps)
            return F.binary_cross_entropy(P_clamped, Y, reduction="mean")

    # ---------------------------------------------------------------------- #
    # Forward                                                                  #
    # ---------------------------------------------------------------------- #

    def forward(self, Z: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Compute L_sup = w_dice * L_dice  +  w_bce * L_bce.

        Args
        ----
        Z : Tensor  [B, 1, H, W]  — model output (logit if from_logits=True,
                                     else sigmoid probability)
        Y : Tensor  [B, 1, H, W]  — binary ground-truth mask ∈ {0, 1}

        Returns
        -------
        loss : scalar Tensor  ≥ 0  (differentiable w.r.t. Z)
        """
        # Shape validation
        assert Z.shape == Y.shape, (
            f"SupervisedLoss: shape mismatch Z={Z.shape} vs Y={Y.shape}"
        )
        assert Z.shape[1] == 1, (
            f"SupervisedLoss: expects 1 output channel, got {Z.shape[1]}"
        )

        Y = Y.float()

        # Sigmoid probability for Dice (shared whether input is logit or prob)
        P = torch.sigmoid(Z) if self.from_logits else Z  # [B, 1, H, W]

        loss_dice = self._dice_loss(P, Y)  # scalar
        loss_bce = self._bce_loss(Z, Y)  # scalar

        loss = self.w_dice * loss_dice + self.w_bce * loss_bce

        return loss  # scalar

    def extra_repr(self) -> str:
        return (
            f"w_dice={self.w_dice}, w_bce={self.w_bce}, "
            f"from_logits={self.from_logits}, eps={self.eps}"
        )
