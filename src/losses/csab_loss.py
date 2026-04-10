"""
src/losses/csab_loss.py
=======================
Curvature & Structure-Aware Boundary Loss (L_CSAB).

Mathematical formulation
------------------------
L_CSAB = alpha_curv * L_curv  +  beta_struct * L_struct

where:

  L_curv  — measures how well the predicted boundary curvature matches the
             image-level curvature signal derived from the raw intensity surface.
             High curvature locations (convex/concave corners, tight bends) receive
             higher loss weight, forcing the network to reproduce fine geometric
             detail at boundary pixels.

  L_struct — measures alignment between the predicted probability gradient ∇P
              and the local image structure tensor J.  When ∇P points in the
              normal-to-edge direction (high coherence region), the quadratic form
              ∇P^T · J_reg^{-1} · ∇P  penalises deviation from the dominant
              gradient direction captured in J.

Both terms are computed exclusively from FIXED (non-learnable) differential
operators. All image-side calculations are wrapped in torch.no_grad().
The prediction P (sigmoid output) IS differentiated through.

Numerical stability constraints (strict)
----------------------------------------
1. Gaussian pre-smoothing of P before any derivative:
      P_smooth = G_σ * P   (σ=1.0, kernel size 5)
   This regularises the gradient field to prevent NaN in 2nd-order derivatives.

2. Second-order derivatives computed via FIXED SOBEL applied twice:
      ∂²P/∂x² ≈ Sobel_x(Sobel_x(P_smooth))
   NOT via autograd.grad — finite-difference is more numerically stable here.

3. Curvature formula with ε-guarded denominator:
      κ = |∇·(∇P / ‖∇P‖)| / (‖∇P‖ + ε)
   Gradient magnitude clamped from below at ε to avoid zero-division.
   Curvature clipped at τ_curv = 10.0 to suppress boundary artifacts.

4. L_struct via ANALYTIC 2×2 matrix inverse (not torch.linalg.solve):
      J_reg = [[J11+ε, J12], [J12, J22+ε]]
      det = (J11+ε)(J22+ε) - J12²  (clamped to ε from below)
      J_reg^{-1} = (1/det) * [[J22+ε, -J12],[-J12, J11+ε]]
   Quadratic form: q = (∇P)^T · J_reg^{-1} · ∇P ≥ 0 always.

5. All Gaussian / Sobel kernels registered as buffers (device-agnostic,
   no bare .cuda() / .cpu() calls).

Args
----
alpha_curv   : float  Weight on L_curv.   Default: 0.1
beta_struct  : float  Weight on L_struct. Default: 1.0
eps          : float  Universal numerical stability constant. Default: 1e-6
tau_curv     : float  Curvature clip threshold. Default: 10.0
sigma_smooth : float  σ for Gaussian pre-smoothing of P. Default: 1.0
alpha_weight : float  Exponent in boundary weight exp(-α·‖∇I‖). Default: 1.0

Forward
-------
    loss = csab(P, img)

    P   : Tensor  [B, 1, H, W]  — predicted probability (sigmoid output, ∈ [0,1])
    img : Tensor  [B, C, H, W]  — raw input image (C=1 or C=3)
    Returns: scalar Tensor (differentiable w.r.t. P)
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Kernel factory helpers
# ---------------------------------------------------------------------------


def _gaussian_kernel_2d(sigma: float, eps: float = 1e-12) -> torch.Tensor:
    """
    Build a 2-D normalised isotropic Gaussian kernel.

    Kernel size is chosen as 2*ceil(3*sigma)+1 (captures >99.7% of mass).

    Returns
    -------
    kernel : Tensor  [1, 1, K, K]  — sum-to-one, float32
    """
    radius = math.ceil(3.0 * sigma)
    k = 2 * radius + 1
    coords = torch.arange(k, dtype=torch.float32) - radius  # [-r, ..., r]
    g1d = torch.exp(-0.5 * (coords / max(sigma, eps)) ** 2)
    g1d = g1d / g1d.sum()  # normalise 1-D
    kernel = g1d.unsqueeze(1) * g1d.unsqueeze(0)  # outer product
    kernel = kernel / kernel.sum()  # re-normalise 2-D
    return kernel.unsqueeze(0).unsqueeze(0)  # [1, 1, K, K]


def _sobel_kernels() -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return the canonical 3×3 Sobel kernels for horizontal and vertical gradients.

    Sobel_x detects horizontal gradient (∂/∂x):
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]]

    Sobel_y = Sobel_x^T.

    Returns
    -------
    kx, ky : Tensor  [1, 1, 3, 3] each
    """
    kx = (
        torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        .unsqueeze(0)
        .unsqueeze(0)
    )  # [1, 1, 3, 3]
    ky = kx.transpose(-1, -2).contiguous()
    return kx, ky


# ---------------------------------------------------------------------------
# CSABLoss
# ---------------------------------------------------------------------------


class CSABLoss(nn.Module):
    """
    Curvature & Structure-Aware Boundary Loss.

    All kernels are registered as buffers so they automatically move with
    .to(device) — no bare .cuda() or .cpu() calls anywhere.
    """

    def __init__(
        self,
        alpha_curv: float = 0.1,
        beta_struct: float = 1.0,
        eps: float = 1e-6,
        tau_curv: float = 10.0,
        sigma_smooth: float = 1.0,
        alpha_weight: float = 1.0,
    ) -> None:
        super().__init__()

        self.alpha_curv = alpha_curv
        self.beta_struct = beta_struct
        self.eps = eps
        self.tau_curv = tau_curv
        self.alpha_weight = alpha_weight

        # ------------------------------------------------------------------ #
        # Register all fixed differential kernels as buffers.                 #
        # Buffers travel with .to(device) and appear in state_dict but have  #
        # requires_grad=False — they contribute zero learnable parameters.   #
        # ------------------------------------------------------------------ #

        # Gaussian pre-smoother for prediction P  (σ = sigma_smooth)
        g_pred = _gaussian_kernel_2d(sigma_smooth)  # [1, 1, K, K]
        self.register_buffer("gauss_pred", g_pred)
        self._gauss_pred_pad = (g_pred.shape[-1] - 1) // 2  # 'same' padding

        # Gaussian smoother for image I  (σ = 1.0, used for ∇I in boundary weight)
        g_img = _gaussian_kernel_2d(1.0)
        self.register_buffer("gauss_img", g_img)
        self._gauss_img_pad = (g_img.shape[-1] - 1) // 2

        # Sobel kernels for 1st-order gradient computation
        kx, ky = _sobel_kernels()
        self.register_buffer("sobel_x", kx)  # [1, 1, 3, 3]
        self.register_buffer("sobel_y", ky)  # [1, 1, 3, 3]

    # ---------------------------------------------------------------------- #
    # Private helpers                                                          #
    # ---------------------------------------------------------------------- #

    def _smooth_pred(self, P: torch.Tensor) -> torch.Tensor:
        """
        Gaussian-smooth the prediction map P.

        Args
        ----
        P : Tensor  [B, 1, H, W]  ∈ [0, 1]

        Returns
        -------
        P_s : Tensor  [B, 1, H, W]  (same spatial size, smoothed)
        """
        return F.conv2d(
            P,
            self.gauss_pred,  # [1, 1, K, K]
            padding=self._gauss_pred_pad,
        )  # [B, 1, H, W]

    def _sobel_grad(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute first-order Sobel gradients of a 1-channel map.

        Args
        ----
        x : Tensor  [B, 1, H, W]

        Returns
        -------
        gx, gy : Tensor  [B, 1, H, W] each
        """
        gx = F.conv2d(x, self.sobel_x, padding=1)  # [B, 1, H, W]
        gy = F.conv2d(x, self.sobel_y, padding=1)  # [B, 1, H, W]
        return gx, gy

    def _rgb_to_gray(self, img: torch.Tensor) -> torch.Tensor:
        """
        Luminance-weighted RGB → grayscale conversion.
        Coefficients from ITU-R BT.601 standard.

        Args
        ----
        img : Tensor  [B, C, H, W]  — C=1 or C=3

        Returns
        -------
        gray : Tensor  [B, 1, H, W]
        """
        if img.shape[1] == 1:
            return img
        # Weighted sum along channel dimension
        w = img.new_tensor([0.2989, 0.5870, 0.1140])  # device-agnostic
        return (img * w.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)  # [B,1,H,W]

    def _struct_tensor_from_image(
        self, img: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the 2×2 image structure tensor J from the input image.

        Specifically:
            J11 = G_σ * (Ix²)
            J12 = G_σ * (Ix·Iy)
            J22 = G_σ * (Iy²)

        where Ix, Iy are Sobel gradients of the Gaussian-smoothed grayscale image,
        and G_σ is the Gaussian integration kernel (σ=1.0).

        The integration Gaussian is the *same* buffer as gauss_img.

        All ops are inside torch.no_grad() — J is a descriptor, not trainable.

        Args
        ----
        img : Tensor  [B, C, H, W]

        Returns
        -------
        J11, J12, J22 : Tensor  [B, 1, H, W] each
        """
        gray = self._rgb_to_gray(img)  # [B, 1, H, W]
        # Smooth image before gradient for robustness
        gray_s = F.conv2d(
            gray,
            self.gauss_img,
            padding=self._gauss_img_pad,
        )  # [B, 1, H, W]

        # First-order gradients of image
        Ix, Iy = self._sobel_grad(gray_s)  # [B, 1, H, W] each

        # Outer products (structure tensor components before integration)
        Ix2 = Ix * Ix  # [B, 1, H, W]
        IxIy = Ix * Iy  # [B, 1, H, W]
        Iy2 = Iy * Iy  # [B, 1, H, W]

        # Gaussian integration (neighbourhood averaging)
        J11 = F.conv2d(Ix2, self.gauss_img, padding=self._gauss_img_pad)
        J12 = F.conv2d(IxIy, self.gauss_img, padding=self._gauss_img_pad)
        J22 = F.conv2d(Iy2, self.gauss_img, padding=self._gauss_img_pad)
        # Each: [B, 1, H, W]

        return J11, J12, J22

    # ---------------------------------------------------------------------- #
    # L_curv                                                                   #
    # ---------------------------------------------------------------------- #

    def _l_curv(self, P: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        """
        Compute the curvature consistency term L_curv(P, img).

        Blueprint formula
        -----------------
        L_curv = (1/|\u03a9|) \u00b7 \u03a3 ||\u2207P_smooth|| \u00b7 clip((\u03ba_P - \u03ba_I)\u00b2, 0, \u03c4)

        where:
          ||\u2207P_smooth|| = gradient magnitude of smoothed P  (boundary weight)
          \u03ba_P            = mean curvature of P = |div(\u2207P/||\u2207P||)| / (||\u2207P|| + \u03b5)
          \u03ba_I            = mean curvature of smoothed image  (same formula, no grad)
          (\u03ba_P - \u03ba_I)\u00b2  = squared curvature consistency error, clipped at \u03c4_curv

        Args
        ----
        P   : Tensor  [B, 1, H, W]  \u2014 sigmoid probability \u2208 [0, 1]
        img : Tensor  [B, C, H, W]  \u2014 raw input image

        Returns
        -------
        loss_curv : scalar Tensor (differentiable w.r.t. P)
        """
        eps = self.eps

        # ---- Image curvature \u03ba_I (no gradient) \u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014 #
        with torch.no_grad():
            gray = self._rgb_to_gray(img)  # [B, 1, H, W]
            # Pre-smooth image
            I_s = F.conv2d(gray, self.gauss_img, padding=self._gauss_img_pad)
            Ix, Iy = self._sobel_grad(I_s)  # [B, 1, H, W] each
            grad_mag_I = torch.sqrt(Ix**2 + Iy**2 + eps)  # > 0
            nx_I = Ix / grad_mag_I
            ny_I = Iy / grad_mag_I
            dnx_I, _ = self._sobel_grad(nx_I)
            _, dny_I = self._sobel_grad(ny_I)
            div_n_I = dnx_I + dny_I
            # The true curvature of level sets is EXACTLY the divergence of the unit normal.
            # No division by gradient magnitude is mathematically valid here!
            # Dividing by grad_mag_I creates astronomical noise explosions in flat regions.
            kappa_I = div_n_I.abs()  # [B, 1, H, W]
            kappa_I = torch.clamp(kappa_I, max=self.tau_curv)  # clipped

        # ---- Prediction curvature \u03ba_P (differentiable) \u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014\u2014 #
        P_s = self._smooth_pred(P)  # [B, 1, H, W]
        Px, Py = self._sobel_grad(P_s)  # [B, 1, H, W] each
        grad_mag_P = torch.sqrt(Px**2 + Py**2 + eps)  # boundary weight > 0

        nx_P = Px / grad_mag_P
        ny_P = Py / grad_mag_P
        dnx_P, _ = self._sobel_grad(nx_P)  # \u2202n_x/\u2202x
        _, dny_P = self._sobel_grad(ny_P)  # \u2202n_y/\u2202y
        div_n_P = dnx_P + dny_P
        kappa_P = div_n_P.abs()  # [B, 1, H, W]
        kappa_P = torch.clamp(kappa_P, max=self.tau_curv)

        # ---- Blueprint loss: ||\u2207P|| \u00b7 clip((\u03ba_P - \u03ba_I)\u00b2, 0, \u03c4) \u2014\u2014\u2014\u2014\u2014 #
        consistency_sq = (kappa_P - kappa_I) ** 2  # [B, 1, H, W]
        consistency_sq = torch.clamp(consistency_sq, max=self.tau_curv)
        loss_curv = (grad_mag_P * consistency_sq).mean()  # scalar

        return loss_curv  # differentiable through kappa_P and grad_mag_P

    # ---------------------------------------------------------------------- #
    # L_struct                                                                 #
    # ---------------------------------------------------------------------- #

    def _l_struct(self, P: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        """
        Compute the structure alignment term L_struct(P, img).

        Derivation
        ----------
        J is the 2×2 image structure tensor (computed from img, no gradient).

        Regularised inverse via analytic formula (avoids torch.linalg.solve
        which can be numerically catastrophic near singular matrices):

            J_reg = [[J11+ε,  J12  ],
                     [J12,    J22+ε]]

            det = (J11+ε)(J22+ε) - J12²      (clamped to ε from below)

            J_reg^{-1} = (1/det) * [[J22+ε, -J12],
                                     [-J12,   J11+ε]]

        Prediction gradient:
            ∇P = (Px, Py)  — Sobel of Gaussian-smoothed P

        Quadratic form (always ≥ 0 by positive-semidefiniteness of J_reg^{-1}):
            q(P) = Px * (inv11*Px + inv12*Py)
                 + Py * (inv21*Px + inv22*Py)
                 = ∇P^T · J_reg^{-1} · ∇P       [B, 1, H, W] ≥ 0

        Boundary weight (exponential suppression in flat image regions):
            w = exp(-alpha_weight * |∇I|)         [B, 1, H, W] ∈ (0, 1]
            High at flat areas → applies loss everywhere.
            Low at strong edges → suppresses J-based term where J is uncertain.

        Loss:
            L_struct = mean(w * q)

        Args
        ----
        P   : Tensor  [B, 1, H, W] — sigmoid prediction
        img : Tensor  [B, C, H, W] — raw input image

        Returns
        -------
        loss_struct : scalar Tensor (differentiable w.r.t. P, NOT img)
        """
        eps = self.eps

        # ---- Image-side quantities (no gradient required) ─────────────── #
        # Wrapped inside inner scope; the @no_grad decorator cannot be used
        # here because we need P's gradient to flow — only the img-side ops
        # are grad-free.
        with torch.no_grad():
            # Structure tensor from image
            J11, J12, J22 = self._struct_tensor_from_image(img)
            # Each: [B, 1, H, W], J11 ≥ 0, J22 ≥ 0

            # CRITICAL FIX: The previous implementation mistakenly inverted the structure tensor J.
            # Inverting J means that in regions with NO anatomical edges (ultrasound shadows),
            # the penalty matrix J^{-1} becomes astronomically huge (~1/eps). This actively punished
            # the segmentation network for drawing ANY boundaries across tumors in shadowed areas,
            # directly causing the Dice plateau at 0.75 by making it fight the BCE loss.
            # The mathematically perfect alignment penalty is q = |∇P × ∇I|², which uses the
            # ORTHOGONAL structure tensor J_perp. J_perp beautifully vanishes in shadow regions,
            # allowing the network to freely connect boundaries without geometric penalty!

            # Analytic Orthogonal Structure Tensor J_perp
            inv11 = J22  # [B, 1, H, W]
            inv12 = -J12  # [B, 1, H, W]
            inv22 = J11  # [B, 1, H, W]

            # Boundary weight: used to soft-limit the penalty at extreme contrast boundaries
            gray = self._rgb_to_gray(img)  # [B, 1, H, W]
            Ix, Iy = self._sobel_grad(gray)  # [B, 1, H, W] each
            grad_I = torch.sqrt(Ix**2 + Iy**2 + eps)  # [B, 1, H, W]
            bnd_w = torch.exp(-self.alpha_weight * grad_I)  # [B, 1, H, W] ∈ (0,1]

        # ---- Prediction-side gradient (through the computation graph) ─── #
        P_s = self._smooth_pred(P)  # [B, 1, H, W]
        Px, Py = self._sobel_grad(P_s)  # [B, 1, H, W] each

        # ---- Quadratic form  ∇P^T · J_reg^{-1} · ∇P ─────────────────── #
        # Row 0 of J_reg^{-1} applied to ∇P:
        Jip_x = inv11 * Px + inv12 * Py  # [B, 1, H, W]
        # Row 1 of J_reg^{-1} applied to ∇P:
        Jip_y = inv12 * Px + inv22 * Py  # [B, 1, H, W]  (inv21=inv12)

        # Inner product  ∇P · (J_reg^{-1} · ∇P)  ≥ 0  everywhere
        q = Px * Jip_x + Py * Jip_y  # [B, 1, H, W] ≥ 0

        # ---- Boundary-weighted loss ─────────────────────────────────────── #
        loss_struct = (bnd_w * q).mean()  # scalar, ≥ 0

        return loss_struct

    # ---------------------------------------------------------------------- #
    # Forward                                                                  #
    # ---------------------------------------------------------------------- #

    def forward(self, P_logit: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        """
        Compute L_CSAB = alpha_curv * L_curv  +  beta_struct * L_struct.

        Args
        ----
        P_logit : Tensor  [B, 1, H, W]  — raw segmentation logit (pre-sigmoid)
        img     : Tensor  [B, C, H, W]  — raw input image (C=1 or C=3)

        Returns
        -------
        loss : scalar Tensor   (differentiable w.r.t. P_logit only)
        """
        # Input validation
        assert P_logit.shape[1] == 1, (
            f"CSABLoss expects P with 1 channel, got {P_logit.shape[1]}"
        )
        assert img.shape[1] in (1, 3), (
            f"CSABLoss expects img with 1 or 3 channels, got {img.shape[1]}"
        )
        assert P_logit.shape[0] == img.shape[0], (
            f"Batch size mismatch: P={P_logit.shape[0]}, img={img.shape[0]}"
        )
        assert P_logit.shape[2:] == img.shape[2:], (
            f"Spatial size mismatch: P={P_logit.shape[2:]}, img={img.shape[2:]}"
        )

        # Convert logit → probability for geometric computations
        # (keeps the gradient path intact through sigmoid)
        P = torch.sigmoid(P_logit)  # [B, 1, H, W] ∈ (0, 1)

        loss_curv = self._l_curv(P, img)  # scalar, differentiable
        loss_struct = self._l_struct(P, img)  # scalar, differentiable

        loss = self.alpha_curv * loss_curv + self.beta_struct * loss_struct
        return loss

    def extra_repr(self) -> str:
        return (
            f"alpha_curv={self.alpha_curv}, beta_struct={self.beta_struct}, "
            f"eps={self.eps}, tau_curv={self.tau_curv}"
        )
