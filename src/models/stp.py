"""
src/models/stp.py
=================
Structure Tensor Precomputation (STP) Module.

Mathematical role
-----------------
For an input image I, the 2-D structure tensor at integration scale σ is:

    J_σ(x) = G_σ * (∇I_ρ ∇I_ρᵀ)

where  ∇I_ρ = (I_x, I_y)  are the image partial derivatives obtained by
convolving I with a Sobel kernel at gradient scale ρ, and  G_σ  is a Gaussian
kernel that spatially integrates the outer product of the gradient vector.

Per-pixel eigendecomposition yields:
    λ₁ = 0.5·(J₁₁ + J₂₂ + √((J₁₁ - J₂₂)² + 4·J₁₂²))   (largest eigenvalue)
    λ₂ = 0.5·(J₁₁ + J₂₂ - √((J₁₁ - J₂₂)² + 4·J₁₂²))   (smallest eigenvalue)

Edge coherence (Förstner coherence measure):
    C = (λ₁ - λ₂)² / ((λ₁ + λ₂)² + ε)   ∈ [0, 1]

Principal eigenvector (edge-normal / gradient direction):
    e₁ = normalize([J₁₂,  λ₁ - J₁₁])

Engineering constraints
-----------------------
* ZERO trainable parameters — this module is pure math.
* All operations run inside torch.no_grad(); gradients never flow through here.
* Kernels are stored via register_buffer so they move with model.to(device).
* Multi-scale outputs are bilinearly resized to match decoder level resolutions.

Output per scale k:
    struct_tensor_k : Tensor  [B, 5, H_k, W_k]
    Channel order: (λ₁, λ₂, e₁_x, e₁_y, C)
"""

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Kernel factory helpers (executed at module init, no autograd)
# ---------------------------------------------------------------------------


def _make_sobel_kernels() -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Standard 3×3 Sobel kernels for ∂/∂x and ∂/∂y.

    Sobel_x  detects vertical edges  (responds to horizontal intensity change)
    Sobel_y  detects horizontal edges (responds to vertical  intensity change)

    Both returned as  [1, 1, 3, 3]  float32 tensors so they can be directly
    used with F.conv2d on a single-channel grayscale map.
    """
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
    ).view(1, 1, 3, 3)  # [1, 1, 3, 3]

    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
    ).view(1, 1, 3, 3)  # [1, 1, 3, 3]

    return sobel_x, sobel_y


def _make_gaussian_kernel(sigma: float, kernel_size: int = 0) -> torch.Tensor:
    """
    Build a normalised 2-D Gaussian kernel for spatial integration.

    Args:
        sigma       : Standard deviation in pixels.
        kernel_size : Must be odd. If 0, auto-computed as 2*ceil(3σ)+1.

    Returns:
        kernel : Tensor  [1, 1, K, K]  (normalises to 1 over all pixels)
    """
    if kernel_size == 0:
        # Truncate at ±3σ and ensure odd size
        radius = math.ceil(3.0 * sigma)
        kernel_size = 2 * radius + 1

    # Ensure odd kernel size for symmetric padding
    if kernel_size % 2 == 0:
        kernel_size += 1

    half = kernel_size // 2
    xs = torch.arange(-half, half + 1, dtype=torch.float32)
    ys = torch.arange(-half, half + 1, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [K, K]

    # G(x,y) = exp(-(x²+y²) / (2σ²))
    kernel = torch.exp(-(grid_x**2 + grid_y**2) / (2.0 * sigma**2))
    kernel = kernel / kernel.sum()  # normalise so kernel sums to 1
    return kernel.view(1, 1, kernel_size, kernel_size)  # [1, 1, K, K]


# ---------------------------------------------------------------------------
# Main module
# ---------------------------------------------------------------------------


class StructureTensorPrecomputation(nn.Module):
    """
    Multi-scale Structure Tensor Precomputation (STP).

    Architecture coupling
    ---------------------
    The decoder has 4 levels, indexed 0..3 from finest to coarsest.
    Each level k operates at a different spatial resolution and thus needs
    a structure tensor computed at a matching scale:

        k=0 (Level 1, finest):   σ_pre=1.0, σ_int=1.0  → fine boundary detail
        k=1 (Level 2):           σ_pre=1.0, σ_int=2.0  → local edge structure
        k=2 (Level 3):           σ_pre=1.5, σ_int=3.0  → mid-scale structure
        k=3 (Level 4, coarsest): σ_pre=1.5, σ_int=4.0  → coarse organ outline

    σ_pre : pre-smoothing Gaussian scale (applied to I before Sobel)
    σ_int : integration Gaussian scale (applied after outer-product)

    Args:
        decoder_level_sizes : List of (H_k, W_k) tuples for each decoder level,
                              ordered finest (k=0) to coarsest (k=3).
                              e.g. [(128,128), (64,64), (32,32), (16,16)] for 256×256 input.
        eps                 : Small constant for numerical stability. Default: 1e-7.
    """

    # Per-level (σ_pre, σ_int) pairs — finest to coarsest
    SCALE_PARAMS: List[Tuple[float, float]] = [
        (1.0, 1.0),  # k=0  → Level 1 (finest)
        (1.0, 2.0),  # k=1  → Level 2
        (1.5, 3.0),  # k=2  → Level 3
        (1.5, 4.0),  # k=3  → Level 4 (coarsest)
    ]

    def __init__(
        self,
        decoder_level_sizes: List[Tuple[int, int]],
        eps: float = 1e-7,
    ) -> None:
        super().__init__()

        assert len(decoder_level_sizes) == 4, (
            "Expected exactly 4 decoder levels (finest → coarsest)."
        )
        self.decoder_level_sizes = decoder_level_sizes
        self.eps = eps

        # ------------------------------------------------------------------ #
        # Register ALL kernels as non-trainable buffers.                       #
        # They are pure math constants and must NEVER appear in optimizer.     #
        # ------------------------------------------------------------------ #

        # Shared Sobel kernels (same for all scales)
        sobel_x, sobel_y = _make_sobel_kernels()
        self.register_buffer("sobel_x", sobel_x)  # [1, 1, 3, 3]
        self.register_buffer("sobel_y", sobel_y)  # [1, 1, 3, 3]

        # Per-scale Gaussian kernels (pre-smoothing and integration)
        for k, (sigma_pre, sigma_int) in enumerate(self.SCALE_PARAMS):
            gauss_pre = _make_gaussian_kernel(sigma_pre)
            gauss_int = _make_gaussian_kernel(sigma_int)
            # Naming convention: gauss_pre_k, gauss_int_k
            self.register_buffer(f"gauss_pre_{k}", gauss_pre)
            self.register_buffer(f"gauss_int_{k}", gauss_int)

    # ---------------------------------------------------------------------- #
    # Internal helpers — all called under torch.no_grad()                    #
    # ---------------------------------------------------------------------- #

    def _rgb_to_gray(self, img: torch.Tensor) -> torch.Tensor:
        """
        Convert an RGB image to grayscale using the luminance formula.

        Args:
            img : Tensor  [B, 3, H, W]  float32, values in [0, 1] or normalised

        Returns:
            gray : Tensor  [B, 1, H, W]
        """
        # Rec. 601 luminance weights
        r = img[:, 0:1, :, :]  # [B, 1, H, W]
        g = img[:, 1:2, :, :]  # [B, 1, H, W]
        b = img[:, 2:3, :, :]  # [B, 1, H, W]
        gray = 0.299 * r + 0.587 * g + 0.114 * b  # [B, 1, H, W]
        return gray

    def _gaussian_smooth(
        self, x: torch.Tensor, gauss_kernel: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply a Gaussian kernel to a single-channel image via F.conv2d.

        Args:
            x            : Tensor  [B, 1, H, W]
            gauss_kernel : Tensor  [1, 1, K, K]

        Returns:
            smoothed : Tensor  [B, 1, H, W]
        """
        padding = gauss_kernel.shape[-1] // 2  # same-size output
        return F.conv2d(x, gauss_kernel, padding=padding)  # [B, 1, H, W]

    def _compute_gradients(
        self, img_smooth: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute image partial derivatives using fixed Sobel convolutions.

        NOTE: We deliberately use F.conv2d with fixed (registered) kernels
        instead of torch.autograd.grad. This avoids second-order graph
        construction and is numerically cleaner.

        Args:
            img_smooth : Tensor  [B, 1, H, W]  (pre-smoothed grayscale)

        Returns:
            Ix : Tensor  [B, 1, H, W]  — ∂I/∂x
            Iy : Tensor  [B, 1, H, W]  — ∂I/∂y
        """
        # sobel_x, sobel_y are [1, 1, 3, 3] buffers
        Ix = F.conv2d(img_smooth, self.sobel_x, padding=1)  # [B, 1, H, W]
        Iy = F.conv2d(img_smooth, self.sobel_y, padding=1)  # [B, 1, H, W]
        return Ix, Iy

    def _compute_structure_tensor_components(
        self,
        Ix: torch.Tensor,
        Iy: torch.Tensor,
        gauss_int: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the three unique entries of the 2×2 structure tensor J:

            J = G_σ * [[I_x·I_x,  I_x·I_y],
                        [I_x·I_y,  I_y·I_y]]

        where * denotes convolution (spatial averaging).

        Args:
            Ix       : Tensor  [B, 1, H, W]
            Iy       : Tensor  [B, 1, H, W]
            gauss_int: Tensor  [1, 1, K, K]

        Returns:
            J11 : Tensor  [B, 1, H, W]  — smoothed  I_x²
            J12 : Tensor  [B, 1, H, W]  — smoothed  I_x·I_y
            J22 : Tensor  [B, 1, H, W]  — smoothed  I_y²
        """
        # Outer product components
        IxIx = Ix * Ix  # [B, 1, H, W]
        IxIy = Ix * Iy  # [B, 1, H, W]
        IyIy = Iy * Iy  # [B, 1, H, W]

        # Spatial integration via Gaussian convolution
        padding = gauss_int.shape[-1] // 2
        J11 = F.conv2d(IxIx, gauss_int, padding=padding)  # [B, 1, H, W]
        J12 = F.conv2d(IxIy, gauss_int, padding=padding)  # [B, 1, H, W]
        J22 = F.conv2d(IyIy, gauss_int, padding=padding)  # [B, 1, H, W]

        return J11, J12, J22

    def _eigendecompose(
        self,
        J11: torch.Tensor,
        J12: torch.Tensor,
        J22: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Analytically compute eigenvalues and principal eigenvector of the
        2×2 symmetric matrix J = [[J11, J12], [J12, J22]] per pixel.

        Eigenvalues (closed-form for 2×2 symmetric matrices):
            disc  = sqrt((J11 - J22)² + 4·J12²  + ε)
            λ₁    = 0.5·(J11 + J22 + disc)   ≥  λ₂
            λ₂    = 0.5·(J11 + J22 - disc)

        Principal eigenvector e₁ (for λ₁, points along gradient / edge-normal):
            Unnormalised: [J12,  λ₁ - J11]
            Normalised:   e₁ / ‖e₁‖

            Special case: when J12 ≈ 0 and J11 ≥ J22, e₁ = (1, 0)
                          (handled naturally by the formula when disc ≈ J11-J22)

        Coherence (Förstner, 1986):
            C = (λ₁ - λ₂)² / ((λ₁ + λ₂)² + ε)

        Args:
            J11, J12, J22 : each Tensor  [B, 1, H, W]

        Returns:
            lambda1    : Tensor  [B, 1, H, W]  — largest eigenvalue  ≥ 0
            lambda2    : Tensor  [B, 1, H, W]  — smallest eigenvalue ≥ 0
            e1_x       : Tensor  [B, 1, H, W]  — x-component of unit e₁
            e1_y       : Tensor  [B, 1, H, W]  — y-component of unit e₁
            coherence  : Tensor  [B, 1, H, W]  — ∈ [0, 1]
        """
        eps = self.eps

        # ---------- Eigenvalues ------------------------------------------- #
        trace = J11 + J22  # [B, 1, H, W]
        diff = J11 - J22  # [B, 1, H, W]

        # Discriminant — add eps before sqrt to avoid sqrt(0) gradient blow-up
        discriminant = torch.sqrt(diff * diff + 4.0 * J12 * J12 + eps)
        # [B, 1, H, W]

        lambda1 = 0.5 * (trace + discriminant)  # [B, 1, H, W]
        lambda2 = 0.5 * (trace - discriminant)  # [B, 1, H, W]

        # Numerical guard: λ₂ cannot be strictly negative (symmetric PSD matrix)
        # Small negative values can appear due to float rounding.
        lambda2 = torch.clamp(lambda2, min=0.0)  # [B, 1, H, W]

        # ---------- Principal eigenvector e₁ (for λ₁) -------------------- #
        #
        # For the 2×2 symmetric matrix [[J11, J12], [J12, J22]], the eigenvector
        # for λ₁ is the null space of [[J11-λ₁, J12], [J12, J22-λ₁]].
        #
        # Row 1 gives:  (J11 - λ₁)v_x + J12·v_y = 0
        #   → candidate A: v = [J12,  λ₁ - J11]
        # Row 2 gives:  J12·v_x + (J22 - λ₁)v_y = 0
        #   → candidate B: v = [λ₁ - J22,  J12]
        #
        # Both are algebraically correct.  The KEY issue is numerical:
        # When the gradient is axis-aligned (e.g. J11 >> J22, J12 ≈ 0):
        #   λ₁ ≈ J11  →  candidate A = [≈0, J11-J11≈0]  ← near-zero, DEGENERATE
        #   candidate B = [J11-J22≈J11, ≈0]             ← well-defined ✓
        # We select whichever candidate has **larger squared norm**.
        # This is equivalent to Olver's 2013 robust eigenvector formula.

        # Candidate A (from row 1)
        v_a_x = J12  # [B, 1, H, W]
        v_a_y = lambda1 - J11  # [B, 1, H, W]
        norm_a_sq = v_a_x**2 + v_a_y**2  # [B, 1, H, W]

        # Candidate B (from row 2)
        v_b_x = lambda1 - J22  # [B, 1, H, W]
        v_b_y = J12  # [B, 1, H, W]
        norm_b_sq = v_b_x**2 + v_b_y**2  # [B, 1, H, W]

        # Differentiable selection: use B where it has strictly larger norm.
        # Implemented as a weighted blend (gradient-safe, avoids hard indexing).
        use_b = (norm_b_sq >= norm_a_sq).to(J11.dtype)  # [B, 1, H, W] ∈ {0, 1}
        e1_x_raw = use_b * v_b_x + (1.0 - use_b) * v_a_x  # [B, 1, H, W]
        e1_y_raw = use_b * v_b_y + (1.0 - use_b) * v_a_y  # [B, 1, H, W]

        # Normalise to unit vector.
        # The selected candidate always has ‖v‖² = max(norm_a_sq, norm_b_sq) ≥
        # discriminant²/4 > 0, so the norm can never collapse to 0.
        # The eps guard below handles the residual numerical edge case.
        e1_norm = torch.sqrt(e1_x_raw**2 + e1_y_raw**2 + eps)
        # [B, 1, H, W] > 0
        e1_x = e1_x_raw / e1_norm  # [B, 1, H, W], ‖e₁‖=1
        e1_y = e1_y_raw / e1_norm  # [B, 1, H, W]

        # ---------- Coherence --------------------------------------------- #
        # C = (λ₁ - λ₂)² / ((λ₁ + λ₂)² + ε_coh)
        #
        # The two ε values MUST be different:
        #   eps      (1e-7): used inside sqrt(discriminant) to prevent sqrt(0) gradient.
        #   eps_coh  (1e-4): used in the coherence denominator.
        #
        # WHY a larger eps_coh?
        #   In a flat image: J₁₁=J₁₂=J₂₂=0 → trace=0, discriminant=√ε≈3.16×10⁻⁴
        #   → numerator = discriminant² ≈ ε = 1e-7
        #   → denominator = trace² + ε = 0 + 1e-7 ← same order as numerator!
        #   → C ≈ 1e-7/1e-7 = 1.0  ← WRONG (flat image should give C ≈ 0)
        #
        #   With eps_coh = 1e-4:
        #   → denominator = 0 + 1e-4 >> 1e-7 → C ≈ 1e-7/1e-4 = 1e-3 ≈ 0  ✓
        #
        # For real edges: trace = λ₁+λ₂ >> 0, so eps_coh is negligible → C ≈ 1 ✓
        eps_coh = (
            eps * 1000.0
        )  # coherence denominator stabiliser (1e-4 for default eps=1e-7)

        numerator = (lambda1 - lambda2) ** 2  # [B, 1, H, W] ≥ 0
        denominator = (lambda1 + lambda2) ** 2 + eps_coh  # [B, 1, H, W] > 0
        coherence = numerator / denominator  # [B, 1, H, W] ∈ [0, 1)

        return lambda1, lambda2, e1_x, e1_y, coherence

    def _compute_at_scale(self, gray: torch.Tensor, scale_idx: int) -> torch.Tensor:
        """
        Compute the 5-channel structure tensor descriptor at one scale.

        Args:
            gray      : Tensor  [B, 1, H, W]  full-resolution grayscale
            scale_idx : int  ∈ {0, 1, 2, 3}

        Returns:
            struct_tensor : Tensor  [B, 5, H, W]
                            Channels: (λ₁, λ₂, e₁_x, e₁_y, C)
        """
        # Retrieve the registered buffers for this scale
        gauss_pre: torch.Tensor = getattr(self, f"gauss_pre_{scale_idx}")
        gauss_int: torch.Tensor = getattr(self, f"gauss_int_{scale_idx}")

        # Step 1: Pre-smooth the grayscale image at scale σ_pre
        # This suppresses noise before derivative computation — critical for
        # numerical stability of the 2nd-order terms used in L_curv later.
        I_smooth = self._gaussian_smooth(gray, gauss_pre)  # [B, 1, H, W]

        # Step 2: Compute spatial derivatives via fixed Sobel convolutions
        Ix, Iy = self._compute_gradients(I_smooth)  # [B, 1, H, W] each

        # Step 3: Outer-product integration → structure tensor components
        J11, J12, J22 = self._compute_structure_tensor_components(
            Ix, Iy, gauss_int
        )  # [B, 1, H, W] each

        # Step 4: Analytical eigendecomposition
        lambda1, lambda2, e1_x, e1_y, coherence = self._eigendecompose(
            J11, J12, J22
        )  # [B, 1, H, W] each

        # Step 5: Pack the 5-channel descriptor
        struct_tensor = torch.cat(
            [lambda1, lambda2, e1_x, e1_y, coherence], dim=1
        )  # [B, 5, H, W]

        return struct_tensor

    # ---------------------------------------------------------------------- #
    # Forward pass                                                            #
    # ---------------------------------------------------------------------- #

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> List[torch.Tensor]:
        """
        Compute multi-scale structure tensor fields for all 4 decoder levels.

        This method is decorated with @torch.no_grad() to enforce that STP
        consumes zero gradient memory. This is architecturally required because:
        1. STP is a deterministic mathematical pre-processing step, not a
           learnable transformation.
        2. Backpropagating through eigendecomposition near λ₁ ≈ λ₂ is
           numerically catastrophic. Our loss functions (L_CSAB) are computed
           on the *network output*, not through STP.

        Args:
            img : Tensor  [B, C, H, W]
                  C = 1 (grayscale) or 3 (RGB). Values should be normalised
                  (e.g. after ImageNet mean/std normalisation) but this method
                  is robust to arbitrary scales.

        Returns:
            struct_tensors : List of 4 Tensors, each  [B, 5, H_k, W_k]
                             Index 0 → finest  (Level 1 decoder)
                             Index 3 → coarsest (Level 4 decoder)
                             Channels: (λ₁, λ₂, e₁_x, e₁_y, C)
        """
        B, C, H, W = img.shape  # [B, C, H, W]

        # ---- Step 0: Convert to single-channel grayscale ---- #
        if C == 3:
            gray = self._rgb_to_gray(img)  # [B, 1, H, W]
        elif C == 1:
            gray = img  # [B, 1, H, W]
        else:
            raise ValueError(
                f"STP expects 1-channel (gray) or 3-channel (RGB) input, got C={C}."
            )

        # ---- Step 1–4: Compute structure tensor at each scale ---- #
        struct_tensors: List[torch.Tensor] = []
        for k in range(4):
            # Compute the full-resolution structure tensor descriptor at this scale
            st_full = self._compute_at_scale(gray, k)  # [B, 5, H, W]

            # ---- Step 5: Downsample to decoder level resolution ---- #
            # Each decoder level k has a specific spatial resolution H_k × W_k.
            H_k, W_k = self.decoder_level_sizes[k]
            if (H_k != H) or (W_k != W):
                # Bilinear interpolation; align_corners=False is standard for
                # feature maps and ensures consistent boundary treatment.
                st_k = F.interpolate(
                    st_full,
                    size=(H_k, W_k),
                    mode="bilinear",
                    align_corners=False,
                )  # [B, 5, H_k, W_k]
            else:
                st_k = st_full  # [B, 5, H, W]

            # ---- Post-interpolation clamping + eigenvector re-normalisation ---- #
            # Even without interpolation (H_k=H), we always run this block for
            # consistency — the clone() is cheap.
            st_k_post = st_k.clone()

            # Clamp eigenvalues to non-negative (float rounding after interp may
            # produce tiny negatives)
            st_k_post[:, 0:2, :, :] = torch.clamp(st_k[:, 0:2, :, :], min=0.0)

            # Clamp coherence to [0, 1]  (bilinear interp can push marginally outside)
            st_k_post[:, 4:5, :, :] = torch.clamp(st_k[:, 4:5, :, :], 0.0, 1.0)

            # Re-normalise e₁ after bilinear interpolation.
            # Bilinear interp interpolates e1_x and e1_y independently as scalars.
            # If two adjacent pixels have opposite-direction unit vectors (common in
            # random images), the interpolated vector has ‖e₁‖ << 1 or even ≈ 0.
            # We restore unit norm here so the ADGM direction_mlp always receives
            # a valid orientation signal.
            e1_x = st_k[:, 2:3, :, :]  # [B, 1, H_k, W_k]
            e1_y = st_k[:, 3:4, :, :]  # [B, 1, H_k, W_k]
            # Use eps² (1e-14) here, NOT eps (1e-7).
            # The deviation from unit-norm after normalisation is bounded by
            # eps_guard / (2 * ‖v‖²). With eps=1e-7 and ‖v‖~0.004, this gives
            # deviation≈0.0028, which fails the 1e-3 test threshold.
            # With eps²=1e-14, the maximum deviation is ~2.8e-10 — negligible.
            # This guard only exists to prevent division-by-zero; it never fires
            # for physically meaningful vectors (guaranteed non-zero by the
            # dual-option eigenvector formula upstream).
            eps_renorm = self.eps * self.eps  # [scalar] = 1e-14
            e1_norm = torch.sqrt(e1_x**2 + e1_y**2 + eps_renorm)
            # [B, 1, H_k, W_k] > 0
            st_k_post[:, 2:3, :, :] = e1_x / e1_norm  # [B, 1, H_k, W_k], ‖e₁‖≈1.0
            st_k_post[:, 3:4, :, :] = e1_y / e1_norm  # [B, 1, H_k, W_k]

            struct_tensors.append(st_k_post)  # [B, 5, H_k, W_k]

        # Returns list of 4 tensors: index 0 (finest) → index 3 (coarsest)
        return struct_tensors
