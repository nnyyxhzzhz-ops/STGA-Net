"""
src/models/layers/fusion_adapter.py
=====================================
FeatureFusionAdapter — fuses PVTv2 encoder features with UNet encoder
skip connections at each decoder level.

Mathematical role
-----------------
At decoder level k, two feature streams converge:

  T_k  : Tensor  [B, C_pvt_k,  H_k, W_k]  — PVTv2 transformer feature
  C_k  : Tensor  [B, C_unet_k, H_k, W_k]  — UNet conv encoder skip feature

If their spatial resolutions differ, T_k is bilinearly upsampled to match C_k.
The fusion formula from the STGA-Net blueprint is:

    F_k = Conv3×3( ReLU( Conv1×1(T_k_up) ⊕ C_k ) )  +  C_k

where:
  - Conv1×1 projects T_k from C_pvt_k → C_unet_k channels (channel alignment)
  - ⊕ denotes channel-wise concatenation  [B, 2*C_unet_k, H_k, W_k]
  - Conv3×3 maps [2*C_unet_k → C_unet_k] and integrates spatial context
  - The residual + C_k ensures FusionAdapter is initialised near-identity

The adapter handles arbitrary channel-dimension mismatches gracefully
and is the ONLY place in STGANet where PVTv2 and UNet feature spaces meet.

PVTv2 channel sizes (pvt_v2_b2):
  Stage 1: 64  | Stage 2: 128 | Stage 3: 320 | Stage 4: 512
UNet encoder sizes (matching the conv_block structure):
  Level 1: 64  | Level 2: 128 | Level 3: 256 | Level 4: 512

Args
----
pvt_channels  : int  — number of channels in the PVTv2 feature (C_pvt)
unet_channels : int  — number of channels in the UNet skip feature (C_unet)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureFusionAdapter(nn.Module):
    """
    Fuses one PVTv2 stage feature with one UNet skip-connection feature.

    Forward signature::

        F_k = adapter(T_k, C_k)

    Args (forward)
    --------------
    T_k : Tensor  [B, C_pvt,  H_t, W_t]  — transformer stage feature
    C_k : Tensor  [B, C_unet, H_c, W_c]  — UNet skip feature (target spatial size)

    Returns
    -------
    F_k : Tensor  [B, C_unet, H_c, W_c]  — fused feature map
    """

    def __init__(self, pvt_channels: int, unet_channels: int) -> None:
        super().__init__()

        self.pvt_channels = pvt_channels
        self.unet_channels = unet_channels

        # ------------------------------------------------------------------ #
        # ① Channel alignment: C_pvt → C_unet via 1×1 conv                   #
        #    Lightweight — only pvt_channels × unet_channels parameters.      #
        # ------------------------------------------------------------------ #
        self.channel_align = nn.Sequential(
            nn.Conv2d(pvt_channels, unet_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(unet_channels),
            nn.ReLU(inplace=True),
        )

        # ------------------------------------------------------------------ #
        # ② Spatial integration: [2*C_unet] → C_unet via 3×3 conv            #
        #    Fuses the concatenated (aligned T_k ⊕ C_k) feature pair.        #
        # ------------------------------------------------------------------ #
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(
                2 * unet_channels, unet_channels, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(unet_channels),
        )

        # Initialise fusion_conv to near-zero output so early training
        # keeps the UNet skip path dominant (safe residual initialisation).
        nn.init.zeros_(self.fusion_conv[0].weight)

    def forward(self, T_k: torch.Tensor, C_k: torch.Tensor) -> torch.Tensor:
        """
        Fuse PVTv2 feature T_k with UNet skip feature C_k.

        Step 1: Upsample T_k to match C_k's spatial resolution (if needed).
        Step 2: Align T_k channels to C_unet via 1×1 conv.
        Step 3: Concatenate aligned T_k with C_k along channel dimension.
        Step 4: Integrate via 3×3 conv.
        Step 5: Residual addition of C_k → near-identity at init.

        Args
        ----
        T_k : Tensor  [B, C_pvt,  H_t, W_t]
        C_k : Tensor  [B, C_unet, H_c, W_c]

        Returns
        -------
        F_k : Tensor  [B, C_unet, H_c, W_c]
        """
        B, C_pvt, H_t, W_t = T_k.shape  # PVTv2 feature
        B, C_unet, H_c, W_c = C_k.shape  # UNet skip feature

        # ---- Step 1: Spatial alignment (upsample T_k ➜ H_c × W_c) ─────── #
        if (H_t != H_c) or (W_t != W_c):
            T_k_up = F.interpolate(
                T_k,
                size=(H_c, W_c),
                mode="bilinear",
                align_corners=False,
            )  # [B, C_pvt, H_c, W_c]
        else:
            T_k_up = T_k  # [B, C_pvt, H_c, W_c]

        # ---- Step 2: Channel alignment ──────────────────────────────────── #
        T_k_aligned = self.channel_align(T_k_up)  # [B, C_unet, H_c, W_c]

        # ---- Step 3: Concatenate ─────────────────────────────────────────── #
        fused = torch.cat([T_k_aligned, C_k], dim=1)  # [B, 2*C_unet, H_c, W_c]

        # ---- Step 4: Spatial integration ────────────────────────────────── #
        delta = self.fusion_conv(fused)  # [B, C_unet, H_c, W_c]

        # ---- Step 5: Residual connection ────────────────────────────────── #
        # At initialisation: fusion_conv weights≈0 → delta≈0 → F_k ≈ C_k
        F_k = C_k + delta  # [B, C_unet, H_c, W_c]

        return F_k

    def extra_repr(self) -> str:
        return f"pvt_channels={self.pvt_channels}, unet_channels={self.unet_channels}"
