"""
src/models/networks/stga_net.py
================================
STGANet — Structure Tensor-Guided Attention Network.

Architecture overview
---------------------
STGANet is a dual-encoder, ADGM-augmented decoder for binary medical image
segmentation, designed to operate in both fully-supervised and semi-supervised
(Mean Teacher) training regimes.

                          ┌───────────────────────────┐
   Image  [B,C,H,W]  ──►  │ PVTv2-B2 Encoder (frozen) │ T1..T4
                          └───────────────────────────┘
                                        │
   Image  [B,C,H,W]  ──►  UNet Encoder │ C1..C4
                          (conv_block)  │
                                        │
                     ┌──────────────────┘
                     │  STP  (structure tensor, no grad)
                     │  ST1..ST4  [B, 5, H_k, W_k]
                     │
                     ▼ (4-level decoder, coarse-to-fine)
             FeatureFusionAdapter (T_k + C_k → F_k)
             LightweightADGM      (F_k + ST_k → F̃_k)
             TransposeConv upsample → next level
                     │
                     ▼
         4 Segmentation heads → deep supervision outputs
         P_main [B,1,H,W] + [P4, P3, P2] (auxiliary)

Encoder channels
----------------
PVTv2-B2 stages:   [64, 128, 320, 512]  (T1–T4, finest→coarsest)
UNet conv levels:  [64, 128, 256, 512]  (C1–C4, finest→coarsest)
Decoder channels:  [256, 128,  64,  32]  (D4→D3→D2→D1, after fusion)

STP / ADGM
----------
- STP is called ONCE at the start of forward(), computing structure tensor
  maps for all 4 levels in a single pass.
- LightweightADGM is applied at each decoder level AFTER fusion, before
  the transpose-conv upsampling.

Deep supervision
----------------
Returns (P_main, [P_aux3, P_aux2, P_aux1]) where auxiliaries are at
1/8, 1/4, 1/2 the input resolution respectively (bilinearly upsampled
to input size inside forward if return_full_size=True).

Args
----
img_channels    : int    Input image channels (1 grayscale or 3 RGB). Default: 1.
pvt_pretrained  : bool   Load ImageNet-pretrained PVTv2-B2 from timm. Default: True.
freeze_pvt      : bool   Freeze PVTv2 weights (recommended for small datasets). Default: True.
decoder_channels: list   [D4, D3, D2, D1] decoder channel counts. Default: [256,128,64,32].
return_full_size: bool   If True, upsample aux outputs to match P_main spatial size. Default: True.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm

    _TIMM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TIMM_AVAILABLE = False

from src.models.stp import StructureTensorPrecomputation
from src.models.adgm import LightweightADGM
from src.models.layers.fusion_adapter import FeatureFusionAdapter


# ---------------------------------------------------------------------------
# Inlined helper — formerly in src/models/layers/modules.py (now archived).
# conv_block: 2× (Conv3×3 → BN → ReLU), the standard UNet encoder unit.
# ---------------------------------------------------------------------------


class conv_block(nn.Module):  # noqa: N801  (matches original naming)
    """Standard double-convolution block used in the UNet encoder branch.

    Architecture: Conv(3×3)→BN→ReLU → Conv(3×3)→BN→ReLU.
    Inlined here because the source file (modules.py) has been quarantined
    to z_legacy_archive/ along with the legacy CA-Net components.
    """

    def __init__(self, ch_in: int, ch_out: int, drop_out: bool = False) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
        )
        self.dropout = drop_out

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        x = self.conv(x)
        if self.dropout:
            x = nn.Dropout2d(0.5)(x)
        return x


# ---------------------------------------------------------------------------
# PVTv2 channel constants  (pvt_v2_b2 architecture)
# ---------------------------------------------------------------------------
_PVT_CHANNELS = [64, 128, 320, 512]  # stages 1-4 (finest → coarsest)
_UNET_CHANNELS = [64, 128, 256, 512]  # UNet encoder levels (finest → coarsest)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _ConvBnRelu(nn.Module):
    """Simple 3×3 Conv + BN + ReLU block used in the decoder path."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _SegHead(nn.Module):
    """1×1 conv segmentation head — outputs RAW LOGITS (no sigmoid).

    The caller (SupervisedLoss, CSABLoss) applies sigmoid as needed:
    - SupervisedLoss(from_logits=True) uses BCEWithLogitsLoss (log-sum-exp stable)
    - CSABLoss.forward() calls torch.sigmoid() before geometric computations
    """

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)  # [B, 1, H, W]  raw logit — NO sigmoid here


# ---------------------------------------------------------------------------
# STGANet
# ---------------------------------------------------------------------------


class STGANet(nn.Module):
    """
    Structure Tensor-Guided Attention Network.

    Forward signature::

        P_main, aux_outputs = model(img)

    where:
        P_main      : Tensor  [B, 1, H, W]         — main prediction ∈ (0, 1)
        aux_outputs : List of Tensor  [B, 1, H, W]  — [P4, P3, P2] deep supervision
                      (all at full input resolution if return_full_size=True)
    """

    def __init__(
        self,
        img_channels: int = 1,
        pvt_pretrained: bool = True,
        freeze_pvt: bool = True,
        decoder_channels: List[int] = None,
        return_full_size: bool = True,
    ) -> None:
        super().__init__()

        if decoder_channels is None:
            decoder_channels = [256, 128, 64, 32]  # D4, D3, D2, D1

        self.img_channels = img_channels
        self.return_full_size = return_full_size
        self.decoder_channels = decoder_channels

        D4, D3, D2, D1 = decoder_channels

        # ================================================================== #
        # UNet Conv Encoder (4 levels, each doubles channels)                 #
        # ================================================================== #
        # Accepts img_channels-channel input; outputs 4 skip features C1–C4.
        # Uses the existing conv_block primitive (Conv3×3+BN+ReLU ×2).
        C = _UNET_CHANNELS  # [64, 128, 256, 512]

        # Input projection: if img_channels != 3, we need a 1-ch→3-ch adapter
        # for PVTv2 (which expects 3-ch). We handle this separately in forward.
        self.enc1 = conv_block(img_channels, C[0])  # [B, 64,  H,   W  ]
        self.enc2 = conv_block(C[0], C[1])  # [B, 128, H/2, W/2]
        self.enc3 = conv_block(C[1], C[2])  # [B, 256, H/4, W/4]
        self.enc4 = conv_block(C[2], C[3])  # [B, 512, H/8, W/8]
        self.pool = nn.MaxPool2d(2, 2)

        # ================================================================== #
        # PVTv2-B2 Backbone (transformer encoder)                             #
        # ================================================================== #
        if _TIMM_AVAILABLE:
            self.pvt = timm.create_model(
                "pvt_v2_b2",
                pretrained=pvt_pretrained,
                features_only=True,  # return multi-scale features
                out_indices=(0, 1, 2, 3),  # stages 1–4
            )
            # Patch stem expects 3-channel input — wrap with a 1→3 conv if needed
            if img_channels != 3:
                self.pvt_input_proj = nn.Conv2d(
                    img_channels, 3, kernel_size=1, bias=False
                )
                # CRITICAL: Initialize 1x1 conv with 1.0 to perfectly replicate the 1 grayscale
                # channel identically across RGB channels. Default PyTorch random initialization
                # scrambles the image into random colors, rendering the frozen pre-trained ImageNet
                # features less than useless (it actually hurts).
                with torch.no_grad():
                    nn.init.constant_(self.pvt_input_proj.weight, 1.0)
            else:
                self.pvt_input_proj = nn.Identity()

            if freeze_pvt:
                for p in self.pvt.parameters():
                    p.requires_grad_(False)
        else:  # pragma: no cover — timm not installed
            self.pvt = None
            self.pvt_input_proj = None

        # ================================================================== #
        # Structure Tensor Precomputation (zero trainable parameters)         #
        # decoder_level_sizes set dynamically in forward() from input shape.  #
        # Stored here but re-configured at first call.                        #
        # ================================================================== #
        # Sizes will be set in the first forward() call once input H,W known.
        self._stp: Optional[StructureTensorPrecomputation] = None
        self._stp_level_sizes: Optional[List[Tuple[int, int]]] = None

        # ================================================================== #
        # Feature Fusion Adapters (one per decoder level)                     #
        # ================================================================== #
        # Level indices: k=0 coarsest (D4), k=3 finest (D1)
        # PVTv2 coarsest stage = stage 4 → 512 ch, UNet coarsest = 512 ch
        self.adapt4 = FeatureFusionAdapter(_PVT_CHANNELS[3], C[3])  # 512→512
        self.adapt3 = FeatureFusionAdapter(_PVT_CHANNELS[2], C[2])  # 320→256
        self.adapt2 = FeatureFusionAdapter(_PVT_CHANNELS[1], C[1])  # 128→128
        self.adapt1 = FeatureFusionAdapter(_PVT_CHANNELS[0], C[0])  # 64→64

        # ================================================================== #
        # Decoder blocks (upsample + reduce channels + 3×3 conv)              #
        # ================================================================== #
        # D4: fused C4 (512) → upsample → D4 channels
        self.dec4_up = nn.ConvTranspose2d(C[3], D4, kernel_size=2, stride=2)
        self.dec4_conv = _ConvBnRelu(D4 + C[2], D4)  # concat with C3 skip

        # D3: D4 → upsample → D3 channels
        self.dec3_up = nn.ConvTranspose2d(D4, D3, kernel_size=2, stride=2)
        self.dec3_conv = _ConvBnRelu(D3 + C[1], D3)  # concat with C2 skip

        # D2: D3 → upsample → D2 channels
        self.dec2_up = nn.ConvTranspose2d(D3, D2, kernel_size=2, stride=2)
        self.dec2_conv = _ConvBnRelu(D2 + C[0], D2)  # concat with C1 skip

        # ================================================================== #
        # Lightweight ADGM (one per decoder level, applied after fusion)      #
        # ================================================================== #
        self.adgm4 = LightweightADGM(in_channels=C[3])  # on F̃4: 512ch
        self.adgm3 = LightweightADGM(in_channels=D4)  # on D4 feature: 256ch
        self.adgm2 = LightweightADGM(in_channels=D3)  # on D3 feature: 128ch
        self.adgm1 = LightweightADGM(in_channels=D2)  # on D2 feature: 64ch

        # ================================================================== #
        # Segmentation heads (deep supervision)                               #
        # ================================================================== #
        # Input channels to each head (trace the actual forward data flow):
        #   seg_aux3 ← f4_geo output of adgm4(f4, ...)   f4 has C[3]=512 ch
        #   seg_aux2 ← d4_geo output of adgm3(d4_out,...) d4_out has D4 ch
        #   seg_aux1 ← d3_geo output of adgm2(d3_out,...) d3_out has D3 ch
        #   seg_main ← d2_geo [B, D2,       H,   W  ]  after adgm1  (full res)
        self.seg_main = _SegHead(D2)  # main output at full res  (D2 ch)
        self.seg_aux3 = _SegHead(C[3])  # at H/8  — receives 512-ch f4_geo
        self.seg_aux2 = _SegHead(D4)  # at H/4  — receives D4-ch d4_geo
        self.seg_aux1 = _SegHead(D3)  # at H/2  — receives D3-ch d3_geo

    # ---------------------------------------------------------------------- #
    # STP lazy initialisation                                                  #
    # ---------------------------------------------------------------------- #

    def _get_stp(self, img: torch.Tensor) -> StructureTensorPrecomputation:
        """
        Build (or retrieve) the STP module configured for the current input size.
        The STP decoder_level_sizes match the UNet encoder output resolutions.
        """
        B, C, H, W = img.shape
        # Level sizes: H/2, H/4, H/8, H/16  (coarsest last)
        # Decoder processes coarsest→finest:
        #   ST[0]=finest (H/2),  ST[1]=H/4,  ST[2]=H/8,  ST[3]=coarsest (H/16)
        level_sizes = [
            (H // 2, W // 2),  # finest  → used by ADGM1 (D2 level)
            (H // 4, W // 4),  # level 2 → ADGM2
            (H // 8, W // 8),  # level 3 → ADGM3
            (H // 16, W // 16),  # coarsest → ADGM4
        ]
        if self._stp is None or self._stp_level_sizes != level_sizes:
            self._stp = StructureTensorPrecomputation(
                decoder_level_sizes=level_sizes
            ).to(img.device)
            self._stp_level_sizes = level_sizes
        else:
            # Ensure device matches (important after .to(device) calls)
            stp_device = next(iter(self._stp.buffers())).device
            if stp_device != img.device:
                self._stp = self._stp.to(img.device)
        return self._stp

    # ---------------------------------------------------------------------- #
    # Forward                                                                  #
    # ---------------------------------------------------------------------- #

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Full forward pass of STGANet.

        Args
        ----
        img : Tensor  [B, C, H, W]  — normalised input image (C=1 or C=3)
                      H and W must be multiples of 16 (PVTv2 requirement).

        Returns
        -------
        P_main      : Tensor  [B, 1, H, W]
        aux_outputs : List[Tensor]  [P_aux3, P_aux2, P_aux1]
                      Each at full (H, W) if return_full_size=True,
                      else at native decoder resolution.
        """
        B, C_in, H, W = img.shape
        assert H % 16 == 0 and W % 16 == 0, (
            f"STGANet requires H and W divisible by 16, got ({H}, {W})"
        )

        # ================================================================== #
        # STAGE 1: Structure Tensor Precomputation (no grad)                  #
        # ================================================================== #
        stp = self._get_stp(img)
        # st_maps[0] = finest [B,5,H/2,W/2] ... st_maps[3] = coarsest [B,5,H/16,W/16]
        st_maps = stp(img)  # List[Tensor [B,5,H_k,W_k]]

        # ================================================================== #
        # STAGE 2: UNet Conv Encoder                                          #
        # ================================================================== #
        c1 = self.enc1(img)  # [B, 64,  H,   W  ]
        c2 = self.enc2(self.pool(c1))  # [B, 128, H/2, W/2]
        c3 = self.enc3(self.pool(c2))  # [B, 256, H/4, W/4]
        c4 = self.enc4(self.pool(c3))  # [B, 512, H/8, W/8]

        # ================================================================== #
        # STAGE 3: PVTv2 Transformer Encoder                                  #
        # ================================================================== #
        if self.pvt is not None:
            # PVTv2 expects 3-channel input
            img_pvt = self.pvt_input_proj(img)  # [B, 3, H, W]
            pvt_feats = self.pvt(img_pvt)  # list of 4 Tensors
            # pvt_feats[0] ~ [B, 64,  H/4,  W/4]   (stage 1)
            # pvt_feats[1] ~ [B, 128, H/8,  W/8]   (stage 2)
            # pvt_feats[2] ~ [B, 320, H/16, W/16]  (stage 3)
            # pvt_feats[3] ~ [B, 512, H/32, W/32]  (stage 4)
            t1, t2, t3, t4 = pvt_feats
        else:  # timm not installed: skip PVTv2
            t1 = t2 = t3 = t4 = None

        # ================================================================== #
        # STAGE 4: Decoder (coarsest → finest)                               #
        # ================================================================== #

        # ---- Level 4 (coarsest): H/8 × W/8 ─────────────────────────────── #
        # Fuse T4 (stage 4) with C4 (UNet enc4 output)
        if t4 is not None:
            f4 = self.adapt4(t4, c4)  # [B, 512, H/8, W/8]
        else:
            f4 = c4  # fallback: UNet only

        # ADGM on coarsest fused feature (structure tensor at H/8)
        # st_maps[2] has size (H/8, W/8) → matches f4
        f4_geo = self.adgm4(f4, st_maps[2])  # [B, 512, H/8, W/8]

        # Auxiliary seg head 3
        p_aux3 = self.seg_aux3(f4_geo)  # [B, 1, H/8, W/8]

        # ---- Level 3 (D4): H/4 × W/4 ───────────────────────────────────── #
        d4 = self.dec4_up(f4_geo)  # [B, D4, H/4, W/4]
        if t3 is not None:
            f3_fused = self.adapt3(t3, c3)  # [B, 256, H/4, W/4]
        else:
            f3_fused = c3
        d4_cat = torch.cat([d4, f3_fused], dim=1)  # [B, D4+256, H/4, W/4]
        d4_out = self.dec4_conv(d4_cat)  # [B, D4, H/4, W/4]

        # ADGM on D4 level (structure tensor at H/4)
        d4_geo = self.adgm3(d4_out, st_maps[1])  # [B, D4, H/4, W/4]

        # Auxiliary seg head 2
        p_aux2 = self.seg_aux2(d4_geo)  # [B, 1, H/4, W/4]

        # ---- Level 2 (D3): H/2 × W/2 ───────────────────────────────────── #
        d3 = self.dec3_up(d4_geo)  # [B, D3, H/2, W/2]
        if t2 is not None:
            f2_fused = self.adapt2(t2, c2)  # [B, 128, H/2, W/2]
        else:
            f2_fused = c2
        d3_cat = torch.cat([d3, f2_fused], dim=1)  # [B, D3+128, H/2, W/2]
        d3_out = self.dec3_conv(d3_cat)  # [B, D3, H/2, W/2]

        # ADGM on D3 level (structure tensor at H/2)
        d3_geo = self.adgm2(d3_out, st_maps[0])  # [B, D3, H/2, W/2]

        # Auxiliary seg head 1
        p_aux1 = self.seg_aux1(d3_geo)  # [B, 1, H/2, W/2]

        # ---- Level 1 (D2): H × W (full resolution) ─────────────────────── #
        d2 = self.dec2_up(d3_geo)  # [B, D2, H, W]
        if t1 is not None:
            f1_fused = self.adapt1(t1, c1)  # [B, 64, H, W]
            # (t1 is at H/4, upsampled inside adapter)
        else:
            f1_fused = c1

        # Spatial alignment: c1 is [B,64,H,W], but t1/adapter might give H/4
        # → the fusion adapter already does bilinear upsample internally
        # Ensure f1_fused spatial matches d2
        if f1_fused.shape[2:] != d2.shape[2:]:
            f1_fused = F.interpolate(
                f1_fused,
                size=d2.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        d2_cat = torch.cat([d2, f1_fused], dim=1)  # [B, D2+64, H, W]
        d2_out = self.dec2_conv(d2_cat)  # [B, D2, H, W]

        # ADGM on D2 level — we need a struct tensor at H × W.
        # Compute it via bilinear upsample of the finest available (H/2).
        st_full = F.interpolate(
            st_maps[0],
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )  # [B, 5, H, W]
        d2_geo = self.adgm1(d2_out, st_full)  # [B, D2, H, W]

        # Main segmentation head
        P_main = self.seg_main(d2_geo)  # [B, 1, H, W]

        # ================================================================== #
        # STAGE 5: Aux output resolution alignment                            #
        # ================================================================== #
        if self.return_full_size:
            p_aux3 = F.interpolate(
                p_aux3, size=(H, W), mode="bilinear", align_corners=False
            )
            p_aux2 = F.interpolate(
                p_aux2, size=(H, W), mode="bilinear", align_corners=False
            )
            p_aux1 = F.interpolate(
                p_aux1, size=(H, W), mode="bilinear", align_corners=False
            )

        return P_main, [p_aux3, p_aux2, p_aux1]

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        n = self.count_parameters()
        pvt_status = "timm-loaded" if self.pvt is not None else "not available"
        return (
            f"img_channels={self.img_channels}, "
            f"decoder={self.decoder_channels}, "
            f"pvt={pvt_status}, "
            f"trainable_params={n:,}"
        )
