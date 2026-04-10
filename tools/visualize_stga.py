# pylint: disable=invalid-name
"""
scripts/visualize_stga.py
=========================
STGA-Net Interpretability Visualization — generates 4 maps from a trained
model and a single input image:

    1. Coherence Map   (C ∈ [0,1] from STP)
    2. Direction Field  (e₁ orientation as HSV color wheel)
    3. ADGM Diffusion  (edge_weight proxy, where ADGM activates)
    4. Boundary Confidence  (sigmoid probability ∈ [0,1])

Usage
-----
    python scripts/visualize_stga.py \
        --config configs/stga_net_hc18.yaml \
        --checkpoint checkpoints/best_model.pth \
        --image   data/Super_Ultrasound_Dataset/Labeled_Data/images/BREAST_001.png \
        --outdir  outputs/vis/

Output
------
    <outdir>/coherence.png
    <outdir>/direction_field.png
    <outdir>/adgm_diffusion.png
    <outdir>/boundary_confidence.png
"""

import argparse
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# ---- Project root --------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.networks.stga_net import STGANet  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Image I/O
# --------------------------------------------------------------------------


def _load_image(path: str, size: int = 256) -> torch.Tensor:
    """Load a single image as [1, 1, H, W] float32 tensor in [0, 1]."""
    img = Image.open(path).convert("L")  # grayscale
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]


def _save_map(arr: np.ndarray, path: str, cmap: str = "viridis") -> None:
    """Save a 2D float array as a colormapped PNG using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.imshow(arr, cmap=cmap, vmin=0, vmax=1)
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", path)


def _save_hsv_direction(e1_x: np.ndarray, e1_y: np.ndarray,
                        coherence: np.ndarray, path: str) -> None:
    """Render the direction field as an HSV image: hue=orientation, sat=C, val=1."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    # Angle ∈ [0, π]  (directions are unsigned: ±e₁ represent the same line)
    angle = np.arctan2(e1_y, e1_x) % math.pi  # [0, π]
    hue = angle / math.pi  # [0, 1]
    sat = np.clip(coherence, 0, 1)
    val = np.ones_like(hue)

    hsv = np.stack([hue, sat, val], axis=-1)  # [H, W, 3]
    rgb = mcolors.hsv_to_rgb(hsv)  # [H, W, 3]

    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.imshow(rgb)
    ax.set_title("Direction Field (hue=θ, sat=C)")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", path)


# --------------------------------------------------------------------------
# Hook-based ADGM extraction
# --------------------------------------------------------------------------


class _ADGMHook:
    """Forward hook that captures edge_gate output (proxy for ADGM activation)."""

    def __init__(self):
        self.edge_weight = None

    def __call__(self, module, input_args, output):
        """Intercept ADGM's edge_gate during forward pass."""
        # ADGM.forward computes edge_weight = self.edge_gate(struct_tensor)
        # We capture struct_tensor from the input and run edge_gate ourselves.
        struct_tensor = input_args[1]  # second arg to ADGM.forward
        self.edge_weight = module.edge_gate(struct_tensor).detach().cpu()


# --------------------------------------------------------------------------
# Main visualisation pipeline
# --------------------------------------------------------------------------


def visualize(
    model: STGANet,
    img_tensor: torch.Tensor,
    device: torch.device,
    outdir: str,
) -> None:
    """Generate and save 4 interpretability maps."""
    os.makedirs(outdir, exist_ok=True)
    model.eval()

    img = img_tensor.to(device)  # [1, 1, H, W]

    # -------------------------------------------------------------------- #
    # 1 & 2 — Coherence + Direction from STP (level 0 = finest scale)       #
    # -------------------------------------------------------------------- #
    stp = model._get_stp(img)  # StructureTensorPrecomputation (lazy init)
    with torch.no_grad():
        struct_list = stp(img)  # list of [1, 5, H_k, W_k]

    # Use finest scale (k=0) for maximum spatial detail
    st0 = struct_list[0]  # [1, 5, H, W]
    # Channels: (λ₁, λ₂, e₁_x, e₁_y, C_coherence)
    coherence = st0[0, 4].cpu().numpy()  # [H, W] ∈ [0, 1]
    e1_x = st0[0, 2].cpu().numpy()  # [H, W]
    e1_y = st0[0, 3].cpu().numpy()  # [H, W]

    _save_map(coherence, os.path.join(outdir, "coherence.png"), cmap="hot")
    _save_hsv_direction(e1_x, e1_y, coherence,
                        os.path.join(outdir, "direction_field.png"))

    # -------------------------------------------------------------------- #
    # 3 — ADGM Diffusion Coefficient (edge_weight from finest ADGM)         #
    # -------------------------------------------------------------------- #
    hook = _ADGMHook()
    # Register hook on the finest ADGM (adgm_1, decoder level 1 = finest)
    handle = model.adgm1.register_forward_hook(hook)

    with torch.no_grad():
        logit, _ = model(img)  # full forward triggers hooks

    handle.remove()

    if hook.edge_weight is not None:
        edge_w = hook.edge_weight[0, 0].numpy()  # [H, W]
        _save_map(edge_w, os.path.join(
            outdir, "adgm_diffusion.png"), cmap="inferno")
    else:
        logger.warning("ADGM hook did not capture edge_weight.")

    # -------------------------------------------------------------------- #
    # 4 — Boundary Confidence (sigmoid of main output)                      #
    # -------------------------------------------------------------------- #
    prob = torch.sigmoid(logit).detach().cpu()  # [1, 1, H, W]
    prob_np = prob[0, 0].numpy()  # [H, W] ∈ [0, 1]
    _save_map(prob_np, os.path.join(outdir, "boundary_confidence.png"),
              cmap="gray")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for STGA-Net visualization."""
    parser = argparse.ArgumentParser(
        description="STGA-Net Interpretability Visualization",
    )
    parser.add_argument(
        "--config", type=str, required=True, help="YAML config file.")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Model checkpoint .pth")
    parser.add_argument(
        "--image", type=str, required=True, help="Input image path (PNG/JPG)")
    parser.add_argument(
        "--outdir", type=str, default="outputs/vis",
        help="Directory to save visualisations")
    parser.add_argument(
        "--size", type=int, default=256,
        help="Resize input to this square size (default: 256)")
    args = parser.parse_args()

    # Load config
    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model
    model = STGANet(
        img_channels=cfg.get("model", {}).get("img_channels", 1),
        pvt_pretrained=False,  # no need for pretrained weights in viz
    ).to(device)

    # Load checkpoint (student weights)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state_key = "student_state" if "student_state" in ckpt else "state_dict"
    model.load_state_dict(ckpt[state_key], strict=False)
    logger.info("Model loaded from %s", args.checkpoint)

    # Load image
    img = _load_image(args.image, size=args.size).to(device)
    logger.info("Image loaded: %s → [1, 1, %d, %d]",
                args.image, args.size, args.size)

    # Generate visualisations
    visualize(model, img, device, args.outdir)
    logger.info("All 4 maps saved to %s", args.outdir)


if __name__ == "__main__":
    main()
