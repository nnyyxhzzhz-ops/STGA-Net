"""
scripts/eval_stga.py
=====================
STGA-Net evaluation script — computes Dice, IoU, HD95, and ASSD on a
validation or test split.

Supported evaluation modes
---------------------------
  --split validation   : run on the validation fold (default)
  --split test         : run on the held-out test fold

Usage
-----
    python scripts/eval_stga.py \
        --config  configs/stga_net_hc18.yaml \
        --checkpoint saved_models/stga_net_hc18/best.pth \
        --split   validation

    # Different fold:
    python scripts/eval_stga.py \
        --config  configs/stga_net_hc18.yaml \
        --checkpoint saved_models/stga_net_hc18/best.pth \
        --fold    folder1

Metrics
-------
Per-sample:
    Dice  = 2|P∩G| / (|P|+|G|)
    IoU   = |P∩G| / |P∪G|
    HD95  = 95th percentile of symmetric surface distances (in pixels)
    ASSD  = average symmetric surface distance                (in pixels)

All metrics are averaged over the evaluation set and printed as a summary
table. Per-sample values are also written to <result_dir>/eval_metrics.csv.

Device-agnostic design
-----------------------
- No bare .cuda() or .cpu() calls — device is resolved from config.
- All tensor-to-numpy conversions happen on CPU via .cpu().numpy().
"""

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# ---- Project root --------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.super_ultrasound import build_super_dataloaders  # noqa: E402
from src.models.networks.stga_net import STGANet  # noqa: E402
from src.utils.binary import assd, hd95  # noqa: E402
from src.utils.evaluation import AverageMeter  # noqa: E402


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _get_device(cfg: dict) -> torch.device:
    """Resolve device from config — fall back to CPU gracefully."""
    requested = cfg.get("device", "cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cuda":
        logger.warning("CUDA requested but not available — using CPU.")
    return torch.device("cpu")


def _pred_to_binary(logit_or_prob: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
    """
    Convert a [B, 1, H, W] raw-logit tensor to a [B, H, W] uint8
    binary numpy array on CPU.

    STGANet outputs RAW LOGITS (no sigmoid). We apply sigmoid here
    before thresholding at `threshold` (default 0.5).

    Args
    ----
    logit_or_prob : Tensor  [B, 1, H, W]  raw logits from STGANet.
    threshold     : float   Binarisation threshold on probability. Default: 0.5.
    """
    # Apply sigmoid to convert logits → probabilities ∈ (0, 1)
    prob = torch.sigmoid(logit_or_prob).detach().cpu()  # [B, 1, H, W]
    binary = (prob.squeeze(1) >= threshold).numpy().astype(np.uint8)  # [B, H, W]
    return binary


def _mask_to_numpy(mask: torch.Tensor) -> np.ndarray:
    """Convert a [B, 1, H, W] ground-truth mask tensor to [B, H, W] uint8 numpy."""
    return mask.detach().cpu().squeeze(1).numpy().astype(np.uint8)  # [B, H, W]


def _compute_sample_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
) -> dict:
    """
    Compute per-sample Dice, IoU, HD95, ASSD for a single 2D binary image.

    Args
    ----
    pred : np.ndarray  [H, W] uint8 predicted binary mask.
    gt   : np.ndarray  [H, W] uint8 ground-truth binary mask.

    Returns
    -------
    dict with keys: dice, iou, hd95, assd (all floats).
    """
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)

    # Handle edge cases where one or both masks are entirely empty
    if not gt_bool.any() and not pred_bool.any():
        # Both empty — perfect agreement
        return {"dice": 1.0, "iou": 1.0, "hd95": 0.0, "assd": 0.0}
    if not gt_bool.any() or not pred_bool.any():
        # One empty — worst possible score
        return {"dice": 0.0, "iou": 0.0, "hd95": float("nan"), "assd": float("nan")}

    # --- Dice  ---------------------------------------------------------------
    intersection = np.count_nonzero(pred_bool & gt_bool)
    dice = (
        2.0 * intersection / (np.count_nonzero(pred_bool) + np.count_nonzero(gt_bool))
    )

    # --- IoU (Jaccard) -------------------------------------------------------
    union = np.count_nonzero(pred_bool | gt_bool)
    iou = intersection / union if union > 0 else 0.0

    # --- HD95 & ASSD  (from src/utils/binary.py) ----------------------------
    # Both functions expect 2D numpy bool arrays
    try:
        hd95_val = hd95(pred_bool, gt_bool)
    except Exception:
        hd95_val = float("nan")

    try:
        assd_val = assd(pred_bool, gt_bool)
    except Exception:
        assd_val = float("nan")

    return {"dice": dice, "iou": iou, "hd95": hd95_val, "assd": assd_val}


# --------------------------------------------------------------------------
# Evaluation loop
# --------------------------------------------------------------------------


def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    filenames: list = None,
) -> tuple:
    """
    Run full evaluation pass and return per-sample metrics and averages.

    Args
    ----
    model      : nn.Module    Loaded STGA-Net student (eval mode).
    dataloader : DataLoader   Yields (image, mask) pairs.
    device     : torch.device
    threshold  : float         Binarisation threshold.
    filenames  : list[str] or None
        Ordered list of filenames matching the dataloader order.
        If provided, each per_sample entry will include 'filename' and 'prefix'
        (dataset-source prefix extracted from the filename).

    Returns
    -------
    per_sample : list[dict]   One dict per sample with dice/iou/hd95/assd.
    averages   : dict         Mean of each metric over all samples.
    """
    import os as _os
    from PIL import Image

    model.eval()

    meters = {k: AverageMeter() for k in ["dice", "iou", "hd95", "assd"]}
    per_sample = []
    sample_idx = 0
    save_dir = getattr(model, "_save_dir_override", None)
    if save_dir:
        _os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        for img, mask in dataloader:
            # Device placement (device-agnostic — no bare .cuda())
            img = img.to(device, non_blocking=True)  # [B, 1, H, W]
            mask = mask.to(device, non_blocking=True)  # [B, 1, H, W]

            # --- Forward pass (STGANet returns (P_main, [aux...])) ----------
            P_main, _ = model(img)  # [B, 1, H, W]

            # --- Convert to CPU numpy for metric computation ----------------
            pred_batch = _pred_to_binary(P_main, threshold)  # [B, H, W]
            gt_batch = _mask_to_numpy(mask)  # [B, H, W]

            # --- Per-sample metrics -----------------------------------------
            B = pred_batch.shape[0]
            for i in range(B):
                metrics = _compute_sample_metrics(pred_batch[i], gt_batch[i])

                # Build the record
                record = {"sample_id": sample_idx}
                if filenames is not None and sample_idx < len(filenames):
                    fname = filenames[sample_idx]
                    # Prefix = stem without trailing numeric ID
                    # e.g. "HC_00042.png" -> "HC", "BUSI_benign_00012.png" -> "BUSI_benign"
                    stem = _os.path.splitext(fname)[0]
                    parts = stem.rsplit("_", 1)
                    prefix = (
                        parts[0] if (len(parts) == 2 and parts[1].isdigit()) else stem
                    )
                    record["filename"] = fname
                    record["prefix"] = prefix
                else:
                    record["filename"] = ""
                    record["prefix"] = "unknown"
                
                # --- Save Prediction Image if requested ---
                if save_dir:
                    # Save probability map as .npy for exact thresholding later
                    prob_map = torch.sigmoid(P_main[i]).detach().cpu().squeeze().numpy()
                    np.save(_os.path.join(save_dir, f"{record['filename'].replace('.png', '').replace('.jpg', '')}_pred.npy"), prob_map)
                    
                    # Alternatively save binary overlay or grayscale png
                    pred_img = (prob_map * 255).astype(np.uint8)
                    Image.fromarray(pred_img).save(_os.path.join(save_dir, f"{record['filename'].replace('.png', '').replace('.jpg', '')}_pred.png"))
                    
                    # Ensure we also have GT and img for visualization if they aren't saved
                    img_np = img[i].detach().cpu().squeeze().numpy()
                    gt_np = gt_batch[i]
                    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8) * 255
                    Image.fromarray(img_np.astype(np.uint8)).save(_os.path.join(save_dir, f"{record['filename'].replace('.png', '').replace('.jpg', '')}_img.png"))
                    Image.fromarray((gt_np * 255).astype(np.uint8)).save(_os.path.join(save_dir, f"{record['filename'].replace('.png', '').replace('.jpg', '')}_gt.png"))

                record.update(metrics)
                per_sample.append(record)
                sample_idx += 1

                for k, v in metrics.items():
                    if not np.isnan(v):
                        meters[k].update(v)

    averages = {k: m.avg for k, m in meters.items()}
    return per_sample, averages


# --------------------------------------------------------------------------
# CSV export
# --------------------------------------------------------------------------


def _save_csv(per_sample: list, out_path: str) -> None:
    """Write per-sample metrics to a CSV file (with filename and prefix columns)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fieldnames = ["sample_id", "filename", "prefix", "dice", "iou", "hd95", "assd"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_sample)
    logger.info("Per-sample metrics saved to: %s", out_path)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate STGA-Net: Dice, IoU, HD95, ASSD"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config (e.g. configs/stga_net_hc18.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to saved student model checkpoint (.pth)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Binarisation probability threshold (default: 0.5)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="",
        help="Directory to save prediction probability maps and raw images for visualization.",
    )
    args = parser.parse_args()

    # ---- Load config --------------------------------------------------------
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # ---- Device (device-agnostic) -------------------------------------------
    device = _get_device(cfg)
    logger.info("Evaluation device: %s", device)

    # ---- Build model --------------------------------------------------------
    mcfg = cfg.get("model", {})
    model = STGANet(
        img_channels=mcfg.get("img_channels", 1),
        pvt_pretrained=False,  # no pretrained needed — loading checkpoint
        freeze_pvt=False,
        decoder_channels=mcfg.get("decoder_channels", [256, 128, 64, 32]),
        return_full_size=mcfg.get("return_full_size", True),
    ).to(device)

    # ---- Load checkpoint ----------------------------------------------------
    logger.info("Loading checkpoint: %s", args.checkpoint)
    # Try safe loading first; fall back if checkpoint contains non-tensor data
    # (e.g. epoch: int saved by STGATrainer).
    try:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Support both raw state_dict and wrapped checkpoints (from STGATrainer).
    # strict=False: the checkpoint may contain STP register_buffer entries
    # (_stp.sobel_x, _stp.gauss_pre_k, etc.) that are pure math constants and
    # are NOT part of the eval model's parameter list.  They are deterministic
    # and recomputed on first forward pass, so skipping them is safe.
    if "student_state" in ckpt:
        missing, unexpected = model.load_state_dict(ckpt["student_state"], strict=False)
        logger.info("  ↳ Loaded student_state from epoch %d", ckpt.get("epoch", -1))
    else:
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        logger.info("  ↳ Loaded raw model state_dict")

    # Log any non-STP discrepancies so genuine mismatches are visible.
    non_stp_unexpected = [k for k in unexpected if not k.startswith("_stp.")]
    non_stp_missing = [k for k in missing if not k.startswith("_stp.")]
    if non_stp_unexpected:
        logger.warning("Unexpected keys (non-STP): %s", non_stp_unexpected)
    if non_stp_missing:
        logger.warning("Missing keys (non-STP): %s", non_stp_missing)
    logger.info(
        "  Ignored %d STP buffer key(s) (deterministic, safe).",
        len(unexpected) - len(non_stp_unexpected),
    )

    model.eval()

    # ---- Dataset & DataLoader -----------------------------------------------
    dcfg = cfg.get("dataset", {})
    tcfg = cfg.get("training", {})

    dataset_folder = dcfg.get("dataset_folder", "./data/Super_Ultrasound_Dataset")
    batch_size = int(tcfg.get("batch_size", 4))
    num_workers = int(tcfg.get("num_workers", 2))
    val_ratio = float(dcfg.get("val_ratio", 0.20))
    seed = int(cfg.get("experiment", {}).get("seed", 42))
    input_size = tuple(dcfg.get("input_size", [256, 256]))

    # ---- Build DataLoader and get filenames ---------------------------------
    # We access the underlying val dataset to extract filenames for per-organ
    # analysis. build_super_dataloaders returns a DataLoader whose .dataset
    # is a LabeledUltrasoundDataset with a .filenames attribute.
    _, _, val_loader = build_super_dataloaders(
        dataset_root=dataset_folder,
        val_ratio=val_ratio,
        seed=seed,
        batch_size=batch_size,
        num_workers=num_workers,
        target_size=input_size,
    )
    loader = val_loader

    # Extract ordered filenames from the dataset (drop_last=False, no shuffle
    # for val_loader, so order is deterministic and matches the batch iteration).
    val_filenames = getattr(loader.dataset, "filenames", None)
    if val_filenames is None:
        logger.warning(
            "Dataset has no .filenames attribute — per-organ analysis disabled."
        )
    else:
        logger.info(
            "  Val filenames: %d samples across %d unique prefixes",
            len(val_filenames),
            len({f.rsplit("_", 1)[0] for f in val_filenames}),
        )

    logger.info(
        "Evaluating on validation split | %d batches | threshold=%.2f",
        len(loader),
        args.threshold,
    )

    if args.save_dir:
        logger.info(f"Saving prediction maps to {args.save_dir}...")
        model._save_dir_override = args.save_dir

    # ---- Evaluation loop ----------------------------------------------------
    per_sample, averages = evaluate(
        model, loader, device, args.threshold, filenames=val_filenames
    )

    # ---- Print overall summary table ----------------------------------------
    logger.info("")
    logger.info("=" * 56)
    logger.info("  STGA-Net Evaluation Results (validation) — Overall")
    logger.info("=" * 56)
    logger.info("  Dice   : %.4f", averages["dice"])
    logger.info("  IoU    : %.4f", averages["iou"])
    logger.info("  HD95   : %.4f px", averages["hd95"])
    logger.info("  ASSD   : %.4f px", averages["assd"])
    logger.info("  Samples: %d", len(per_sample))
    logger.info("=" * 56)

    # ---- Per-prefix (per-organ) breakdown -----------------------------------
    # Group samples by their dataset-source prefix (e.g. HC, BUSI_benign, ...)
    from collections import defaultdict

    prefix_dice = defaultdict(list)
    prefix_hd95 = defaultdict(list)
    for s in per_sample:
        prefix_dice[s["prefix"]].append(s["dice"])
        if not np.isnan(s["hd95"]):
            prefix_hd95[s["prefix"]].append(s["hd95"])

    if len(prefix_dice) > 1:
        logger.info("")
        logger.info("  %-20s  %6s  %5s  %5s", "Prefix", "N", "Dice", "HD95")
        logger.info("  " + "-" * 46)
        for pfx in sorted(prefix_dice):
            dice_vals = prefix_dice[pfx]
            hd95_vals = prefix_hd95.get(pfx, [])
            mean_dice = float(np.mean(dice_vals))
            mean_hd95 = float(np.mean(hd95_vals)) if hd95_vals else float("nan")
            logger.info(
                "  %-20s  %6d  %5.3f  %5.2f",
                pfx,
                len(dice_vals),
                mean_dice,
                mean_hd95 if not np.isnan(mean_hd95) else -1,
            )
        logger.info("=" * 56)

    # ---- Save per-sample CSV ------------------------------------------------
    result_dir = cfg.get("checkpointing", {}).get("checkpoint_dir", "./result")
    csv_path = os.path.join(result_dir, "eval_metrics_validation.csv")
    _save_csv(per_sample, csv_path)


if __name__ == "__main__":
    main()
