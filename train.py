"""
scripts/train_stga.py
======================
STGA-Net semi-supervised training entry-point.

Usage
-----
    python scripts/train_stga.py --config configs/stga_net_hc18.yaml
    python scripts/train_stga.py --config configs/stga_net_hc18.yaml \
        --resume ./saved_models/last.pth
Design principles
-----------------
- Device-agnostic: NO bare .cuda() or .cpu() — all device placement via
  tensor.to(device) and model.to(device).
- Reproducible: seeds numpy, torch, and random from config['experiment']['seed'].
- Self-contained: reads all hyperparameters from --config YAML; no hardcoded
  training constants in this file.
- Graceful resume: pass --resume <checkpoint.pth> to continue training from
  a saved checkpoint.
"""

import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# ---- Project root on Python path (must be before src.* imports) ----
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.super_ultrasound import build_super_dataloaders  # noqa: E402
from src.datasets.super_ultrasound import infinite_loader  # noqa: E402
from src.engine.mean_teacher import MeanTeacherEngine  # noqa: E402
from src.engine.trainer import STGATrainer  # noqa: E402
from src.models.networks.stga_net import STGANet  # noqa: E402


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# GammaJitter — ultrasound-specific intensity augmentation
# ---------------------------------------------------------------------------


class _GammaJitter:
    """
    Random gamma intensity jitter for grayscale ultrasound images.

    Applies  out = in^γ  with γ ~ Uniform[gamma_lo, gamma_hi].
    This simulates gain/TGC variation common in clinical US scanning
    without altering spatial structure, so it is safe to apply to
    the image channel ONLY (not the mask).

    Args
    ----
    gamma_lo : float  Lower bound of γ range.  Default: 0.7
    gamma_hi : float  Upper bound of γ range.  Default: 1.3
    p        : float  Apply probability.       Default: 0.5
    """

    def __init__(
        self,
        gamma_lo: float = 0.7,
        gamma_hi: float = 1.3,
        p: float = 0.5,
    ) -> None:
        self.gamma_lo = gamma_lo
        self.gamma_hi = gamma_hi
        self.p = p

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Apply random gamma to image tensor [C, H, W] ∈ [0, 1]."""
        if torch.rand(1).item() < self.p:
            gamma = self.gamma_lo + torch.rand(1).item() * (
                self.gamma_hi - self.gamma_lo
            )
            # Clamp input to (eps, 1) to avoid pow(0, γ<1) → NaN
            image = image.clamp(1e-6, 1.0).pow(gamma)
        return image


def _build_augmentations(cfg: dict):
    """
    Build spatial + intensity augmentation transforms.

    Returns
    -------
    transform_labeled   : callable  (image, mask) -> (image, mask)
    transform_unlabeled : callable  image         -> image

    Device-agnostic: all ops work on CPU tensors [C, H, W] scaled to [0, 1].
    No albumentations dependency — uses torchvision only.
    """
    from torchvision.transforms import v2 as T

    aug_cfg = cfg.get("augmentation", {})
    p_flip = float(aug_cfg.get("p_flip", 0.5))
    degrees = float(aug_cfg.get("degrees", 15.0))
    shear = float(aug_cfg.get("shear", 10.0))
    elastic_alpha = float(aug_cfg.get("elastic_alpha", 50.0))
    elastic_sigma = float(aug_cfg.get("elastic_sigma", 5.0))
    # Intensity jitter (gamma)
    gamma_lo = float(aug_cfg.get("gamma_lo", 0.7))
    gamma_hi = float(aug_cfg.get("gamma_hi", 1.3))
    p_gamma = float(aug_cfg.get("p_gamma", 0.5))
    gamma_jitter = _GammaJitter(gamma_lo=gamma_lo, gamma_hi=gamma_hi, p=p_gamma)

    # ---- Unlabeled-specific spatial params (weaker deformation) ------------ #
    # CSAB computes the structure tensor from img_u (the augmented unlabeled
    # image). Heavy Elastic deformation makes img_u's edges non-anatomical,
    # so the structure tensor points in "distorted" directions, causing L_CSAB
    # to penalise incorrect boundary orientations.
    # Using a weaker alpha (20 vs 50) and smaller rotation (10° vs 15°) keeps
    # flip/shear (identity-safe) the same but limits topology disruption.
    elastic_alpha_u = float(aug_cfg.get("elastic_alpha_unlabeled", 20.0))
    elastic_sigma_u = float(aug_cfg.get("elastic_sigma_unlabeled", 5.0))
    degrees_u = float(aug_cfg.get("degrees_unlabeled", 10.0))

    # ---- Labeled branch — joint image+mask spatial + image intensity ----- #
    class _JointTransform:
        """Applies identical spatial transforms to (image, mask) pairs,
        then applies GammaJitter to the image channel only."""

        def __init__(self):
            self.flip_h = T.RandomHorizontalFlip(p=p_flip)
            self.flip_v = T.RandomVerticalFlip(p=p_flip)
            self.rotate = T.RandomRotation(degrees=degrees)
            self.affine = T.RandomAffine(degrees=0, shear=shear)
            self.elastic = T.ElasticTransform(
                alpha=elastic_alpha,
                sigma=elastic_sigma,
            )
            self.gamma = gamma_jitter

        def __call__(self, image: torch.Tensor, mask: torch.Tensor):
            # Spatial transforms: must be applied jointly
            stacked = torch.cat([image, mask], dim=0)
            stacked = self.flip_h(stacked)
            stacked = self.flip_v(stacked)
            stacked = self.rotate(stacked)
            stacked = self.affine(stacked)
            stacked = self.elastic(stacked)
            C = image.shape[0]
            image_out = stacked[:C]
            mask_out = stacked[C:]
            mask_out = (mask_out > 0.5).float()
            # Intensity jitter: image ONLY (mask untouched)
            image_out = self.gamma(image_out)
            return image_out, mask_out

    # ---- Unlabeled branch — weaker spatial deformation ------------------- #
    class _ImageOnlyTransform:
        """Geometry + intensity transforms for unlabeled images (no mask).

        Uses weaker ElasticTransform (alpha_unlabeled < alpha_labeled) and
        smaller rotation range to preserve the topological structure that
        CSAB's structure-tensor calculation relies on.  Flips and shear are
        left at full strength as they do not distort local curvature.
        """

        def __init__(self):
            self.flip_h = T.RandomHorizontalFlip(p=p_flip)
            self.flip_v = T.RandomVerticalFlip(p=p_flip)
            self.rotate = T.RandomRotation(degrees=degrees_u)  # ← weaker
            self.affine = T.RandomAffine(degrees=0, shear=shear)
            self.elastic = T.ElasticTransform(  # ← weaker
                alpha=elastic_alpha_u,
                sigma=elastic_sigma_u,
            )
            self.gamma = gamma_jitter

        def __call__(self, image: torch.Tensor):
            image = self.flip_h(image)
            image = self.flip_v(image)
            image = self.rotate(image)
            image = self.affine(image)
            image = self.elastic(image)
            image = self.gamma(image)
            return image

    return _JointTransform(), _ImageOnlyTransform()


def _set_seed(seed: int) -> None:
    """Set all global random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _get_device(cfg: dict) -> torch.device:
    """Resolve the training device from config (device-agnostic)."""
    requested = cfg.get("device", "cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        logging.warning(
            "CUDA requested but not available — falling back to CPU. "
            "Set device: cpu in config to suppress this warning."
        )
    return torch.device("cpu")


def _build_model(cfg: dict) -> STGANet:
    """Instantiate STGANet from model config."""
    mcfg = cfg["model"]
    return STGANet(
        img_channels=mcfg.get("img_channels", 1),
        pvt_pretrained=mcfg.get("pvt_pretrained", True),
        freeze_pvt=mcfg.get("freeze_pvt", True),
        decoder_channels=mcfg.get("decoder_channels", [256, 128, 64, 32]),
        return_full_size=mcfg.get("return_full_size", True),
    )


def _build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """Build optimizer for STUDENT parameters, supporting Differential LR."""
    ocfg = cfg["training"]["optimizer"]
    otype = ocfg.get("type", "adamw").lower()
    lr = float(ocfg.get("lr", 1e-4))
    backbone_lr = float(ocfg.get("backbone_lr", lr))
    wd = float(ocfg.get("weight_decay", 1e-4))

    # Split parameters: backbone vs decoder/head
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "pvt" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": head_params, "lr": lr},
    ]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})

    if otype == "adamw":
        betas = tuple(ocfg.get("betas", [0.9, 0.999]))
        return torch.optim.AdamW(param_groups, weight_decay=wd, betas=betas)
    if otype == "adam":
        betas = tuple(ocfg.get("betas", [0.9, 0.999]))
        return torch.optim.Adam(param_groups, weight_decay=wd, betas=betas)
    if otype == "sgd":
        momentum = float(ocfg.get("momentum", 0.9))
        return torch.optim.SGD(param_groups, weight_decay=wd, momentum=momentum)

    raise ValueError(f"Unknown optimizer type: {otype}")


def _build_lr_scheduler(optimizer, cfg: dict, max_epoch: int):
    """Build LR scheduler (cosine annealing, warm restarts, or step LR)."""
    scfg = cfg["training"].get("lr_scheduler", {"type": "cosine"})
    stype = scfg.get("type", "cosine").lower()

    if stype == "cosine":
        eta_min = float(scfg.get("eta_min", 1e-6))
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epoch, eta_min=eta_min
        )
    if stype == "cosine_warm_restarts":
        # CosineAnnealingWarmRestarts: restarts every T_0 epochs.
        # Prevents lr from collapsing to near-zero over long training, which
        # caused the training collapse seen in the original run (E150+).
        T_0 = int(scfg.get("T_0", 50))
        T_mult = int(scfg.get("T_mult", 1))
        eta_min = float(scfg.get("eta_min", 1e-6))
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min
        )
    if stype == "steplr":
        step_size = int(scfg.get("step_size", 100))
        gamma = float(scfg.get("gamma", 0.5))
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )
    return None


def _unfreeze_backbone(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    backbone_lr: float,
    head_lr: float,
    logger: logging.Logger,
) -> None:
    """
    Unfreeze all parameters in the PVTv2 backbone and add them as a new
    param_group with a lower learning rate (backbone_lr).

    Simultaneously lower the existing param_group's lr to head_lr to reduce
    the risk of forgetting the representations learned in stage 1.

    This function is idempotent: calling it twice has no additional effect
    because requires_grad is already True after the first call.

    Args
    ----
    model       : STGANet student model (has a .backbone / .encoder attribute).
    optimizer   : The student optimizer whose param_groups we will modify.
    backbone_lr : LR magnitude for backbone parameters in stage 2.
    head_lr     : Reduced LR for head/decoder parameters in stage 2.
    logger      : Logger for informational messages.
    """
    # --- Identify backbone parameters (frozen in stage 1) ---
    # PVTv2 backbone parameters have requires_grad=False when freeze_pvt=True.
    # We set them to True and collect them for the new param_group.
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            param.requires_grad = True
            backbone_params.append(param)

    if not backbone_params:
        logger.info("_unfreeze_backbone: no frozen params found — already unfrozen.")
        return

    n_unfrozen = sum(p.numel() for p in backbone_params)
    logger.info(
        "Stage 2: unfreezing %d backbone params (%s total)",
        len(backbone_params),
        f"{n_unfrozen:,}",
    )

    # --- Reduce existing head/decoder param_group LR to head_lr ---
    for pg in optimizer.param_groups:
        pg["lr"] = head_lr
        logger.info("  param_group lr → head_lr=%.2e (was stage-1 lr)", head_lr)

    # --- Add backbone params as a new param_group with backbone_lr ---
    optimizer.add_param_group({"params": backbone_params, "lr": backbone_lr})
    logger.info("  backbone param_group added with lr=%.2e", backbone_lr)


def _setup_logging(cfg: dict) -> None:
    """Configure Python logging to both console and file."""
    log_dir = cfg.get("logging", {}).get("log_dir", "./logs")
    os.makedirs(log_dir, exist_ok=True)

    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(log_dir, "train.log"), mode="a"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


# ---------------------------------------------------------------------------
# Weighted sampler — balances dataset-source contributions per epoch
# ---------------------------------------------------------------------------


def _build_weighted_sampler(
    dataset,
    num_samples_per_epoch: int,
    logger: logging.Logger = None,
) -> torch.utils.data.WeightedRandomSampler:
    """
    Build a WeightedRandomSampler that equalises per-prefix sample frequency.

    Without weighting, sources with more images (e.g. CAMUS 40×, CAROTID 22×)
    dominate every epoch, causing the model to overfit easy/large subsets while
    underfitting rare ones (BREAST, BUSI_*, DDTI, USSIM_*).

    Strategy (inverse-frequency weighting)
    ----------------------------------------
    For each sample i belonging to prefix p containing N_p samples:

        weight_i = 1 / N_p

    After normalisation every prefix receives exactly the same *total* weight in
    each epoch (i.e. on average the same number of mini-batch slots), regardless
    of how many physical images it has.

    Args
    ----
    dataset             : LabeledUltrasoundDataset (has .filenames list).
    num_samples_per_epoch : Total samples drawn per epoch (= replacement draws).
    logger              : Optional Python logger for diagnostic output.

    Returns
    -------
    WeightedRandomSampler  (replacement=True so every epoch draws a fresh set).
    """
    import math
    from collections import Counter
    from src.datasets.super_ultrasound import _extract_prefix  # already imported

    filenames = dataset.filenames  # ordered list of basenames

    # Count samples per prefix
    prefix_counts = Counter(_extract_prefix(f) for f in filenames)

    # Build per-sample weight vector (Smoothed Weighting: 1 / sqrt(N))
    weights = torch.zeros(len(filenames), dtype=torch.float64)
    for i, fname in enumerate(filenames):
        prefix = _extract_prefix(fname)
        weights[i] = 1.0 / math.sqrt(prefix_counts[prefix])

    if logger is not None:
        logger.info(
            "WeightedSampler prefix distribution (Smoothed 1/sqrt(N) → effective weight):"
        )
        for pfx in sorted(prefix_counts):
            n = prefix_counts[pfx]
            w = 1.0 / math.sqrt(n)
            logger.info("  %-20s  N=%3d  weight=%.4f", pfx, n, w)

    return torch.utils.data.WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=num_samples_per_epoch,
        replacement=True,
    )


def _build_dataloaders(cfg: dict, logger=None):
    """Build labeled-train, unlabeled, and validation DataLoaders.

    Uses the new Super_Ultrasound_Dataset folder layout:
        Labeled_Data/{images,masks} + Unlabeled_Data/images
    The 10% labeled / 90% unlabeled split is on disk.
    An 80/20 train/val split is performed within the labeled pool,
    stratified by dataset prefix.

    If dataset.weighted_sampling is true (default: true), a
    WeightedRandomSampler is applied to the labeled loader so that every
    dataset-source prefix contributes equally each epoch, counteracting the
    CAMUS/CAROTID majority-class bias observed during evaluation.
    """
    dcfg = cfg["dataset"]
    tcfg = cfg["training"]

    dataset_folder = dcfg.get("dataset_folder", "./data/Super_Ultrasound_Dataset")
    batch_size = int(tcfg.get("batch_size", 4))
    num_workers = int(tcfg.get("num_workers", 2))
    val_ratio = float(dcfg.get("val_ratio", 0.20))
    seed = int(cfg.get("experiment", {}).get("seed", 42))

    # Input size from config (default 256×256)
    input_size = tuple(dcfg.get("input_size", [256, 256]))  # (H, W)

    # Build augmentations
    aug_labeled, aug_unlabeled = _build_augmentations(cfg)

    labeled_loader, unlabeled_loader, val_loader = build_super_dataloaders(
        dataset_root=dataset_folder,
        val_ratio=val_ratio,
        seed=seed,
        batch_size=batch_size,
        num_workers=num_workers,
        target_size=input_size,
        transform_labeled=aug_labeled,
        transform_unlabeled=aug_unlabeled,
    )

    # ---- Optional: replace default sequential sampler with weighted sampler --
    # Activated by dataset.weighted_sampling: true in config (default true).
    use_weighted = dcfg.get("weighted_sampling", True)
    if use_weighted:
        labeled_dataset = labeled_loader.dataset
        # num_samples_per_epoch = keep similar total iterations as before
        # (one draw per original labeled sample so epoch length is unchanged)
        n_samples = len(labeled_dataset)
        sampler = _build_weighted_sampler(labeled_dataset, n_samples, logger)

        labeled_loader = torch.utils.data.DataLoader(
            labeled_dataset,
            batch_size=batch_size,
            sampler=sampler,  # WeightedRandomSampler (shuffle=not needed)
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
        if logger is not None:
            logger.info(
                "WeightedRandomSampler active: %d draws/epoch from %d samples",
                n_samples,
                n_samples,
            )

    return labeled_loader, unlabeled_loader, val_loader


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """STGA-Net training entry-point: parse args, build model, train."""
    parser = argparse.ArgumentParser(
        description="Train STGA-Net with semi-supervised Mean Teacher"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML training config (e.g. configs/stga_net_hc18.yaml)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint .pth to resume training from",
    )
    args = parser.parse_args()

    # ---- Load config --------------------------------------------------------
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # ---- Setup --------------------------------------------------------------
    _setup_logging(cfg)
    logger = logging.getLogger(__name__)

    seed = int(cfg.get("experiment", {}).get("seed", 42))
    _set_seed(seed)
    logger.info("Global seed set to %d", seed)

    device = _get_device(cfg)
    logger.info("Training device: %s", device)

    os.makedirs(
        cfg.get("checkpointing", {}).get("checkpoint_dir", "./saved_models"),
        exist_ok=True,
    )

    # ---- Model + Engine -----------------------------------------------------
    logger.info("Building STGANet …")
    student = _build_model(cfg)

    mt_cfg = cfg.get("mean_teacher", {})
    engine = MeanTeacherEngine(
        student,
        ema_decay=float(mt_cfg.get("ema_decay_init", 0.99)),
    ).to(device)

    n_trainable = engine.student.count_parameters()
    logger.info("Student trainable parameters: %s", f"{n_trainable:,}")

    # ---- Optimiser + LR scheduler -------------------------------------------
    max_epoch = int(cfg["training"]["max_epoch"])
    optimizer = _build_optimizer(engine.student, cfg)
    lr_sched = _build_lr_scheduler(optimizer, cfg, max_epoch)

    # ---- DataLoaders --------------------------------------------------------
    logger.info(
        "Building dataloaders (val_ratio=%.0f%%) …",
        float(cfg["dataset"].get("val_ratio", 0.2)) * 100,
    )
    labeled_loader, unlabeled_loader, val_loader = _build_dataloaders(
        cfg, logger=logger
    )
    logger.info(
        "Labeled batches/epoch: %d | Unlabeled batches: %d | Val batches: %d",
        len(labeled_loader),
        len(unlabeled_loader),
        len(val_loader),
    )

    # ---- Trainer config dict ------------------------------------------------
    sscfg = cfg.get("semi_supervised", {})
    csab_cfg = cfg.get("csab", {})

    trainer_cfg = {
        "max_epoch": max_epoch,
        "ramp_up_epochs": int(sscfg.get("ramp_up_epochs", 80)),
        "lambda_max": float(sscfg.get("lambda_max", 0.1)),
        "gamma_deep": float(sscfg.get("gamma_deep", 0.4)),
        "alpha_curv": float(csab_cfg.get("alpha_curv", 0.05)),
        "beta_struct": float(csab_cfg.get("beta_struct", 1.0)),
        "csab_lambda_max": float(csab_cfg.get("csab_lambda_max", 1.0)),
        "ema_decay_init": float(mt_cfg.get("ema_decay_init", 0.99)),
        "ema_decay_max": float(mt_cfg.get("ema_decay_max", 0.999)),
        "grad_clip": float(cfg["training"].get("grad_clip", 1.0)),
        "accumulation_steps": int(cfg["training"].get("accumulation_steps", 1)),
        "log_interval": int(cfg.get("logging", {}).get("log_interval", 10)),
        "num_classes": 2,  # HC18 binary segmentation
    }

    trainer = STGATrainer(
        engine=engine,
        optimizer=optimizer,
        labeled_loader=labeled_loader,
        unlabeled_loader=unlabeled_loader,
        val_loader=val_loader,
        device=device,
        config=trainer_cfg,
    )

    # ---- Resume from checkpoint (optional) ----------------------------------
    if args.resume:
        logger.info("Resuming from checkpoint: %s", args.resume)
        trainer.load_checkpoint(args.resume)

    # ---- Two-stage training config (disabled: unfreeze_epoch=99999) ----------
    ts_cfg = cfg.get("two_stage_training", {})
    unfreeze_epoch = int(ts_cfg.get("unfreeze_epoch", 99999))
    backbone_unfrozen = False  # sentinel (will never fire with unfreeze_epoch=99999)

    # ---- Early stopping config ----------------------------------------------
    es_cfg = cfg.get("early_stopping", {})
    es_patience = int(es_cfg.get("patience", 25))
    es_min_delta = float(es_cfg.get("min_delta", 1e-4))
    es_counter = 0  # consecutive epochs without improvement
    es_triggered = False

    # ---- Training loop ------------------------------------------------------
    is_frozen = cfg["model"].get("freeze_pvt", True)
    logger.info(
        "Starting training: max_epoch=%d | backbone=%s | early_stop_patience=%d",
        max_epoch,
        "frozen" if is_frozen else "unfrozen",
        es_patience,
    )
    ckpt_dir = cfg.get("checkpointing", {}).get("checkpoint_dir", "./saved_models")
    save_interval = int(cfg.get("checkpointing", {}).get("save_interval", 50))
    eval_interval = int(cfg.get("validation", {}).get("eval_interval", 5))

    best_dice = 0.0
    save_best = cfg.get("checkpointing", {}).get("save_best", True)
    save_last = cfg.get("checkpointing", {}).get("save_last", True)
    labeled_iter = iter(infinite_loader(labeled_loader))

    for epoch in range(trainer.current_epoch, max_epoch):
        trainer.current_epoch = epoch

        # ---- (Two-stage training disabled: backbone stays frozen) ----------- #
        # unfreeze_epoch is set to 99999 in config, so this branch never fires.
        # PVTv2-B2's 24.8M params are too large to safely unfreeze on this
        # small dataset; unfreezing caused val_dice collapse (0.64 → 0.40).
        if epoch == unfreeze_epoch and not backbone_unfrozen:
            logger.info("[E%d] backbone unfreeze skipped (disabled).", epoch + 1)
            backbone_unfrozen = True

        # ---- Single-epoch training ----------------------------------------- #
        train_metrics = trainer._train_epoch(epoch, max_epoch, labeled_iter)

        # ---- LR scheduler step --------------------------------------------- #
        if lr_sched is not None:
            lr_sched.step()

        # ---- Periodic validation ------------------------------------------- #
        if (epoch + 1) % eval_interval == 0 or epoch == max_epoch - 1:
            val_metrics = trainer._validate_epoch()
            dice = val_metrics["dice"]

            logger.info(
                "[E%3d] sup=%.4f csab=%.4f cons=%.4f total=%.4f | "
                "val_dice=%.4f | lr=%.2e",
                epoch + 1,
                train_metrics["loss_sup"],
                train_metrics["loss_csab"],
                train_metrics["loss_cons"],
                train_metrics["loss_total"],
                dice,
                optimizer.param_groups[0]["lr"],
            )

            # ---- Best checkpoint ------------------------------------------- #
            if dice > best_dice + es_min_delta:
                best_dice = dice
                es_counter = 0  # Reset early stopping counter
                if save_best:
                    trainer.save_checkpoint(os.path.join(ckpt_dir, "best.pth"))
                    logger.info("  → New best val_dice=%.4f saved.", best_dice)
            else:
                es_counter += 1
                logger.info(
                    "  EarlyStopping: no improvement for %d / %d eval epochs.",
                    es_counter,
                    es_patience,
                )
                if es_counter >= es_patience:
                    logger.info(
                        "  EarlyStopping TRIGGERED at E%d. Best val_dice=%.4f.",
                        epoch + 1,
                        best_dice,
                    )
                    es_triggered = True

        # ---- Periodic checkpoint save -------------------------------------- #
        if (epoch + 1) % save_interval == 0:
            trainer.save_checkpoint(
                os.path.join(ckpt_dir, f"epoch_{epoch + 1:04d}.pth")
            )

        if es_triggered:
            break  # exit training loop cleanly

    # ---- Save final checkpoint --------------------------------------------- #
    if save_last:
        trainer.save_checkpoint(os.path.join(ckpt_dir, "last.pth"))

    logger.info(
        "Training complete. Best val_dice=%.4f  Checkpoint dir: %s",
        best_dice,
        ckpt_dir,
    )


if __name__ == "__main__":
    main()
