# pylint: disable=invalid-name  # P, Y, P_main etc. are standard ML math notation
"""
src/engine/trainer.py
======================
STGATrainer — orchestrates the semi-supervised STGA-Net training loop.

Loss formulation (per iteration)
---------------------------------
Labeled batch  (x_l, y_l):
    L_labeled = SupervisedLoss(P_student, y_l)                  [Dice + BCE]
              + γ_deep * Σ_k SupervisedLoss(aux_k, y_l)         [deep supervision]
              + λ(t) * CSABLoss(P_student, x_l)                 [boundary geometry]

Unlabeled batch  (x_u):
    P_teacher = sg(teacher(x_u))   ← stop-gradient pseudo-label
    L_unlabeled = MSELoss(P_student_u, P_teacher)               [consistency]
                + λ_geo(t) * CSABLoss(P_student_u, x_u)        [geometry reg]

    L_total = L_labeled + lambda_u(t) * L_unlabeled

where:
    λ(t)      = lambda_schedule(epoch, ..., lambda_max=config.alpha_curv)
    lambda_u  = lambda_schedule(epoch, ..., lambda_max=config.lambda_max)
    λ_geo     = lambda_schedule(epoch, ..., lambda_max=config.beta_struct)

Design notes
------------
- STGATrainer does NOT import any GUI / logging library. It writes to Python's
  built-in `logging` module; the calling script decides where to route logs.
- All device placement is via tensors.to(self.device) — no bare .cuda().
- Gradient clipping is applied before optimizer.step() to prevent explosion
  at the start of training.
- EMA teacher update is called AFTER optimizer.step().
- Validation is run at the end of each epoch using the supervised metrics.
"""

import logging
from typing import Dict, Iterator

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.engine.mean_teacher import MeanTeacherEngine
from src.engine.scheduler import lambda_schedule, ema_decay_schedule
from src.losses.supervised_loss import SupervisedLoss
from src.losses.csab_loss import CSABLoss

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _infinite(loader: DataLoader) -> Iterator:
    """Infinite generator over a DataLoader — cycles when exhausted."""
    while True:
        yield from loader


def _to_device(x, device: torch.device):
    """Move tensor or tuple/list of tensors to device."""
    if isinstance(x, (list, tuple)):
        return type(x)(_to_device(xi, device) for xi in x)
    return x.to(device, non_blocking=True)


# ---------------------------------------------------------------------------
# STGATrainer
# ---------------------------------------------------------------------------


class STGATrainer:
    """
    Semi-supervised trainer for STGANet using Mean Teacher.

    Args
    ----
    engine          : MeanTeacherEngine  — student + teacher model pair.
    optimizer       : torch.optim        — student optimizer.
    labeled_loader  : DataLoader         — (image, mask) pairs.
    unlabeled_loader: DataLoader         — images only.
    val_loader      : DataLoader         — (image, mask) for validation.
    device          : torch.device       — training device.
    config          : dict               — hyperparameter dictionary.

    Expected config keys
    --------------------
    max_epoch        : int    Total training epochs.
    ramp_up_epochs   : int    Sigmoid ramp-up window.
    lambda_max       : float  Max unsupervised consistency weight.
    alpha_curv       : float  Max CSAB geometry weight (labeled).
    beta_struct      : float  Max CSAB struct weight (unlabeled).
    gamma_deep       : float  Deep supervision auxiliary weight. Default: 0.4.
    ema_decay_init   : float  Initial EMA decay.  Default: 0.99.
    ema_decay_max    : float  Final EMA decay.    Default: 0.999.
    grad_clip        : float  Gradient clipping norm. Default: 1.0.
    log_interval     : int    Log every N iterations. Default: 10.
    num_classes      : int    Number of seg classes for Dice metric. Default: 2.
    """

    def __init__(
        self,
        engine: MeanTeacherEngine,
        optimizer: torch.optim.Optimizer,
        labeled_loader: DataLoader,
        unlabeled_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        config: dict,
    ) -> None:
        self.engine = engine
        self.optimizer = optimizer
        self.labeled_loader = labeled_loader
        self.unlabeled_loader = unlabeled_loader
        self.val_loader = val_loader
        self.device = device
        self.cfg = config

        # Loss functions (device-agnostic — moved to device on first use)
        self.sup_loss = SupervisedLoss(w_dice=1.0, w_bce=1.0, from_logits=True)
        self.csab = CSABLoss(
            alpha_curv=config.get("alpha_curv", 0.1),
            beta_struct=config.get("beta_struct", 1.0),
        ).to(device)
        self.mse_loss = nn.MSELoss()

        # Training state
        self.current_epoch = 0
        self.global_step = 0

    # ---------------------------------------------------------------------- #
    # Main epoch loop                                                           #
    # ---------------------------------------------------------------------- #

    def train(self, epochs: int = None) -> None:
        """
        Run the full training loop.

        Args
        ----
        epochs : int or None  — override max_epoch from config if not None.
        """
        max_epoch = epochs if epochs is not None else self.cfg["max_epoch"]
        labeled_iter = _infinite(self.labeled_loader)

        for epoch in range(self.current_epoch, max_epoch):
            self.current_epoch = epoch
            train_metrics = self._train_epoch(epoch, max_epoch, labeled_iter)
            val_metrics = self._validate_epoch()

            logger.info(
                "[Epoch %3d/%d] "
                "L_sup=%.4f  L_csab=%.4f  L_cons=%.4f  L_total=%.4f  "
                "val_dice=%.4f",
                epoch + 1,
                max_epoch,
                train_metrics["loss_sup"],
                train_metrics["loss_csab"],
                train_metrics["loss_cons"],
                train_metrics["loss_total"],
                val_metrics["dice"],
            )

    def _train_epoch(
        self, epoch: int, max_epoch: int, labeled_iter: Iterator
    ) -> Dict[str, float]:
        """Run one training epoch and return averaged loss components."""
        self.engine.train()

        cfg = self.cfg
        gamma = cfg.get("gamma_deep", 0.4)
        grad_clip = cfg.get("grad_clip", 1.0)
        log_ivl = cfg.get("log_interval", 10)
        accumulation_steps = cfg.get("accumulation_steps", 1)

        # Scheduled weights for this epoch
        lam_csab = lambda_schedule(
            epoch,
            max_epoch,
            lambda_max=cfg.get("csab_lambda_max", 1.0),
            ramp_up_epochs=cfg.get("ramp_up_epochs", 80),
        )
        lam_u = lambda_schedule(
            epoch,
            max_epoch,
            lambda_max=cfg.get("lambda_max", 0.1),
            ramp_up_epochs=cfg.get("ramp_up_epochs", 80),
        )

        # EMA decay for this epoch (increases over training)
        alpha = ema_decay_schedule(
            epoch,
            max_epoch,
            alpha_init=cfg.get("ema_decay_init", 0.99),
            alpha_max=cfg.get("ema_decay_max", 0.999),
        )

        totals = {
            "loss_sup": 0.0,
            "loss_csab": 0.0,
            "loss_cons": 0.0,
            "loss_total": 0.0,
        }
        n_batches = 0

        # Ensure gradients are clear before the first batch of the epoch
        self.optimizer.zero_grad()

        for batch_idx, img_u in enumerate(self.unlabeled_loader):
            # ---- Move to device ----------------------------------------- #
            img_l, lbl_l = next(labeled_iter)
            img_l = _to_device(img_l, self.device)  # [B, 1, H, W]
            lbl_l = _to_device(lbl_l, self.device)  # [B, 1, H, W]
            img_u = _to_device(img_u, self.device)  # [B, 1, H, W]

            # ---- Student forward on labeled data ------------------------- #
            P_main, aux_preds = self.engine.student_forward(img_l)
            # P_main: [B, 1, H, W]  raw logit (pre-sigmoid)

            # ---- Supervised loss (Dice + BCE on main output) ------------- #
            loss_sup = self.sup_loss(P_main, lbl_l)

            # ---- Deep supervision auxiliary loss ------------------------- #
            # Blueprint §2.6: decaying weights w_k = {0.4, 0.2, 0.1} for k={2,3,4}
            _AUX_WEIGHTS = [0.4, 0.2, 0.1]
            if len(aux_preds) > 0 and gamma > 0:
                loss_deep = sum(
                    w * self.sup_loss(a, lbl_l) for w, a in zip(_AUX_WEIGHTS, aux_preds)
                )
                loss_sup = loss_sup + gamma * loss_deep

            # ---- CSAB geometry loss on labeled data ---------------------- #
            loss_csab_l = lam_csab * self.csab(P_main, img_l)

            # ---- Student forward on unlabeled data ----------------------- #
            # CRITICAL FIX: Mean Teacher requires the student to receive a perturbed
            # input compared to the teacher. Since there is no Dropout in the model,
            # feeding the EXACT same img_u to both creates a trivial consistency loss
            # and leads to severe labeled-set overfitting (Dice plateauing).
            # We inject typical ultrasound speckle (Gaussian noise) to the Student.
            noise = torch.randn_like(img_u) * 0.05
            img_u_student = torch.clamp(img_u + noise, 0.0, 1.0)
            P_main_u, _ = self.engine.student_forward(img_u_student)

            # ---- Teacher pseudo-label (stop-gradient, probability domain) - #
            # teacher_predict() already returns a detached logit.
            # We convert both sides to sigmoid probabilities so that the MSE
            # operates in [0, 1] with bounded, well-scaled gradients.
            # This matches the original Mean Teacher convention (Tarvainen &
            # Valpola, 2017) which computes consistency on softmax outputs.
            P_teacher_logit = self.engine.teacher_predict(
                img_u
            )  # [B,1,H,W], detached logit
            P_teacher = torch.sigmoid(
                P_teacher_logit
            ).detach()  # [B,1,H,W] ∈ (0,1), stop-grad

            # ---- Consistency loss (sigmoid-domain MSE) ------------------- #
            P_student_prob = torch.sigmoid(P_main_u)  # [B,1,H,W] ∈ (0,1)
            loss_cons = lam_u * self.mse_loss(P_student_prob, P_teacher)

            # ---- CSAB geometry loss on unlabeled data -------------------- #
            lam_geo = lam_csab  # same schedule; can be made independent
            loss_csab_u = lam_geo * self.csab(P_main_u, img_u_student)

            # ---- Total loss --------------------------------------------- #
            loss_total = loss_sup + loss_csab_l + loss_cons + loss_csab_u

            # ---- Scale Total loss for gradient accumulation -------------- #
            loss_total_scaled = loss_total / accumulation_steps

            # ---- Backward + gradient clip + step ------------------------- #
            loss_total_scaled.backward()

            if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(
                self.unlabeled_loader
            ):
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(
                        self.engine.student.parameters(), grad_clip
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()

                # ---- EMA teacher update (AFTER optimizer step) --------------- #
                self.engine.update_teacher(decay=alpha)

            # ---- Accumulate metrics -------------------------------------- #
            totals["loss_sup"] += loss_sup.item()
            totals["loss_csab"] += (loss_csab_l + loss_csab_u).item()
            totals["loss_cons"] += loss_cons.item()
            totals["loss_total"] += loss_total.item()
            n_batches += 1
            self.global_step += 1

            if batch_idx % log_ivl == 0:
                logger.info(
                    "  [E%d step%d] sup=%.4f csab=%.4f cons=%.4f λ_u=%.4f α=%.4f",
                    epoch,
                    batch_idx,
                    loss_sup.item(),
                    (loss_csab_l + loss_csab_u).item(),
                    loss_cons.item(),
                    lam_u,
                    alpha,
                )

        n_batches = max(n_batches, 1)
        return {k: v / n_batches for k, v in totals.items()}

    # ---------------------------------------------------------------------- #
    # Validation                                                               #
    # ---------------------------------------------------------------------- #

    def _validate_epoch(self) -> Dict[str, float]:
        """Run validation — inline binary Dice on [B, 1, H, W] logits."""
        self.engine.eval()

        dice_sum = 0.0
        n_samples = 0
        eps = 1e-7

        with torch.no_grad():
            for img, lbl in self.val_loader:
                img = _to_device(img, self.device)  # [B, 1, H, W]
                lbl = _to_device(lbl, self.device)  # [B, 1, H, W]

                logit, _ = self.engine.student_forward(img)  # raw logit
                # binary [B,1,H,W]
                pred = (torch.sigmoid(logit) >= 0.5).float()
                gt = (lbl >= 0.5).float()  # ensure binary

                # Per-sample Dice: 2*|P∩G| / (|P|+|G|+ε)
                B = pred.shape[0]
                for i in range(B):
                    p_flat = pred[i].view(-1)
                    g_flat = gt[i].view(-1)
                    inter = (p_flat * g_flat).sum()
                    dice = (2.0 * inter + eps) / (p_flat.sum() + g_flat.sum() + eps)
                    dice_sum += dice.item()
                    n_samples += 1

        n_samples = max(n_samples, 1)
        return {"dice": dice_sum / n_samples}

    # ---------------------------------------------------------------------- #
    # Checkpoint                                                               #
    # ---------------------------------------------------------------------- #

    def save_checkpoint(self, path: str) -> None:
        """Save student model weights + training state to path."""
        torch.save(
            {
                "epoch": self.current_epoch,
                "global_step": self.global_step,
                "student_state": self.engine.student.state_dict(),
                "teacher_state": self.engine.teacher.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )
        logger.info("Checkpoint saved to %s", path)

    def load_checkpoint(self, path: str) -> None:
        """Load checkpoint from path (restores student, teacher, optimizer)."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.current_epoch = ckpt["epoch"] + 1
        self.global_step = ckpt["global_step"]
        # Use strict=False because STP buffers are lazily initialized on the first forward
        # pass, so they do not exist in the model when loading the checkpoint.
        self.engine.student.load_state_dict(ckpt["student_state"], strict=False)
        self.engine.teacher.load_state_dict(ckpt["teacher_state"], strict=False)
        self.optimizer.load_state_dict(ckpt["optimizer"])
        logger.info(
            "Checkpoint loaded from %s (resuming at epoch %d)", path, self.current_epoch
        )
