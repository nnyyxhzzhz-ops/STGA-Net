"""
src/engine/mean_teacher.py
===========================
MeanTeacherEngine — Exponential Moving Average (EMA) teacher wrapper.

The Mean Teacher (Tarvainen & Valpola, 2017) maintains a *teacher* model
whose weights are an exponential moving average of the *student* weights:

    θ_teacher(t) = α * θ_teacher(t-1) + (1 - α) * θ_student(t)

Key properties
--------------
- The teacher is NEVER updated by backpropagation — only by EMA.
- The teacher's predictions serve as a *soft pseudo-label* for the student
  on unlabeled data, providing a temporal ensemble effect.
- The teacher receives a stop-gradient: its outputs do NOT contribute
  to the student's gradient graph.
- Both student and teacher are standard nn.Module instances; the engine
  manages the parameter synchronisation only.

Device-agnostic design
-----------------------
- No bare .cuda() or .cpu() calls.
- `update_teacher()` uses in-place tensor operations that respect the
  device of the stored parameters (device-agnostic).
- The engine moves both models to a device via the standard `.to(device)`.

Usage
-----
    engine = MeanTeacherEngine(model, ema_decay=0.99)

    # Labeled forward pass (student, with gradients)
    p_student, aux_student = engine.student(img_labeled)

    # Teacher forward pass on unlabeled data (no gradient)
    p_teacher = engine.teacher_predict(img_unlabeled)   # sg(P_teacher)

    # After optimizer.step():
    engine.update_teacher()
"""

import copy
from typing import List, Tuple

import torch
import torch.nn as nn


class MeanTeacherEngine(nn.Module):
    """
    Wrapper that maintains a student (gradient-trained) and a teacher
    (EMA of student) model pair for semi-supervised learning.

    The teacher produces stop-gradient soft pseudo-labels for unlabeled data.

    Args
    ----
    student    : nn.Module  — The base model to train with gradients.
    ema_decay  : float      — EMA smoothing coefficient α ∈ (0, 1).
                              Higher α = slower teacher update. Default: 0.99.
    """

    def __init__(self, student: nn.Module, ema_decay: float = 0.99) -> None:
        super().__init__()

        self.ema_decay = ema_decay

        # Student: trained with backpropagation
        self.student = student

        # Teacher: deep copy of student, gradients disabled
        self.teacher = copy.deepcopy(student)
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        # Initialise teacher == student (EMA starts from exact copy)
        self._copy_student_to_teacher()

    # ---------------------------------------------------------------------- #
    # EMA update                                                               #
    # ---------------------------------------------------------------------- #

    @torch.no_grad()
    def update_teacher(self, decay: float = None) -> None:
        """
        Update teacher parameters with EMA of student parameters.

            θ_teacher ← α * θ_teacher + (1 - α) * θ_student

        Must be called AFTER optimizer.step() (i.e., after student weights
        have been updated for the current batch).

        Args
        ----
        decay : float or None  — Override ema_decay for this step.
                                  Use None to use the instance ema_decay.
        """
        alpha = decay if decay is not None else self.ema_decay

        for p_teacher, p_student in zip(
            self.teacher.parameters(), self.student.parameters()
        ):
            # In-place EMA; device-agnostic (ops stay on tensor's device)
            p_teacher.data.mul_(alpha).add_(p_student.data, alpha=1.0 - alpha)

        # CRITICAL: Copy student buffers (like BatchNorm running stats) to teacher.
        # Without this, the teacher uses frozen BN stats from initialization,
        # which causes massive covariate shift as weights evolve and destroys
        # the pseudo-labels in later epochs (resulting in catastrophic collapse).
        for b_teacher, b_student in zip(self.teacher.buffers(), self.student.buffers()):
            b_teacher.copy_(b_student)

    @torch.no_grad()
    def _copy_student_to_teacher(self) -> None:
        """
        Hard-copy student weights to teacher (used at initialisation and
        optionally after warm-up to reset stale teacher weights).
        """
        for p_teacher, p_student in zip(
            self.teacher.parameters(), self.student.parameters()
        ):
            p_teacher.data.copy_(p_student.data)

        for b_teacher, b_student in zip(self.teacher.buffers(), self.student.buffers()):
            b_teacher.copy_(b_student)

    # ---------------------------------------------------------------------- #
    # Forward helpers                                                           #
    # ---------------------------------------------------------------------- #

    def student_forward(
        self, img: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Student forward pass WITH gradients.

        Args
        ----
        img : Tensor  [B, C, H, W]

        Returns
        -------
        P_student : Tensor  [B, 1, H, W]
        aux       : List[Tensor]  deep supervision outputs
        """
        return self.student(img)

    @torch.no_grad()
    def teacher_predict(self, img: torch.Tensor) -> torch.Tensor:
        """
        Teacher forward pass — STOP GRADIENT (no grad w.r.t. ANY tensor).

        The teacher output is treated as a pseudo-label for consistency
        regularisation. It should never enter the student's gradient graph.

        Args
        ----
        img : Tensor  [B, C, H, W]

        Returns
        -------
        P_teacher : Tensor  [B, 1, H, W]  — detached pseudo-label ∈ (0, 1)
        """
        self.teacher.eval()
        with torch.no_grad():
            P_teacher, _ = self.teacher(img)
        return P_teacher.detach()  # explicit detach for clarity

    # ---------------------------------------------------------------------- #
    # Convenience: move both models together                                   #
    # ---------------------------------------------------------------------- #

    def to(self, *args, **kwargs) -> "MeanTeacherEngine":
        """Override to() to move both student and teacher."""
        self.student = self.student.to(*args, **kwargs)
        self.teacher = self.teacher.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def train(self, mode: bool = True) -> "MeanTeacherEngine":
        """Student is set to train/eval; teacher is always eval."""
        self.student.train(mode)
        self.teacher.eval()  # teacher stays in eval mode always
        return self

    def eval(self) -> "MeanTeacherEngine":
        self.student.eval()
        self.teacher.eval()
        return self

    def extra_repr(self) -> str:
        return f"ema_decay={self.ema_decay}"
