"""
src/datasets/super_ultrasound.py
================================
Unified dataset loader for the Super_Ultrasound_Dataset folder structure,
supporting semi-supervised training with STGA-Net.

Folder layout expected
----------------------
    data/Super_Ultrasound_Dataset/
    ├── Labeled_Data/
    │   ├── images/   (*.png — all labeled ultrasound images)
    │   └── masks/    (*.png — paired binary masks, same basenames)
    └── Unlabeled_Data/
        └── images/   (*.png — unlabeled ultrasound images)

The 10% labeled / 90% unlabeled split was already performed by the
upstream integration script and is reflected in the filesystem layout.
This module does NOT re-split; it loads Labeled_Data and Unlabeled_Data
as-is.  Within the labeled pool, an 80/20 train/val split is performed
here, stratified by dataset-source prefix.

Design principles
-----------------
- Dynamic file discovery via os.listdir (no hardcoded filenames).
- Image–mask pairing by exact basename match.
- All images resized to a target resolution (default 256×256).
- Mask interpolation uses NEAREST to preserve binary {0, 1} values.
- Image interpolation uses BILINEAR for smooth downscaling.
- All ultrasound data in this dataset is already grayscale (PIL mode 'L').
  An RGB→grayscale safety fallback is included (conditional on channels==3)
  but will never activate in practice.
- Device-agnostic: no .cuda() / .cpu() calls.
"""

import os
import random
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _discover_files(directory: str) -> List[str]:
    """Return sorted list of image filenames (basename only) in *directory*."""
    return sorted(
        f
        for f in os.listdir(directory)
        if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS
    )


def _extract_prefix(filename: str) -> str:
    """
    Extract the dataset-source prefix from a unified filename.

    Examples
    --------
    >>> _extract_prefix("BREAST_00001.png")
    'BREAST'
    >>> _extract_prefix("BUSI_benign_00012.png")
    'BUSI_benign'
    >>> _extract_prefix("USSIM_AUS_00089.png")
    'USSIM_AUS'
    """
    stem = os.path.splitext(filename)[0]
    # Try 3-part split first (e.g. USSIM_AUS_00089, BUSI_benign_00012)
    parts = stem.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        # Check if remaining prefix itself has numeric suffix (shouldn't)
        return parts[0]
    # Fallback: return the full stem
    return stem


def _stratified_train_val_split(
    filenames: List[str],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Split filenames into train and val sets, stratified by dataset prefix.

    Each prefix (BREAST, BUSI_benign, CAMUS, etc.) contributes proportionally
    to both sets, ensuring every source dataset is represented in validation.

    Args
    ----
    filenames  : All labeled filenames.
    val_ratio  : Fraction of labeled data for validation (default 0.2 = 20%).
    seed       : Random seed for reproducibility.

    Returns
    -------
    train_files, val_files : Lists of filenames.
    """
    rng = random.Random(seed)

    # Group by prefix
    prefix_groups: Dict[str, List[str]] = defaultdict(list)
    for fname in filenames:
        prefix_groups[_extract_prefix(fname)].append(fname)

    train_files: List[str] = []
    val_files: List[str] = []

    for prefix in sorted(prefix_groups.keys()):
        group = prefix_groups[prefix]
        rng.shuffle(group)
        n_val = max(1, int(len(group) * val_ratio))  # at least 1 per prefix
        val_files.extend(group[:n_val])
        train_files.extend(group[n_val:])

    return sorted(train_files), sorted(val_files)


# ---------------------------------------------------------------------------
# Labeled Dataset
# ---------------------------------------------------------------------------


class LabeledUltrasoundDataset(Dataset):
    """
    PyTorch Dataset for labeled ultrasound images with binary masks.

    Each __getitem__ returns::

        image : Tensor  [1, H, W]  float32 ∈ [0, 1]
        mask  : Tensor  [1, H, W]  float32 ∈ {0.0, 1.0}

    where (H, W) = target_size (default 256×256).

    Args
    ----
    image_dir    : Path to Labeled_Data/images/
    mask_dir     : Path to Labeled_Data/masks/
    filenames    : List of filenames to include (subset for train/val split).
    target_size  : (H, W) to resize all images and masks to.
    transform    : Optional callable (image_tensor, mask_tensor) → (image_tensor, mask_tensor)
                   for spatial augmentation. Must accept and return [C,H,W] tensors.
    """

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        filenames: List[str],
        target_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.filenames = filenames
        self.target_size = target_size  # (H, W)
        self.transform = transform

        # Validate all files exist
        for fname in self.filenames:
            img_path = os.path.join(self.image_dir, fname)
            mask_path = os.path.join(self.mask_dir, fname)
            assert os.path.isfile(img_path), f"Image not found: {img_path}"
            assert os.path.isfile(mask_path), f"Mask not found: {mask_path}"

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        fname = self.filenames[idx]

        # ---- Load image -------------------------------------------------- #
        img = Image.open(os.path.join(self.image_dir, fname))

        # All ultrasound data in Super_Ultrasound_Dataset is already
        # grayscale (PIL mode 'L'). This conditional conversion is a
        # safety fallback — it will never activate in practice.
        if img.mode == "RGB":
            img = img.convert("L")
        elif img.mode != "L":
            img = img.convert("L")

        # Resize to target resolution (bilinear for smooth downscaling)
        img = img.resize(
            (self.target_size[1], self.target_size[0]),  # PIL uses (W, H)
            resample=Image.BILINEAR,
        )

        # ---- Load mask --------------------------------------------------- #
        mask = Image.open(os.path.join(self.mask_dir, fname))
        if mask.mode != "L":
            mask = mask.convert("L")

        # Resize mask with NEAREST to preserve binary values
        mask = mask.resize(
            (self.target_size[1], self.target_size[0]),
            resample=Image.NEAREST,
        )

        # ---- Convert to tensors ------------------------------------------ #
        # Image: uint8 [0, 255] → float32 [0.0, 1.0]
        img_t = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)
        img_t = img_t.unsqueeze(0)  # [1, H, W]

        # Mask: uint8 {0, 255} → float32 {0.0, 1.0}
        mask_t = torch.from_numpy(np.array(mask, dtype=np.float32) / 255.0)
        mask_t = mask_t.unsqueeze(0)  # [1, H, W]
        # Binarize in case of anti-aliasing artifacts from upstream
        mask_t = (mask_t > 0.5).float()

        # ---- Apply augmentation (joint image+mask) ----------------------- #
        if self.transform is not None:
            img_t, mask_t = self.transform(img_t, mask_t)

        return img_t, mask_t  # [1, H, W], [1, H, W]


# ---------------------------------------------------------------------------
# Unlabeled Dataset
# ---------------------------------------------------------------------------


class UnlabeledUltrasoundDataset(Dataset):
    """
    PyTorch Dataset for unlabeled ultrasound images (no masks).

    Each __getitem__ returns::

        image : Tensor  [1, H, W]  float32 ∈ [0, 1]

    Args
    ----
    image_dir    : Path to Unlabeled_Data/images/
    filenames    : List of filenames to include.
    target_size  : (H, W) to resize all images to.
    transform    : Optional callable image_tensor → image_tensor.
    """

    def __init__(
        self,
        image_dir: str,
        filenames: Optional[List[str]] = None,
        target_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.image_dir = image_dir
        self.filenames = filenames or _discover_files(image_dir)
        self.target_size = target_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> torch.Tensor:
        fname = self.filenames[idx]

        img = Image.open(os.path.join(self.image_dir, fname))

        # Safety fallback: convert RGB → grayscale if needed.
        # All ultrasound data is already grayscale — this never activates.
        if img.mode != "L":
            img = img.convert("L")

        img = img.resize(
            (self.target_size[1], self.target_size[0]),
            resample=Image.BILINEAR,
        )

        img_t = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)
        img_t = img_t.unsqueeze(0)  # [1, H, W]

        if self.transform is not None:
            img_t = self.transform(img_t)

        return img_t  # [1, H, W]


# ---------------------------------------------------------------------------
# Factory: build_super_dataloaders
# ---------------------------------------------------------------------------


def build_super_dataloaders(
    dataset_root: str,
    val_ratio: float = 0.2,
    seed: int = 42,
    batch_size: int = 4,
    num_workers: int = 2,
    target_size: Tuple[int, int] = (256, 256),
    transform_labeled: Optional[Callable] = None,
    transform_unlabeled: Optional[Callable] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build labeled-train, unlabeled, and validation DataLoaders for
    semi-supervised STGA-Net training.

    The labeled/unlabeled split is predetermined by the filesystem layout
    (Labeled_Data/ vs Unlabeled_Data/). Within the labeled pool, an
    80/20 train/val split is performed here, stratified by dataset prefix.

    Args
    ----
    dataset_root       : Path to Super_Ultrasound_Dataset/ root.
    val_ratio          : Fraction of labeled data for validation.
    seed               : Random seed for train/val split reproducibility.
    batch_size         : Batch size per loader.
    num_workers        : DataLoader worker processes.
    target_size        : (H, W) target resolution.
    transform_labeled  : Joint (image, mask) augmentation for labeled train.
    transform_unlabeled: Image-only augmentation for unlabeled data.

    Returns
    -------
    labeled_train_loader : DataLoader  — yields (image [B,1,H,W], mask [B,1,H,W])
    unlabeled_loader     : DataLoader  — yields image [B,1,H,W]
    val_loader           : DataLoader  — yields (image [B,1,H,W], mask [B,1,H,W])
    """
    labeled_img_dir = os.path.join(dataset_root, "Labeled_Data", "images")
    labeled_mask_dir = os.path.join(dataset_root, "Labeled_Data", "masks")
    unlabeled_img_dir = os.path.join(dataset_root, "Unlabeled_Data", "images")

    # Validate directories exist
    for d in [labeled_img_dir, labeled_mask_dir, unlabeled_img_dir]:
        assert os.path.isdir(d), f"Directory not found: {d}"

    # ---- Discover all labeled files ---------------------------------------- #
    all_labeled = _discover_files(labeled_img_dir)
    # Verify every image has a matching mask
    all_masks = set(_discover_files(labeled_mask_dir))
    for fname in all_labeled:
        assert fname in all_masks, (
            f"Mask missing for labeled image: {fname}"
        )

    # ---- Stratified train/val split --------------------------------------- #
    train_files, val_files = _stratified_train_val_split(
        all_labeled, val_ratio=val_ratio, seed=seed
    )

    # ---- Discover all unlabeled files ------------------------------------- #
    all_unlabeled = _discover_files(unlabeled_img_dir)

    # ---- Build datasets --------------------------------------------------- #
    train_ds = LabeledUltrasoundDataset(
        image_dir=labeled_img_dir,
        mask_dir=labeled_mask_dir,
        filenames=train_files,
        target_size=target_size,
        transform=transform_labeled,
    )
    val_ds = LabeledUltrasoundDataset(
        image_dir=labeled_img_dir,
        mask_dir=labeled_mask_dir,
        filenames=val_files,
        target_size=target_size,
        transform=None,  # No augmentation for validation
    )
    unlabeled_ds = UnlabeledUltrasoundDataset(
        image_dir=unlabeled_img_dir,
        filenames=all_unlabeled,
        target_size=target_size,
        transform=transform_unlabeled,
    )

    # ---- Build DataLoaders ------------------------------------------------ #
    labeled_train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,  # avoid batch=1 issues with BatchNorm
    )
    unlabeled_loader = DataLoader(
        unlabeled_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return labeled_train_loader, unlabeled_loader, val_loader


# ---------------------------------------------------------------------------
# Infinite loader utility (for cycling unlabeled data)
# ---------------------------------------------------------------------------


def infinite_loader(loader: DataLoader):
    """
    Generator that yields batches from a DataLoader indefinitely.

    Usage
    -----
        unlabeled_iter = infinite_loader(unlabeled_loader)
        for labeled_batch in labeled_loader:
            unlabeled_batch = next(unlabeled_iter)
            ...
    """
    while True:
        yield from loader
