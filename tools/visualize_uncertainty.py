import argparse
import os
import random
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.networks.stga_net import STGANet
from src.datasets.super_ultrasound import _extract_prefix

SUB_DATASETS = ["HC18", "BUSI", "BREAST", "DDTI", "CAMUS", "CAROTID", "USSIM_AUS", "USSIM_RUS"]
IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy", ".nii", ".nii.gz"}

def get_image_files(image_dir):
    files = [f for f in os.listdir(image_dir) if any(f.endswith(ext) for ext in IMG_EXTENSIONS)]
    grouped_files = defaultdict(list)
    for f in files:
        prefix = _extract_prefix(f)
        grouped_files[prefix].append(f)
    return grouped_files

def get_tta_transforms():
    """Returns a list of functions for test-time augmentation (transform, inverse_transform)."""
    return [
        (lambda x: x, lambda x: x),  # Identity
        (lambda x: torch.flip(x, dims=[3]), lambda x: torch.flip(x, dims=[3])),  # Horizontal flip
        (lambda x: torch.flip(x, dims=[2]), lambda x: torch.flip(x, dims=[2])),  # Vertical flip
        (lambda x: torch.rot90(x, k=1, dims=[2, 3]), lambda x: torch.rot90(x, k=-1, dims=[2, 3])),  # Rot 90
        (lambda x: torch.rot90(x, k=-1, dims=[2, 3]), lambda x: torch.rot90(x, k=1, dims=[2, 3]))   # Rot -90
    ]

def load_image(img_path, target_size=(256, 256)):
    if img_path.endswith('.npy'):
        img_arr = np.load(img_path)
        img_pil = Image.fromarray(img_arr).convert('L')
    elif img_path.endswith('.nii') or img_path.endswith('.nii.gz'):
        import nibabel as nib
        nii = nib.load(img_path)
        img_arr = nii.get_fdata()
        if img_arr.ndim == 3: img_arr = img_arr[..., img_arr.shape[2]//2]
        img_arr = 255 * (img_arr - img_arr.min()) / (img_arr.max() - img_arr.min() + 1e-6)
        img_pil = Image.fromarray(img_arr.astype(np.uint8)).convert('L')
    else:
        img_pil = Image.open(img_path).convert('L')
    img_resized = img_pil.resize((target_size[1], target_size[0]), resample=Image.BILINEAR)
    img_tensor = torch.from_numpy(np.array(img_resized, dtype=np.float32) / 255.0)
    return img_tensor.unsqueeze(0).unsqueeze(0), np.array(img_pil)

def main():
    parser = argparse.ArgumentParser("Visualize Epistemic Uncertainty via TTA")
    parser.add_argument("--weight_path", type=str, required=True, help="Path to checkpoint 'best.pth'")
    parser.add_argument("--dataset_root", type=str, required=True, help="Path to Labeled_Data/images")
    parser.add_argument("--num_samples", type=int, default=1, help="Images per sub-dataset")
    parser.add_argument("--outdir", type=str, default="outputs/vis", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Model safely
    model = STGANet(img_channels=1, pvt_pretrained=False, freeze_pvt=False).to(device)
    ckpt = torch.load(args.weight_path, map_location=device, weights_only=False)
    state_key = "student_state" if "student_state" in ckpt else "state_dict"
    model.load_state_dict(ckpt.get(state_key, ckpt), strict=False)
    model.eval()

    grouped_files = get_image_files(args.dataset_root)
    active_datasets = [ds for ds in SUB_DATASETS if any(ds in key for key in grouped_files.keys())]

    transforms = get_tta_transforms()
    visualizations = []

    print("[INFO] Running TTA Inference...")
    with torch.no_grad():
        for ds_name in active_datasets:
            matched_keys = [k for k in grouped_files.keys() if ds_name in k]
            candidates = []
            for k in matched_keys: candidates.extend(grouped_files[k])
            if not candidates: continue
            
            selected = random.sample(candidates, min(len(candidates), args.num_samples))
            
            for img_fname in selected:
                img_path = os.path.join(args.dataset_root, img_fname)
                try:
                    img_tensor, orig_np = load_image(img_path)
                    img_tensor = img_tensor.to(device)

                    predictions = []
                    for forward_t, backward_t in transforms:
                        aug_img = forward_t(img_tensor)
                        outputs = model(aug_img)
                        logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
                        prob_aligned = backward_t(torch.sigmoid(logits))
                        predictions.append(prob_aligned.squeeze().cpu().numpy())

                    predictions = np.stack(predictions, axis=0)
                    mean_prob = np.mean(predictions, axis=0)
                    variance_map = np.var(predictions, axis=0)
                    pred_mask = (mean_prob > 0.5).astype(np.float32)

                    visualizations.append({
                        "fname": img_fname, "orig": orig_np, 
                        "mean": mean_prob, "mask": pred_mask, "var": variance_map
                    })
                except Exception as e:
                    print(f"[WARNING] Failed {img_fname}: {e}")

    if not visualizations:
        print("[ERROR] No successful inferences to display.")
        return

    # Plot
    fig, axes = plt.subplots(len(visualizations), 4, figsize=(16, 4 * len(visualizations)))
    if len(visualizations) == 1: axes = np.expand_dims(axes, axis=0)

    for i, data in enumerate(visualizations):
        ax_orig, ax_mean, ax_mask, ax_var = axes[i]

        ax_orig.imshow(data["orig"], cmap="gray")
        ax_orig.set_title(f"Original\n{data['fname']}")
        ax_orig.axis("off")

        ax_mean.imshow(data["mean"], cmap="magma")
        ax_mean.set_title("Mean Probability (TTA)")
        ax_mean.axis("off")

        ax_mask.imshow(data["mask"], cmap="gray")
        ax_mask.set_title("Ensemble Mask")
        ax_mask.axis("off")

        im = ax_var.imshow(data["var"], cmap="jet")
        ax_var.set_title("Uncertainty (Variance)")
        ax_var.axis("off")
        fig.colorbar(im, ax=ax_var, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_path = os.path.join(args.outdir, "uncertainty_map.png")
    plt.savefig(out_path, dpi=150)
    print(f"[INFO] Saved uncertainty mapping to {out_path}")

if __name__ == "__main__":
    main()
