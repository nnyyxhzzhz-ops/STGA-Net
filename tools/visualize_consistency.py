import argparse
import os
import random
import sys
import numpy as np
import torch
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
    parser = argparse.ArgumentParser("Visualize Consistency Evolution (Student vs Teacher)")
    parser.add_argument("--checkpoints", nargs='+', required=True, 
                        help="List of checkpoint paths (e.g., epoch_0010.pth epoch_0050.pth epoch_0150.pth)")
    parser.add_argument("--dataset_root", type=str, required=True, help="Path to Unlabeled_Data/images or Labeled_Data/images")
    parser.add_argument("--num_samples", type=int, default=1, help="Images per sub-dataset")
    parser.add_argument("--outdir", type=str, default="outputs/vis", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = STGANet(img_channels=1, pvt_pretrained=False, freeze_pvt=False).to(device)
    model.eval()

    grouped_files = get_image_files(args.dataset_root)
    active_datasets = [ds for ds in SUB_DATASETS if any(ds in key for key in grouped_files.keys())]

    visualizations = []

    print("[INFO] Evaluating Checkpoints against random images...")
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
                    
                    epoch_results = []
                    
                    for ckpt_path in args.checkpoints:
                        if not os.path.exists(ckpt_path): continue
                        ckpt_name = os.path.basename(ckpt_path)
                        checkpoint_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
                        
                        # Student
                        if "student_state" in checkpoint_dict:
                            model.load_state_dict(checkpoint_dict["student_state"], strict=False)
                            out_student = model(img_tensor)
                            logit_s = out_student[0] if isinstance(out_student, (list, tuple)) else out_student
                            mask_s = (torch.sigmoid(logit_s) > 0.5).float().squeeze().cpu().numpy()
                        else: mask_s = np.zeros_like(orig_np)

                        # Teacher
                        if "teacher_state" in checkpoint_dict:
                            model.load_state_dict(checkpoint_dict["teacher_state"], strict=False)
                            out_teacher = model(img_tensor)
                            logit_t = out_teacher[0] if isinstance(out_teacher, (list, tuple)) else out_teacher
                            mask_t = (torch.sigmoid(logit_t) > 0.5).float().squeeze().cpu().numpy()
                        else: mask_t = np.zeros_like(orig_np)
                        
                        epoch_results.append({
                            "ckpt_name": ckpt_name,
                            "mask_s": mask_s,
                            "mask_t": mask_t
                        })
                        
                    visualizations.append({
                        "fname": img_fname,
                        "orig": orig_np,
                        "epochs": epoch_results
                    })

                except Exception as e:
                    print(f"[WARNING] Failed {img_fname}: {e}")

    if not visualizations:
        print("[ERROR] No successful inferences to display.")
        return

    # Plot
    num_ckpts = len(args.checkpoints)
    
    for v_idx, data in enumerate(visualizations):
        fig, axes = plt.subplots(3, num_ckpts, figsize=(4 * num_ckpts, 12))
        if num_ckpts == 1: axes = np.expand_dims(axes, axis=1)

        for col, res in enumerate(data["epochs"]):
            # Row 0: Original Image
            axes[0, col].imshow(data["orig"], cmap="gray")
            axes[0, col].set_title(f"Original: {data['fname']}\n({res['ckpt_name']})")
            axes[0, col].axis("off")
            
            # Row 1: Student
            axes[1, col].imshow(res["mask_s"], cmap="gray")
            axes[1, col].set_title(f"Student Mask")
            axes[1, col].axis("off")
            
            # Row 2: Teacher
            axes[2, col].imshow(res["mask_t"], cmap="gray")
            axes[2, col].set_title(f"Teacher Mask (EMA)")
            axes[2, col].axis("off")

        plt.tight_layout()
        out_path = os.path.join(args.outdir, f"consistency_{v_idx+1}_{data['fname']}.png")
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[INFO] Saved consistency evolution timeline to {out_path}")

if __name__ == "__main__":
    main()
