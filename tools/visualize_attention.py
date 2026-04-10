import argparse
import os
import random
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2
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

class PVTStageHook:
    def __init__(self):
        self.feature_map = None

    def __call__(self, module, input_args, output):
        self.feature_map = output.detach().cpu()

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

def apply_heatmap_overlay(image_np, heatmap_np, alpha=0.5, colormap=cv2.COLORMAP_JET):
    bg_img = (np.stack((image_np, image_np, image_np), axis=-1) * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_np), colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(heatmap_colored, alpha, bg_img, 1 - alpha, 0)

def main():
    parser = argparse.ArgumentParser("Visualize PVTv2 Backbone Attention/Activation Maps")
    parser.add_argument("--weight_path", type=str, required=True, help="Path to best.pth checkpoint")
    parser.add_argument("--dataset_root", type=str, required=True, help="Path to Labeled_Data/images")
    parser.add_argument("--num_samples", type=int, default=1, help="Images per sub-dataset")
    parser.add_argument("--outdir", type=str, default="outputs/vis", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = STGANet(img_channels=1, pvt_pretrained=False, freeze_pvt=False, return_full_size=True).to(device)
    ckpt = torch.load(args.weight_path, map_location=device, weights_only=False)
    state_key = "student_state" if "student_state" in ckpt else "state_dict"
    model.load_state_dict(ckpt.get(state_key, ckpt), strict=False)
    model.eval()

    if not hasattr(model, 'pvt') or model.pvt is None:
        print("[ERROR] Model does not have a PVTv2 backbone initialized.")
        return

    if hasattr(model.pvt, 'stages_3'): target_layer = model.pvt.stages_3
    elif hasattr(model.pvt, 'stages') and len(model.pvt.stages) >= 4: target_layer = model.pvt.stages[3]
    else: return

    hook = PVTStageHook()
    handle = target_layer.register_forward_hook(hook)

    grouped_files = get_image_files(args.dataset_root)
    active_datasets = [ds for ds in SUB_DATASETS if any(ds in key for key in grouped_files.keys())]

    visualizations = []
    print("[INFO] Processing Attention rollouts...")
    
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

                    _ = model(img_tensor)
                    if hook.feature_map is None: continue
                    
                    feats = hook.feature_map.squeeze(0).numpy()
                    activation = np.mean(np.abs(feats), axis=0)
                    
                    H_img, W_img = orig_np.shape
                    activation_resized = cv2.resize(activation, (W_img, H_img), interpolation=cv2.INTER_CUBIC)
                    
                    if activation_resized.max() > activation_resized.min():
                        heatmap_norm = (activation_resized - activation_resized.min()) / (activation_resized.max() - activation_resized.min() + 1e-8)
                    else:
                        heatmap_norm = np.zeros_like(activation_resized)

                    orig_norm = orig_np.astype(np.float32) / 255.0
                    overlay_img = apply_heatmap_overlay(orig_norm, heatmap_norm, alpha=0.6)

                    visualizations.append({
                        "fname": img_fname, "orig": orig_np, 
                        "heatmap": heatmap_norm, "overlay": overlay_img
                    })
                except Exception as e:
                    print(f"[WARNING] Failed {img_fname}: {e}")

    handle.remove()

    if not visualizations:
        print("[ERROR] No successful inferences to display.")
        return

    fig, axes = plt.subplots(len(visualizations), 3, figsize=(15, 5 * len(visualizations)))
    if len(visualizations) == 1: axes = np.expand_dims(axes, axis=0)

    for i, data in enumerate(visualizations):
        ax_orig, ax_heat, ax_over = axes[i]
        
        ax_orig.imshow(data["orig"], cmap="gray")
        ax_orig.set_title(f"Original\n{data['fname']}")
        ax_orig.axis("off")
        
        im1 = ax_heat.imshow(data["heatmap"], cmap="jet")
        ax_heat.set_title("PVTv2 Stage 4 Activation")
        ax_heat.axis("off")
        fig.colorbar(im1, ax=ax_heat, fraction=0.046, pad=0.04)
        
        ax_over.imshow(data["overlay"])
        ax_over.set_title("Attention Map Overlay")
        ax_over.axis("off")

    plt.tight_layout()
    out_path = os.path.join(args.outdir, "attention_rollout.png")
    plt.savefig(out_path, dpi=150)
    print(f"[INFO] Saved attention visualization to {out_path}")

if __name__ == "__main__":
    main()
