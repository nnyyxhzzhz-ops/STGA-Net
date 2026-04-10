import argparse
import os
import random
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

# Setup paths to ensure STGA-Net modules are importable
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Project explicit imports
from src.models.networks.stga_net import STGANet
from src.datasets.super_ultrasound import _extract_prefix

# Eight targeted sub-datasets to pick images from
SUB_DATASETS = [
    "HC18", "BUSI", "BREAST", "DDTI", 
    "CAMUS", "CAROTID", "USSIM_AUS", "USSIM_RUS"
]

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy", ".nii", ".nii.gz"}

def get_image_files(image_dir):
    """
    Scan a directory dynamically and group image files by their domain prefix
    e.g., BREAST_0001.png -> grouped under 'BREAST'.
    """
    files = [f for f in os.listdir(image_dir) if any(f.endswith(ext) for ext in IMG_EXTENSIONS)]
    grouped_files = defaultdict(list)
    for f in files:
        prefix = _extract_prefix(f)
        grouped_files[prefix].append(f)
    return grouped_files


def plot_overlay(image, mask):
    """
    Creates an overlay of the mask on the image.
    Segmented areas will be clearly highlighted in red.
    """
    # Create RGB version of 2D grayscale image (assumes image is normalized [0,1])
    overlay = np.stack((image, image, image), axis=-1)
    
    # Extract structural color channels
    red_layer = overlay[..., 0]
    green_layer = overlay[..., 1]
    blue_layer = overlay[..., 2]
    
    # 50% opacity red mask highlighting
    mask_bool = mask > 0.5
    red_layer[mask_bool] = np.clip(red_layer[mask_bool] + 0.5, 0, 1)
    green_layer[mask_bool] = np.clip(green_layer[mask_bool] - 0.2, 0, 1)
    blue_layer[mask_bool] = np.clip(blue_layer[mask_bool] - 0.2, 0, 1)
    
    return np.stack((red_layer, green_layer, blue_layer), axis=-1)


def main():
    parser = argparse.ArgumentParser(description="Visualize STGA-Net Segmentation on Sub-Datasets")
    
    # Path settings. Pointing to 'best.pth' validated within the training logs.
    parser.add_argument("--weight_path", type=str, 
                        default=str(_PROJECT_ROOT / "saved_models" / "stga_net_hc18" / "best.pth"),
                        help="Path to the trained PyTorch model .pth file")
    
    parser.add_argument("--dataset_root", type=str,
                        default=str(_PROJECT_ROOT / "data" / "Super_Ultrasound_Dataset" / "Labeled_Data" / "images"),
                        help="Path to the generic dataset containing the 2D slices")
    
    parser.add_argument("--num_samples", type=int, default=2, 
                        help="Number of images to randomly visualize per sub-dataset")
    
    parser.add_argument("--input_size", type=int, nargs=2, default=[256, 256],
                        help="Input size to the network (H, W)")
    
    args = parser.parse_args()

    # 1. Environment & Device Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    
    if not os.path.isfile(args.weight_path):
        print(f"[ERROR] Weight file not found: {args.weight_path}")
        print("Please train the model, or verify the saved weight's path is correct.")
        return

    # 2. Re-create Model & Load Trained Weights
    print(f"[INFO] Building STGANet model for inference...")
    model = STGANet(
        img_channels=1,
        pvt_pretrained=False, # We don't need timm pretrained weights for loaded eval
        freeze_pvt=False,
        decoder_channels=[256, 128, 64, 32],
        return_full_size=True,
    )
    model.to(device)

    print(f"[INFO] Loading fine-tuned checkpoint from: {args.weight_path}")
    checkpoint = torch.load(args.weight_path, map_location=device, weights_only=False)
    # Checkpoint dict layout handling (fallback to raw model if format varies)
    state_key = "student_state" if "student_state" in checkpoint else "state_dict"
    state_dict = checkpoint.get(state_key, checkpoint)
    model.load_state_dict(state_dict, strict=False)
    
    # IMPORTANT: Explicitly put the model in purely eval inference mode
    model.eval()

    # 3. Discover Dataset Files
    if not os.path.isdir(args.dataset_root):
        print(f"[ERROR] Target inference dataset directory not found: {args.dataset_root}")
        return

    grouped_files = get_image_files(args.dataset_root)
    
    # Filter only datasets that exist in the directory AND belong to our requested 7/8 sub datasets.
    active_datasets = [ds for ds in SUB_DATASETS if any(ds in key for key in grouped_files.keys())]
    
    if not active_datasets:
        print(f"[ERROR] No matched sub-dataset prefixes found in {args.dataset_root}")
        print(f"Detected prefixes present directly: {list(grouped_files.keys())}")
        return

    print(f"[INFO] Evaluating Sub-datasets: {active_datasets}")

    target_h, target_w = args.input_size
    visualizations = []

    print("[INFO] Running Model Inference loop...")
    with torch.no_grad():
        for ds_name in active_datasets:
            
            # Map robustly for BUSI prefix scenarios
            matched_keys = [k for k in grouped_files.keys() if ds_name in k]
            candidates = []
            for k in matched_keys:
                candidates.extend(grouped_files[k])
                
            if not candidates:
                continue
            
            # Randomly select configured image sample bounds
            selected_images = random.sample(candidates, min(len(candidates), args.num_samples))
            
            for idx, img_fname in enumerate(selected_images):
                img_path = os.path.join(args.dataset_root, img_fname)
                try:
                    # Generic loader for standard 2D formats
                    if img_fname.endswith('.npy'):
                        img_arr = np.load(img_path)
                        img_pil = Image.fromarray(img_arr).convert('L')
                        
                    elif img_fname.endswith('.nii') or img_fname.endswith('.nii.gz'):
                        # NIfTI loading with fallback dependency checking. 
                        try:
                            import nibabel as nib
                        except ImportError:
                            print("[ERROR] Required 'nibabel' for nii files not found. Skipping.")
                            continue
                            
                        nii = nib.load(img_path)
                        img_arr = nii.get_fdata()
                        
                        # Fallback for 3x3 dimensions: Extract 2D median slice.
                        if img_arr.ndim == 3:
                            img_arr = img_arr[..., img_arr.shape[2]//2]
                        # Normalize 0-255 mapping.
                        img_arr = 255 * (img_arr - img_arr.min()) / (img_arr.max() - img_arr.min() + 1e-6)
                        img_pil = Image.fromarray(img_arr.astype(np.uint8)).convert('L')
                        
                    else:
                        img_pil = Image.open(img_path).convert('L') # Base PIL Images
                    
                    # Store unmodified for plotting context later.
                    orig_img = img_pil.copy()
                    
                    # Preprocess for the model constraint
                    img_resized = img_pil.resize((target_w, target_h), resample=Image.BILINEAR)
                    img_tensor = torch.from_numpy(np.array(img_resized, dtype=np.float32) / 255.0)
                    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
                    
                    # Apply device
                    img_tensor = img_tensor.to(device)
                    
                    # Forward inference step
                    outputs = model(img_tensor)
                    
                    # Standard STGANet handles inference wrapper formats. Fallback cleanly to 0
                    if isinstance(outputs, (list, tuple)):
                        logits = outputs[0]
                    else:
                        logits = outputs
                    
                    # Threshold the predictions into binary masks
                    pred_prob = torch.sigmoid(logits)
                    pred_mask = (pred_prob > 0.5).float()
                    
                    # Convert matrices downstream for Matplotlib representations.
                    pred_mask_np = pred_mask.squeeze().cpu().numpy()
                    img_resized_np = img_tensor.squeeze().cpu().numpy()
                    
                    visualizations.append({
                        "dataset": ds_name,
                        "idx": idx + 1,
                        "fname": img_fname,
                        "orig": np.array(orig_img),
                        "input": img_resized_np,
                        "mask": pred_mask_np
                    })
                except Exception as e:
                    print(f"[WARNING] Failed to process {img_fname}: {e}")

    if not visualizations:
        print("[ERROR] No successful inferences to display.")
        return

    # 4. Create Graphical Layout Visualizer
    print(f"[INFO] Plotting standard Grid Visualizer for {len(visualizations)} resulting scans...")
    fig, axes = plt.subplots(len(visualizations), 3, figsize=(12, 4 * len(visualizations)))
    
    # Edge case arrays handling
    if len(visualizations) == 1:
        axes = np.expand_dims(axes, axis=0)
        
    for row_idx, data in enumerate(visualizations):
        ax_orig, ax_mask, ax_overlay = axes[row_idx]
        
        # Output 1: Clean Original Image
        ax_orig.imshow(data["orig"], cmap='gray')
        ax_orig.set_title(f"Dataset {data['dataset']} ({data['idx']})\nOriginal: {data['fname']}")
        ax_orig.axis('off')
        
        # Output 2: Separated Prediction Layer
        ax_mask.imshow(data["mask"], cmap='gray')
        ax_mask.set_title("Model Segmented Mask")
        ax_mask.axis('off')
        
        # Output 3: Blended Overlay Highlights 
        overlay_rgb = plot_overlay(data["input"], data["mask"])
        ax_overlay.imshow(overlay_rgb)
        ax_overlay.set_title("Result Profile (Target Highlight)")
        ax_overlay.axis('off')

    plt.tight_layout()
    output_png = os.path.join(_SCRIPT_DIR, "segmentation_results.png")
    
    # Auto-save layout.
    plt.savefig(output_png, dpi=150)
    print(f"[INFO] Visualization pipeline completely successful.")
    print(f"[INFO] Results generated and locally saved to: {output_png}")
    
    try:
        # Launch UI natively if headless windowing permits.
        plt.show() 
    except:
        pass

if __name__ == "__main__":
    main()
