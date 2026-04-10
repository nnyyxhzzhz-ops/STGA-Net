<div align="center">
  <h1>STGA-Net: Structure Tensor-Guided Attention Network <br> for Medical Image Segmentation </h1>
  
  <p>
    <b>Official PyTorch Implementation – CVPR 2026</b>
  </p>

  <p>
    <a href="https://arxiv.org/abs/xxxx.xxxxx"><img src="https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg" alt="arXiv"></a>
    <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10-blue.svg" alt="Python"></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-orange.svg" alt="PyTorch"></a>
  </p>
</div>

## 📌 Introduction

STGA-Net is a novel dual-encoder, Structure Tensor-Guided Attention architecture designed for robust binary medical image segmentation. By leveraging geometric boundary awareness and an Attention-Driven Geometric Masking (ADGM) unit, STGA-Net enables scalable, highly accurate semi-supervised boundary delineation, capable of operating efficiently even in data-scarce medical domains. This repository contains the official codebase to reproduce the results from the paper, featuring the end-to-end training, inference, and Mean Teacher-guided semi-supervised evaluation platforms.

---

## 🚀 News / Updates
* **[Apr 2026]** The official code/checkpoints for STGA-Net are released.
* **[Mar 2026]** STGA-Net accepts accepted to CVPR 2026 Workshop PHAROS-AIF-MIH!

---

## 🛠️ Installation

### Requirements
- Linux or Windows
- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+

### Step-by-step Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nnyyxhzzhz-ops/STGA-Net.git
   cd STGA-Net
   ```

2. **Create a Conda environment (Recommended):**
   ```bash
   conda env create -f environment.yml
   conda activate stga_net
   ```

3. **Or, install dependencies using pip:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📂 Data Preparation

Downstream datasets should be formatted and placed under the `data/` directory.

```text
STGA-Net/
└── data/
    └── Super_Ultrasound_Dataset/
        ├── Labeled_Data/
        │   ├── images/
        │   └── masks/
        └── Unlabeled_Data/
            └── images/
```
Ensure your configuration points to the right local root via 
```yaml
dataset:
  dataset_folder: "./data/Super_Ultrasound_Dataset"
```

---

## 📦 Pre-trained Models

Checkpoints for various benchmarks are available for download. After downloading, place them in the `./saved_models/` folder.

| Model        | Dataset       | Dice (%) | Checkpoint Link |
|--------------|---------------|----------|-----------------|
| STGA-Net     | Super-US      | 85.16     | [Link Placeholder] |

---

## 🏃 Training

STGA-Net leverages a modular `yaml` configuration system. All network architecture variants, data augmentation behaviors, and structural tensor coefficients are fully parameterized.

### Start Training
```bash
python train.py --config configs/stga_net_hc18.yaml
```

To resume from an existing checkpoint:
```bash
python train.py --config configs/stga_net_hc18.yaml --resume ./saved_models/last.pth
```

Note: Deep configuration can be explored directly through `configs/stga_net_hc18.yaml`.

---

## 📊 Evaluation

To evaluate on your validaton partition and compute precise spatial metrics natively:

```bash
python eval.py \
    --config configs/stga_net_hc18.yaml \
    --checkpoint saved_models/stga_net_hc18_v3/best.pth \
    --save_dir ./result/visualizations/
```

Results are printed natively for subset-wise interpretation and a generalized metric payload is exported directly to `result/eval_metrics_validation.csv` (Dice, IoU, HD95, ASSD).

---

## 💻 Visualizations & Demo Tools

Extensive analysis scripts are bundled within the `tools/` directory. For example:

**Uncertainty & Consistency Visualization:**
```bash
python tools/visualize_uncertainty.py \
    --config configs/stga_net_hc18.yaml \
    --checkpoint saved_models/best.pth
```

**Feature Maps & Attention Head Tracing:**
```bash
python tools/visualize_attention.py ...
```

---

## 📝 Citation

If you find this repository useful in your research, please consider giving a star ⭐ and citing our work:

```bibtex
@inproceedings{stganet2026,
  title={Physics-Grounded Interpretable Semi-Supervised Medical Image Segmentation via Annotation-Free Structure Tensor Regularization},
  author={Jiahui Zheng and Yan Chen},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshop PHAROS-AIF-MIH},
  year={2026}
}
```

---

## 📜 License

This project is licensed under the MIT License - see the `LICENSE` file for details.

---

## 🙏 Acknowledgements

Portions of this architecture incorporate insights directly borrowed from the PyTorch Image Models (`timm`) library and architectural inspiration heavily derived from modern CV transformer adaptations. 
