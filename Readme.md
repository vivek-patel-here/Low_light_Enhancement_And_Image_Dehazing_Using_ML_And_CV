# Folder Structure

```
night_edge_enhancement/
│
├── data/
│   ├── raw/
│   │   ├── hazy/
│   │   ├── low_light/
│   │   └── ground_truth/
│   │
│   ├── processed/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── README.md
│
├── models/
│   ├── __init__.py
│   ├── backbone.py          # Lightweight encoder
│   ├── dehaze_head.py       # Dehazing decoder
│   ├── illumination_head.py # Low-light enhancement decoder
│   ├── fusion.py            # Feature fusion module
│   └── network.py           # Full joint model
│
├── losses/
│   ├── __init__.py
│   ├── reconstruction.py    # L1 / L2 loss
│   ├── ssim_loss.py         # SSIM loss
│   └── illumination_loss.py # Retinex-inspired loss
│
├── datasets/
│   ├── __init__.py
│   └── dataset_loader.py    # Custom PyTorch Dataset
│
├── training/
│   ├── train.py             # Training loop
│   ├── validate.py          # Validation logic
│   └── scheduler.py         # LR scheduling
│
├── evaluation/
│   ├── metrics.py           # PSNR, SSIM, NIQE
│   ├── fps_test.py          # Edge performance test
│   └── visualize.py         # Result visualization
│
├── experiments/
│   ├── baseline/
│   ├── lightweight/
│   └── ablation/
│
├── configs/
│   ├── train.yaml
│   ├── model.yaml
│   └── edge.yaml
│
├── utils/
│   ├── logger.py
│   ├── checkpoint.py
│   └── helpers.py
│
├── results/
│   ├── images/
│   ├── quantitative/
│   └── qualitative/
│
├── deployment/
│   ├── onnx_export.py
│   ├── tflite_conversion.py
│   └── README.md
│
├── docs/
│   ├── architecture_diagram.png
│   ├── paper_draft.md
│   └── viva_notes.md
│
├── requirements.txt
├── train.py
├── eval.py
└── README.md
```

# Architecture 

```

Input Image
   ↓
Shallow Feature Extractor (3×3 Conv)
   ↓
Lightweight Shared Encoder
   ↓
 ┌───────────────┬───────────────┐
 │               │               │
Dehazing Head   Illumination Head
 │               │
 └─────── Feature Fusion ────────┘
   ↓
Final Enhanced Image


```