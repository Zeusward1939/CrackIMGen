# CrackIMGen

Core implementation of **CrackIMGen**, consisting of two modules:

- **`MaskAug/`**: Material-conditioned crack mask synthesis.
- **`CrackCraft/`**: Conditional GAN-based crack image synthesis with material-aware feature clustering.

## Structure

```text
code_CrackIMGen/
├── MaskAug/
│   ├── maskaug/
│   ├── run_cli.py
│   ├── pyproject.toml
│   └── requirements.txt
└── CrackCraft/
    ├── configs/materials.yaml
    ├── data/
    ├── models/
    ├── options/
    ├── trainers/
    ├── util/
    ├── train.py
    ├── encode_features.py
    ├── test.py
    └── requirements.txt
```

## 1. MaskAug

```bash
cd MaskAug
pip install -r requirements.txt
python run_cli.py --material all --samples 100 --workers 4 --out-dir ./outputs
```

## 2. CrackCraft

```bash
cd CrackCraft
pip install -r requirements.txt
```

### Train

```bash
python train.py \
  --name crackimgen \
  --dataroot /path/to/dataset \
  --checkpoints_dir ./checkpoints \
  --dataset_mode custom \
  --label_nc 2 \
  --label_feat \
  --mat_data \
  --mat_cfg configs/materials.yaml \
  --mat_balance \
  --preprocess_mode none \
  --load_size 256 \
  --crop_size 256 \
  --batchSize 8 \
  --niter 100 \
  --niter_decay 100
```

### Feature Encoding & Clustering

```bash
python encode_features.py \
  --name crackimgen \
  --dataroot /path/to/dataset \
  --checkpoints_dir ./checkpoints \
  --dataset_mode custom \
  --label_nc 2 \
  --label_feat \
  --mat_data \
  --mat_cfg configs/materials.yaml \
  --crop_size 256
```

### Inference

```bash
python test.py \
  --name crackimgen \
  --dataroot /path/to/masks \
  --checkpoints_dir ./checkpoints \
  --results_dir ./results \
  --dataset_mode custom \
  --label_nc 2 \
  --label_feat \
  --mat_data \
  --mat_cfg configs/materials.yaml \
  --mat random \
  --crop_size 256 \
  --how_many 100
```
