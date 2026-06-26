# LCZ Classification: Foundation Models vs Classical Methods

SAR-centric comparison of foundation model, Deep Learning model and classical ML for Local Climate Zone (LCZ) classification using So2Sat LCZ42 dataset.

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 1 | `notebooks/01_data_preparation.ipynb` | Download So2Sat HDF5, stratified split, extract SAR/S2 features and images for all models |
| 2 | `notebooks/02_random_forest.ipynb` | Train Random Forest on SAR features, S2 features, and Fusion |
| 3 | `notebooks/03_resnet18.ipynb` | Train ResNet18 on SAR (3-ch), S2 (RGB), and Fusion (6-ch) |
| 4 | `notebooks/04_prithvi_and_comparison.ipynb` | Extract Prithvi embeddings, train Logistic Regression, generate comparison figures and tables |

## Requirements

```bash
pip install -r requirements.txt
```

For PyTorch with CUDA:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Data

Data is downloaded automatically from the [HuggingFace Hub](https://huggingface.co/datasets/zhu-xlab/So2Sat-LCZ42) in Notebook 1. Outputs are saved to `outputs/` (gitignored).

### Workflow

1. **Data Preparation**: Downloads So2Sat LCZ42, extracts SAR GLCM texture features and S2 spectral features for Random Forest, and prepares image patches for ResNet18 and Prithvi.
2. **Random Forest**: Trains on S1-only, S2-only, and Fusion feature sets.
3. **ResNet18**: Trains on S1 (3-ch), S2 (3-ch RGB), and Fusion (6-ch) images.
4. **Prithvi + Comparison**: Extracts embeddings from Prithvi-EO-2.0-100M, trains Logistic Regression on embeddings, and generates accuracy/F1/kappa comparison figures across all models and modalities.
