# Fairness-Regularized Synthetic Tabular Data Generation

**Evaluating the Fidelity-Fairness Tradeoff in CTGAN**

**Author:** Vaibhav Gupta ([vg4614@rit.edu](mailto:vg4614@rit.edu))  
**Advisor:** Dr. Zhiqiang Tao  
**Institution:** Rochester Institute of Technology  
**Course:** IDAI-780 Capstone Project, Spring 2026

---

## Overview

This project investigates whether fairness constraints can be injected into CTGAN (Conditional Tabular GAN) to produce synthetic data that transfers fairness properties to downstream machine learning classifiers. We systematically evaluate three approaches:

1. **Female-only augmentation** — Generate additional synthetic female rows and add them to real training data.
2. **Generator-level fairness regularization** — Modify CTGAN's generator loss function as L_G = L_WGAN + L_cond + λ · L_fair, with three variant formulations (V1: soft proxy, V2: hard groups, V3: decode-and-scale).
3. **Fairness-aware rejection sampling** — Generate a large candidate pool from standard CTGAN, then selectively resample rows to achieve a target Disparate Impact.

**Key finding:** Generator-level regularization produces inconsistent fairness transfer despite the fairness loss converging during training. The root cause is CTGAN's DataTransformer, which uses Bayesian GMM normalization that creates a non-linear mapping between the generator's latent space and the decoded data. Rejection sampling bypasses this representation gap by operating directly on decoded data, improving DI from 0.393 to 0.675 (at target DI=0.8) with ~5% accuracy cost.

![Project Framework](results/figures/fairness_ctgan_framework.svg)

## Key Results

| Method | Accuracy | DI | SPD | Avg KS |
|--------|----------|------|-------|--------|
| Real Data | 0.865 | 0.271 | 0.209 | — |
| CTGAN Baseline | 0.812 | 0.393 | 0.129 | 0.180 |
| Fair-CTGAN V1 (λ=1.0) | 0.805 | 0.523 | 0.153 | 0.152 |
| Fair-CTGAN V2 (λ=1.0) | 0.806 | 0.157 | 0.109 | 0.157 |
| Fair-CTGAN V3 (λ=1.0) | 0.780 | 0.279 | 0.355 | 0.172 |
| **Rej. Sample (DI=0.8)** | **0.817** | **0.675** | **0.055** | **0.198** |
| **Rej. Sample (DI=0.9)** | **0.794** | **1.216** | **0.021** | **0.199** |

**Metrics explained:**
- **DI (Disparate Impact):** Ratio of positive prediction rates between groups. Target ≥ 0.8. Higher = fairer.
- **SPD (Statistical Parity Difference):** Absolute gap in positive rates between groups. Target = 0.
- **KS (Kolmogorov-Smirnov):** Distribution difference for numerical columns. Lower = better fidelity.
- **Accuracy:** Downstream XGBoost classifier accuracy on real test data.

### Fairness-Utility Tradeoff

| ![Rejection Sampling Tradeoff](results/figures/rejection_sampling_tradeoff.png) |
|:--:|
| *Rejection sampling provides a smooth, controllable fairness-accuracy tradeoff. DI increases monotonically with target DI, while accuracy degrades gradually.* |

### Training Loss Convergence

| ![Training Losses](results/figures/training_losses_all_models.png) |
|:--:|
| *Generator and discriminator losses for all four models over 300 epochs.* |

| ![Fairness Loss](results/figures/fairness_loss_convergence.png) |
|:--:|
| *All three FairCTGAN variants show fairness loss converging to near zero, confirming the generator equalizes rates in latent space — but this does not transfer to downstream DI improvement.* |

## Project Structure

```
fairness-ctgan/
├── data/
│   ├── raw/                    # Original UCI Adult + CTDC datasets
│   ├── processed/              # Cleaned train/val/test splits
│   └── synthetic/              # Generated synthetic datasets
├── src/
│   ├── __init__.py
│   └── fair_ctgan.py           # Core: FairCTGAN class (V1/V2/V3 variants)
├── scripts/
│   ├── train_all_models.py     # Train baseline + all FairCTGAN variants
│   ├── run_rejection_sampling.py  # Rejection sampling sweep
│   └── evaluate_all.py         # Evaluate all methods, produce comparison
├── notebooks/
│   ├── 01_eda_uci_adult.ipynb          # Exploratory data analysis
│   ├── UCI_CTGAN.ipynb                 # Baseline CTGAN training
│   ├── 03_fidelity_analysis.ipynb      # KS, JSD, PCA, detection analysis
│   ├── 04_augmentation_experiment.ipynb # Female-only augmentation
│   ├── 05_drop_columns_experiment.ipynb # Zero-inflated column investigation
│   ├── 06_fairness_regularization.ipynb # FairCTGAN λ sweep experiments
│   └── 07_rejection_sampling.ipynb     # Rejection sampling experiments
├── results/
│   ├── figures/                # All generated plots
│   ├── losses/                 # Per-epoch training loss CSVs
│   ├── metrics/                # Evaluation result CSVs
│   └── models/                 # Saved .pkl model files
├── configs/
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

### Prerequisites
- Python 3.10+ (tested on 3.13)
- No GPU required (runs on CPU in ~15 min per model)

### Setup

```bash
# Clone the repository
git clone https://github.com/VaibhavGupta-19341/fairness-ctgan.git
cd fairness-ctgan

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

Core libraries: `ctgan`, `sdv`, `xgboost`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `scipy`, `torch`, `tqdm`

For GPU acceleration (optional): Install PyTorch with CUDA support and set `enable_gpu=True` in the training scripts.

## Data Preparation

### UCI Adult Income Dataset (primary)

The dataset is included in `data/raw/`. To reproduce from scratch:

1. Download from the [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/adult)
2. Place `adult.data` and `adult.test` in `data/raw/`
3. Run the EDA notebook to clean and split:

```bash
jupyter notebook notebooks/01_eda_uci_adult.ipynb
```

This produces:
- `data/processed/adult_clean.csv` — 27,515 rows after removing missing values
- `data/processed/adult_train.csv` — 21,113 rows (70%)
- `data/processed/adult_val.csv` — 4,524 rows (15%)
- `data/processed/adult_test.csv` — 4,525 rows (15%)

Splits are stratified by the protected attribute (sex).

### CTDC Human Trafficking Dataset (secondary)

Available in `data/raw/` for cross-domain evaluation. Not used in the primary experiments.

## Usage

### Quick Start: Reproduce All Results

```bash
# Step 1: Train baseline CTGAN + 3 FairCTGAN variants (~60 min)
python scripts/train_all_models.py

# Step 2: Run rejection sampling experiments (~5 min)
python scripts/run_rejection_sampling.py

# Step 3: Evaluate all methods and produce comparison tables (~2 min)
python scripts/evaluate_all.py
```

### Training Individual Models

```python
from ctgan import CTGAN
import pandas as pd

# Standard CTGAN baseline
train_df = pd.read_csv("data/processed/adult_train.csv")
discrete_cols = train_df.select_dtypes(include=['object']).columns.tolist()

model = CTGAN(epochs=300, verbose=True)
model.fit(train_df, discrete_columns=discrete_cols)
synthetic = model.sample(len(train_df))
```

### FairCTGAN with Custom Parameters

```python
from src.fair_ctgan import FairCTGAN

# Train with fairness regularization (variant V1, λ=1.0)
fair_model = FairCTGAN(
    lambda_fair=1.0,
    variant='v1',              # 'v1', 'v2', or 'v3'
    protected_col='sex',
    target_col='income',
    epochs=300,
    verbose=True,
    enable_gpu=False,
)
fair_model.fit(train_df, discrete_columns=discrete_cols)

# Save model and training losses
fair_model.save("results/models/my_model.pkl")
fair_model.save_loss_csv("results/losses/my_model_losses.csv")

# Generate synthetic data
synthetic = fair_model.sample(len(train_df))
```

### Rejection Sampling

```python
from scripts.run_rejection_sampling import fairness_rejection_sample

# Generate candidate pool from trained CTGAN
pool = model.sample(len(train_df) * 5)

# Resample for target DI = 0.9
fair_data, metadata = fairness_rejection_sample(
    pool, target_di=0.9, desired_n=len(train_df),
    protected_col='sex', target_col='income'
)
print(f"Achieved DI: {metadata['actual_di']:.3f}")
```

### Notebooks (Interactive Exploration)

```bash
jupyter notebook notebooks/
```

Notebooks are numbered in execution order and contain saved outputs for reference.

## Evaluation Metrics

| Metric | Type | Description | Target |
|--------|------|-------------|--------|
| Disparate Impact (DI) | Fairness | P(ŷ=1\|female) / P(ŷ=1\|male) | ≥ 0.8 |
| Statistical Parity Diff. (SPD) | Fairness | \|P(ŷ=1\|female) - P(ŷ=1\|male)\| | 0 |
| Accuracy | Utility | XGBoost accuracy on real test data | High |
| KS Statistic | Fidelity | Distribution gap for numerical columns | 0 |
| Jensen-Shannon Divergence | Fidelity | Distribution gap for categorical columns | 0 |

All fairness metrics are measured on **downstream classifier predictions** (XGBoost trained on synthetic, tested on real), not on the synthetic data itself. This captures whether fairness *transfers* to models trained on the data.

## References

- Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). *Modeling Tabular data using Conditional GAN*. NeurIPS.
- Rajabi, A. & Garibay, O. O. (2022). *TabFairGAN: Fair tabular data generation with generative adversarial networks*. MLKE, 4(2), 488–501.
- Ganev, G., Oprisanu, B., & De Cristofaro, E. (2022). *Robin Hood and Matthew Effects: Differential privacy has disparate impact on synthetic data*. ICML.
- Choi, K., Grover, A., Singh, T., Shu, R., & Ermon, S. (2020). *Fair Generative Modeling via Weak Supervision*. ICML.
- Dua, D. & Graff, C. (2017). *UCI Machine Learning Repository*. University of California, Irvine.

## Acknowledgments

This project builds upon the [CTGAN](https://github.com/sdv-dev/CTGAN) library by the Synthetic Data Vault (SDV) team at DataCebo/MIT. The UCI Adult Income dataset is provided by the UCI Machine Learning Repository.

## License

MIT License. See [LICENSE](LICENSE) for details.
