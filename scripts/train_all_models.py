"""
train_all_models.py
====================
IDAI-780 Capstone | Checkpoint 3

Trains the standard CTGAN baseline and all three FairCTGAN variants
at λ=1.0, saving models, loss histories (CSV), and synthetic data.

Usage:
    python scripts/train_all_models.py

Expected runtime: ~60 min on CPU (4 models × ~15 min each)

Output:
    results/models/ctgan_baseline_raw.pkl
    results/models/fair_ctgan_v1_lambda_1.0.pkl
    results/models/fair_ctgan_v2_lambda_1.0.pkl
    results/models/fair_ctgan_v3_lambda_1.0.pkl
    results/losses/ctgan_baseline_losses.csv
    results/losses/fair_ctgan_v1_lambda_1.0_losses.csv
    results/losses/fair_ctgan_v2_lambda_1.0_losses.csv
    results/losses/fair_ctgan_v3_lambda_1.0_losses.csv
    data/synthetic/ctgan_baseline_synthetic.csv
    data/synthetic/fair_ctgan_v1_lambda_1.0_synthetic.csv
    data/synthetic/fair_ctgan_v2_lambda_1.0_synthetic.csv
    data/synthetic/fair_ctgan_v3_lambda_1.0_synthetic.csv
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
from ctgan import CTGAN

# Add project root to path
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from src.fair_ctgan import FairCTGAN

# ============================================================
# Configuration
# ============================================================

TRAIN_PATH = PROJECT / "data" / "processed" / "adult_train.csv"
MODELS_DIR = PROJECT / "results" / "models"
LOSSES_DIR = PROJECT / "results" / "losses"
SYNTH_DIR = PROJECT / "data" / "synthetic"

EPOCHS = 300
LAMBDA = 1.0
RANDOM_STATE = 42

# Create directories
for d in [MODELS_DIR, LOSSES_DIR, SYNTH_DIR]:
    os.makedirs(d, exist_ok=True)


def train_and_save(model, name, train_df, discrete_columns):
    """Train a model, save it, its losses, and generated synthetic data."""
    print(f"\n{'='*60}")
    print(f"  Training: {name}")
    print(f"{'='*60}")

    start = time.time()
    model.fit(train_df, discrete_columns=discrete_columns)
    elapsed = time.time() - start
    print(f"  Training complete in {elapsed/60:.1f} min")

    # Save model
    model_path = MODELS_DIR / f"{name}.pkl"
    model.save(str(model_path))
    print(f"  Model saved: {model_path}")

    # Save losses
    loss_path = LOSSES_DIR / f"{name}_losses.csv"
    if hasattr(model, 'save_loss_csv'):
        model.save_loss_csv(str(loss_path))
    elif model.loss_values is not None:
        model.loss_values.to_csv(str(loss_path), index=False)
    print(f"  Losses saved: {loss_path}")

    # Generate synthetic data
    synthetic_df = model.sample(len(train_df))
    synth_path = SYNTH_DIR / f"{name}_synthetic.csv"
    synthetic_df.to_csv(synth_path, index=False)
    print(f"  Synthetic data saved: {synth_path} ({len(synthetic_df):,} rows)")

    return model, synthetic_df


def main():
    # Load training data
    print(f"Loading training data from {TRAIN_PATH}")
    train_df = pd.read_csv(TRAIN_PATH)
    print(f"  Shape: {train_df.shape}")

    discrete_columns = train_df.select_dtypes(include=['object']).columns.tolist()
    print(f"  Discrete columns: {discrete_columns}")

    # ---- 1. Standard CTGAN baseline ----
    baseline = CTGAN(epochs=EPOCHS, verbose=True)
    train_and_save(baseline, "ctgan_baseline_raw", train_df, discrete_columns)

    # ---- 2. FairCTGAN V1 (soft sigmoid proxy) ----
    fair_v1 = FairCTGAN(
        lambda_fair=LAMBDA, variant='v1',
        protected_col='sex', target_col='income',
        epochs=EPOCHS, verbose=True, enable_gpu=False,
    )
    train_and_save(fair_v1, f"fair_ctgan_v1_lambda_{LAMBDA}", train_df, discrete_columns)

    # ---- 3. FairCTGAN V2 (hard groups, soft targets) ----
    fair_v2 = FairCTGAN(
        lambda_fair=LAMBDA, variant='v2',
        protected_col='sex', target_col='income',
        epochs=EPOCHS, verbose=True, enable_gpu=False,
    )
    train_and_save(fair_v2, f"fair_ctgan_v2_lambda_{LAMBDA}", train_df, discrete_columns)

    # ---- 4. FairCTGAN V3 (decode-and-scale) ----
    fair_v3 = FairCTGAN(
        lambda_fair=LAMBDA, variant='v3',
        protected_col='sex', target_col='income',
        epochs=EPOCHS, verbose=True, enable_gpu=False,
    )
    train_and_save(fair_v3, f"fair_ctgan_v3_lambda_{LAMBDA}", train_df, discrete_columns)

    print(f"\n{'='*60}")
    print(f"  ALL TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"  Models: {MODELS_DIR}")
    print(f"  Losses: {LOSSES_DIR}")
    print(f"  Synthetic data: {SYNTH_DIR}")


if __name__ == "__main__":
    main()
