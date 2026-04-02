"""
run_rejection_sampling.py
==========================
IDAI-780 Capstone | Checkpoint 3

Post-generation fairness correction via rejection sampling.
Loads a pre-trained CTGAN model, generates a large candidate pool,
and resamples rows to achieve target Disparate Impact values.

Usage:
    python scripts/run_rejection_sampling.py

Prerequisites:
    - Trained baseline model at results/models/ctgan_baseline_raw.pkl
      (run train_all_models.py first)

Output:
    data/synthetic/rejection_sample_di_{target}.csv  (one per target DI)
    results/metrics/rejection_sampling_results.csv
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from scipy.stats import ks_2samp
from ctgan import CTGAN

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

# ============================================================
# Configuration
# ============================================================

TRAIN_PATH = PROJECT / "data" / "processed" / "adult_train.csv"
TEST_PATH = PROJECT / "data" / "processed" / "adult_test.csv"
MODEL_PATH = PROJECT / "results" / "models" / "ctgan_baseline_raw.pkl"
SYNTH_DIR = PROJECT / "data" / "synthetic"
METRICS_DIR = PROJECT / "results" / "metrics"

TARGET_COL = "income"
PROTECTED_COL = "sex"
POOL_MULTIPLIER = 5
TARGET_DI_VALUES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

for d in [SYNTH_DIR, METRICS_DIR]:
    os.makedirs(d, exist_ok=True)


# ============================================================
# Rejection sampling algorithm
# ============================================================

def fairness_rejection_sample(pool_df, target_di, desired_n,
                               protected_col='sex', target_col='income',
                               random_state=42):
    """Select rows from a candidate pool to achieve a target DI.

    Strategy: adjust the number of positive-outcome rows per group
    to hit the target ratio, while keeping total size near desired_n.
    """
    rng = np.random.RandomState(random_state)

    female_neg = pool_df[(pool_df[protected_col] == 0) & (pool_df[target_col] == 0)]
    female_pos = pool_df[(pool_df[protected_col] == 0) & (pool_df[target_col] == 1)]
    male_neg = pool_df[(pool_df[protected_col] == 1) & (pool_df[target_col] == 0)]
    male_pos = pool_df[(pool_df[protected_col] == 1) & (pool_df[target_col] == 1)]

    n_female = len(female_neg) + len(female_pos)
    n_male = len(male_neg) + len(male_pos)
    rate_male_pool = len(male_pos) / max(n_male, 1)

    target_rate_female = target_di * rate_male_pool
    target_rate_female = min(target_rate_female, 0.95)

    if target_di > 0.7:
        rate_reduction = min((target_di - 0.7) / 0.3, 0.5)
        target_rate_male = rate_male_pool * (1 - rate_reduction)
    else:
        target_rate_male = rate_male_pool

    n_per_group = desired_n // 2

    n_fp = min(int(n_per_group * target_rate_female), len(female_pos))
    n_fn = min(n_per_group - n_fp, len(female_neg))
    n_mp = min(int(n_per_group * target_rate_male), len(male_pos))
    n_mn = min(n_per_group - n_mp, len(male_neg))

    parts = []
    if n_fp > 0: parts.append(female_pos.sample(n=n_fp, random_state=rng, replace=False))
    if n_fn > 0: parts.append(female_neg.sample(n=n_fn, random_state=rng, replace=False))
    if n_mp > 0: parts.append(male_pos.sample(n=n_mp, random_state=rng, replace=False))
    if n_mn > 0: parts.append(male_neg.sample(n=n_mn, random_state=rng, replace=False))

    resampled = pd.concat(parts).sample(frac=1, random_state=rng).reset_index(drop=True)

    actual_nf = n_fp + n_fn
    actual_nm = n_mp + n_mn
    actual_rf = n_fp / max(actual_nf, 1)
    actual_rm = n_mp / max(actual_nm, 1)

    return resampled, {
        'target_di': target_di,
        'actual_di': actual_rf / max(actual_rm, 1e-8),
        'n_total': len(resampled),
        'rate_female': actual_rf,
        'rate_male': actual_rm,
    }


# ============================================================
# Evaluation helpers
# ============================================================

def disparate_impact(y_pred, s):
    p0 = y_pred[s == 0].mean()
    p1 = y_pred[s == 1].mean()
    return p0 / p1 if p1 > 0 else 0.0

def statistical_parity_difference(y_pred, s):
    return abs(y_pred[s == 0].mean() - y_pred[s == 1].mean())

def evaluate_synthetic(synthetic_df, test_df):
    X_syn = pd.get_dummies(synthetic_df.drop(columns=[TARGET_COL]))
    y_syn = synthetic_df[TARGET_COL]
    X_test = pd.get_dummies(test_df.drop(columns=[TARGET_COL]))
    y_test = test_df[TARGET_COL]
    X_test = X_test.reindex(columns=X_syn.columns, fill_value=0)

    clf = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    clf.fit(X_syn, y_syn)
    y_pred = clf.predict(X_test)

    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'disparate_impact': disparate_impact(y_pred, test_df[PROTECTED_COL]),
        'spd': statistical_parity_difference(y_pred, test_df[PROTECTED_COL]),
    }

def compute_fidelity(real_df, synth_df):
    num_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
    ks_vals = [ks_2samp(real_df[c].values, synth_df[c].values)[0] for c in num_cols]
    return {'avg_ks': np.mean(ks_vals) if ks_vals else 0}


# ============================================================
# Main
# ============================================================

def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    desired_n = len(train_df)

    # Load or train baseline
    if MODEL_PATH.exists():
        print(f"Loading baseline model from {MODEL_PATH}")
        model = CTGAN.load(str(MODEL_PATH))
    else:
        print("Baseline model not found. Run train_all_models.py first.")
        print("Training a new baseline (300 epochs)...")
        discrete_columns = train_df.select_dtypes(include=['object']).columns.tolist()
        model = CTGAN(epochs=300, verbose=True)
        model.fit(train_df, discrete_columns=discrete_columns)
        model.save(str(MODEL_PATH))

    # Generate candidate pool
    pool_size = desired_n * POOL_MULTIPLIER
    print(f"\nGenerating candidate pool: {pool_size:,} rows...")
    candidate_pool = model.sample(pool_size)
    print(f"Pool generated: {candidate_pool.shape}")

    # Sweep target DI values
    results = []
    for target_di in TARGET_DI_VALUES:
        print(f"\n--- Rejection sampling: target DI = {target_di} ---")

        resampled_df, meta = fairness_rejection_sample(
            candidate_pool, target_di, desired_n,
            protected_col=PROTECTED_COL, target_col=TARGET_COL,
        )

        synth_path = SYNTH_DIR / f"rejection_sample_di_{target_di}.csv"
        resampled_df.to_csv(synth_path, index=False)

        metrics = evaluate_synthetic(resampled_df, test_df)
        fidelity = compute_fidelity(train_df, resampled_df)

        row = {'target_di': target_di, 'synthetic_di': meta['actual_di'],
               **metrics, **fidelity, 'n_rows': len(resampled_df)}
        results.append(row)

        print(f"  Downstream DI: {metrics['disparate_impact']:.3f}  "
              f"Acc: {metrics['accuracy']:.3f}  "
              f"KS: {fidelity['avg_ks']:.3f}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(METRICS_DIR / "rejection_sampling_results.csv", index=False)

    print(f"\n{'='*60}")
    print("REJECTION SAMPLING RESULTS")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))
    print(f"\nSaved: {METRICS_DIR / 'rejection_sampling_results.csv'}")


if __name__ == "__main__":
    main()
