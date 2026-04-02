"""
evaluate_all.py
================
IDAI-780 Capstone | Checkpoint 3

Loads synthetic data from all trained models and the rejection sampling
outputs, evaluates fairness + utility + fidelity, and produces comparison
tables and figures.

Usage:
    python scripts/evaluate_all.py

Prerequisites:
    - Run train_all_models.py first (or have synthetic CSVs in data/synthetic/)
    - Run run_rejection_sampling.py first (or have rejection sampling CSVs)
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from scipy.stats import ks_2samp

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

TRAIN_PATH = PROJECT / "data" / "processed" / "adult_train.csv"
TEST_PATH = PROJECT / "data" / "processed" / "adult_test.csv"
SYNTH_DIR = PROJECT / "data" / "synthetic"
METRICS_DIR = PROJECT / "results" / "metrics"
FIGURES_DIR = PROJECT / "results" / "figures"

TARGET_COL = "income"
PROTECTED_COL = "sex"

for d in [METRICS_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)


# ============================================================
# Metric functions
# ============================================================

def disparate_impact(y_pred, s):
    p0 = y_pred[s == 0].mean()
    p1 = y_pred[s == 1].mean()
    return p0 / p1 if p1 > 0 else 0.0

def statistical_parity_difference(y_pred, s):
    return abs(y_pred[s == 0].mean() - y_pred[s == 1].mean())

def prepare_xy(df):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X = pd.get_dummies(X)
    return X, y

def align_columns(train_X, test_X):
    return test_X.reindex(columns=train_X.columns, fill_value=0)

def evaluate_synthetic(synthetic_df, test_df):
    X_syn, y_syn = prepare_xy(synthetic_df)
    X_test, y_test = prepare_xy(test_df)
    X_test = align_columns(X_syn, X_test)

    clf = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    clf.fit(X_syn, y_syn)
    y_pred = clf.predict(X_test)

    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'disparate_impact': disparate_impact(y_pred, test_df[PROTECTED_COL]),
        'spd': statistical_parity_difference(y_pred, test_df[PROTECTED_COL]),
        'rate_male': y_pred[test_df[PROTECTED_COL] == 1].mean(),
        'rate_female': y_pred[test_df[PROTECTED_COL] == 0].mean(),
    }

def compute_fidelity(real_df, synth_df):
    num_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
    ks_vals = [ks_2samp(real_df[c].values, synth_df[c].values)[0] for c in num_cols]
    avg_ks = np.mean(ks_vals) if ks_vals else 0

    cat_cols = real_df.select_dtypes(include=['object']).columns.tolist()
    jsd_vals = []
    for col in cat_cols:
        real_dist = real_df[col].value_counts(normalize=True)
        synth_dist = synth_df[col].value_counts(normalize=True)
        all_cats = set(real_dist.index) | set(synth_dist.index)
        p = np.array([real_dist.get(c, 0) for c in all_cats])
        q = np.array([synth_dist.get(c, 0) for c in all_cats])
        m = 0.5 * (p + q)
        eps = 1e-10
        jsd = 0.5 * np.sum(p * np.log((p+eps)/(m+eps))) + \
              0.5 * np.sum(q * np.log((q+eps)/(m+eps)))
        jsd_vals.append(jsd)
    avg_jsd = np.mean(jsd_vals) if jsd_vals else 0

    return {'avg_ks': avg_ks, 'avg_jsd': avg_jsd}


# ============================================================
# Main evaluation
# ============================================================

def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # Real data baseline
    X_real, y_real = prepare_xy(train_df)
    X_test, y_test = prepare_xy(test_df)
    X_test_real = align_columns(X_real, X_test)
    clf_real = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    clf_real.fit(X_real, y_real)
    y_pred_real = clf_real.predict(X_test_real)

    results = [{
        'method': 'Real Data',
        'accuracy': accuracy_score(y_test, y_pred_real),
        'disparate_impact': disparate_impact(y_pred_real, test_df[PROTECTED_COL]),
        'spd': statistical_parity_difference(y_pred_real, test_df[PROTECTED_COL]),
        'avg_ks': None,
        'avg_jsd': None,
    }]

    # Evaluate all synthetic datasets
    synth_files = {
        'CTGAN Baseline': 'ctgan_baseline_raw_synthetic.csv',
        'Fair-CTGAN V1 (λ=1.0)': 'fair_ctgan_v1_lambda_1.0_synthetic.csv',
        'Fair-CTGAN V2 (λ=1.0)': 'fair_ctgan_v2_lambda_1.0_synthetic.csv',
        'Fair-CTGAN V3 (λ=1.0)': 'fair_ctgan_v3_lambda_1.0_synthetic.csv',
    }

    # Also check for rejection sampling outputs
    for target_di in [0.5, 0.7, 0.8, 0.9, 1.0]:
        fname = f"rejection_sample_di_{target_di}.csv"
        if (SYNTH_DIR / fname).exists():
            synth_files[f'Rej. Sample (DI={target_di})'] = fname

    for method_name, filename in synth_files.items():
        filepath = SYNTH_DIR / filename
        if not filepath.exists():
            print(f"  SKIP: {filepath} not found")
            continue

        print(f"  Evaluating: {method_name}")
        synth_df = pd.read_csv(filepath)
        metrics = evaluate_synthetic(synth_df, test_df)
        fidelity = compute_fidelity(train_df, synth_df)

        results.append({
            'method': method_name,
            **metrics,
            **fidelity,
        })

    # Build results table
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 70)
    print("COMPLETE COMPARISON TABLE")
    print("=" * 70)
    print(results_df[['method', 'accuracy', 'disparate_impact', 'spd',
                       'avg_ks', 'avg_jsd']].to_string(index=False))

    results_df.to_csv(METRICS_DIR / "complete_comparison.csv", index=False)
    print(f"\nSaved: {METRICS_DIR / 'complete_comparison.csv'}")


if __name__ == "__main__":
    main()
