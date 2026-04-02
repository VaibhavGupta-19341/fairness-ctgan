"""
Step 1: Data Verification
==========================
IDAI-780 Capstone Project
Fairness-Regularized Synthetic Tabular Data Generation

Verifies that datasets are downloaded correctly and readable.
Run this BEFORE any exploration or GPU work.

Usage:
    python scripts/data_verification.py
"""

import os
import pandas as pd
import hashlib
from pathlib import Path

# =============================================================================
# Configuration
# =============================================================================

DATA_DIR = Path("./data/raw")

# Dataset configurations
DATASETS = {
    "adult": {
        "name": "UCI Adult Income Dataset",
        "filename": "adult.data",
        "description": "Census income prediction (~32K training records)",
        "protected_attrs": ["sex", "race"],
        "target": "income",
        "has_header": False,  # UCI Adult has no header row
        "columns": [
            "age", "workclass", "fnlwgt", "education", "education_num",
            "marital_status", "occupation", "relationship", "race", "sex",
            "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
        ],
        "expected_rows": 32561,
        "separator": ", ",  # Note: UCI Adult uses ", " as separator
    },
    
    "trafficking": {
        "name": "Global Synthetic Dataset (Human Trafficking)",
        "filename": "global_synthetic_trafficking.csv",
        "description": "CTDC synthetic trafficking victim records (~206K)",
        "protected_attrs": ["gender", "ageBroad"],
        "target": None,  # Will identify during exploration
        "has_header": True,
        "columns": None,  # Will read from file
        "expected_rows": 206000,  # Approximate
        "separator": ",",
    },
    
    # ==========================================================================
    # UNCOMMENT THIS SECTION WHEN CPRD DATA IS AVAILABLE
    # ==========================================================================
    # "cprd_cvd": {
    #     "name": "CPRD Synthetic CVD Dataset",
    #     "filename": "cprd_synthetic_cvd.csv",
    #     "description": "Synthetic cardiovascular disease patient records (~500K)",
    #     "protected_attrs": ["ethnicity", "age_group"],  # Verify actual column names
    #     "target": None,  # Will identify during exploration
    #     "has_header": True,
    #     "columns": None,  # Will read from file
    #     "expected_rows": 500000,  # Approximate
    #     "separator": ",",
    # },
}

# =============================================================================
# Helper Functions
# =============================================================================

def compute_md5(filepath):
    """Compute MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def get_file_size_mb(filepath):
    """Get file size in MB."""
    return filepath.stat().st_size / (1024 * 1024)


def load_dataset(filepath, config):
    """Load a dataset based on its configuration."""
    if config["has_header"]:
        df = pd.read_csv(filepath, sep=config["separator"])
    else:
        df = pd.read_csv(
            filepath, 
            sep=config["separator"], 
            names=config["columns"],
            skipinitialspace=True
        )
    return df


def verify_dataset(key, config):
    """
    Verify a single dataset.
    Returns dict with verification results.
    """
    filepath = DATA_DIR / config["filename"]
    result = {
        "name": config["name"],
        "status": "unknown",
        "errors": [],
        "warnings": [],
        "info": {}
    }
    
    # Check file exists
    if not filepath.exists():
        result["status"] = "missing"
        result["errors"].append(f"File not found: {filepath}")
        return result
    
    # Get file info
    result["info"]["filepath"] = str(filepath)
    result["info"]["size_mb"] = round(get_file_size_mb(filepath), 2)
    result["info"]["md5"] = compute_md5(filepath)
    
    # Try to load the file
    try:
        df = load_dataset(filepath, config)
        result["info"]["rows"] = len(df)
        result["info"]["columns"] = len(df.columns)
        result["info"]["column_names"] = list(df.columns)
        
        # Check row count (with tolerance)
        expected = config.get("expected_rows")
        if expected:
            tolerance = 0.1 * expected  # 10% tolerance
            if abs(len(df) - expected) > tolerance:
                result["warnings"].append(
                    f"Row count ({len(df):,}) differs from expected ({expected:,})"
                )
        
        # Check for protected attributes
        protected_found = []
        protected_missing = []
        for attr in config["protected_attrs"]:
            # Case-insensitive search
            matches = [c for c in df.columns if c.lower() == attr.lower()]
            if matches:
                protected_found.append(matches[0])
            else:
                # Try partial match
                partial = [c for c in df.columns if attr.lower() in c.lower()]
                if partial:
                    protected_found.append(f"{attr}? (maybe '{partial[0]}')")
                else:
                    protected_missing.append(attr)
        
        result["info"]["protected_found"] = protected_found
        result["info"]["protected_missing"] = protected_missing
        
        if protected_missing:
            result["warnings"].append(
                f"Protected attributes not found: {protected_missing}"
            )
        
        # Check for target variable
        if config["target"]:
            if config["target"] in df.columns:
                result["info"]["target"] = config["target"]
                result["info"]["target_values"] = df[config["target"]].value_counts().to_dict()
            else:
                result["warnings"].append(f"Target column '{config['target']}' not found")
        
        # Check for missing values
        missing = df.isnull().sum()
        missing_cols = missing[missing > 0]
        if len(missing_cols) > 0:
            result["info"]["missing_values"] = missing_cols.to_dict()
            pct_missing = (missing_cols.sum() / (len(df) * len(df.columns))) * 100
            if pct_missing > 5:
                result["warnings"].append(f"High missing value rate: {pct_missing:.1f}%")
        
        # Check for obvious data issues
        # Look for '?' which UCI Adult uses for missing values
        for col in df.select_dtypes(include=['object']).columns:
            if (df[col] == '?').any():
                count = (df[col] == '?').sum()
                result["warnings"].append(f"Column '{col}' has {count} '?' values (missing data)")
        
        # Set final status
        if result["errors"]:
            result["status"] = "error"
        elif result["warnings"]:
            result["status"] = "ok_with_warnings"
        else:
            result["status"] = "ok"
            
    except Exception as e:
        result["status"] = "error"
        result["errors"].append(f"Failed to read file: {str(e)}")
    
    return result


def print_result(key, result):
    """Pretty print verification result for a dataset."""
    status_icons = {
        "ok": "✓",
        "ok_with_warnings": "⚠",
        "error": "✗",
        "missing": "✗"
    }
    
    icon = status_icons.get(result["status"], "?")
    print(f"\n{'='*60}")
    print(f"{icon} {result['name']}")
    print(f"{'='*60}")
    
    if result["status"] == "missing":
        print(f"  Status: MISSING")
        for err in result["errors"]:
            print(f"  ❌ {err}")
        return
    
    info = result["info"]
    print(f"  Status: {result['status'].upper()}")
    print(f"  File: {info.get('filepath', 'N/A')}")
    print(f"  Size: {info.get('size_mb', 'N/A')} MB")
    print(f"  MD5: {info.get('md5', 'N/A')}")
    print(f"  Rows: {info.get('rows', 'N/A'):,}")
    print(f"  Columns: {info.get('columns', 'N/A')}")
    
    if info.get("column_names"):
        cols = info["column_names"]
        if len(cols) <= 8:
            print(f"  Column names: {cols}")
        else:
            print(f"  Column names: {cols[:4]} ... {cols[-4:]}")
    
    if info.get("protected_found"):
        print(f"  Protected attributes found: {info['protected_found']}")
    if info.get("protected_missing"):
        print(f"  Protected attributes MISSING: {info['protected_missing']}")
    
    if info.get("target"):
        print(f"  Target variable: {info['target']}")
        if info.get("target_values"):
            print(f"  Target distribution: {info['target_values']}")
    
    if info.get("missing_values"):
        print(f"  Columns with missing values: {list(info['missing_values'].keys())}")
    
    for warn in result["warnings"]:
        print(f"  ⚠️  {warn}")
    
    for err in result["errors"]:
        print(f"  ❌ {err}")


# =============================================================================
# Main
# =============================================================================

def main():
    print("\n" + "="*60)
    print("STEP 1: DATA VERIFICATION")
    print("Fairness-Regularized Synthetic Tabular Data Generation")
    print("="*60)
    
    # Check data directory exists
    if not DATA_DIR.exists():
        print(f"\n❌ Data directory not found: {DATA_DIR}")
        print(f"   Please create it and add your datasets.")
        return
    
    print(f"\nData directory: {DATA_DIR.absolute()}")
    
    # Verify each dataset
    results = {}
    for key, config in DATASETS.items():
        results[key] = verify_dataset(key, config)
        print_result(key, results[key])
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    all_ok = True
    for key, result in results.items():
        status = result["status"]
        icon = "✓" if status in ["ok", "ok_with_warnings"] else "✗"
        print(f"  {icon} {result['name']}: {status}")
        if status not in ["ok", "ok_with_warnings"]:
            all_ok = False
    
    if all_ok:
        print("\n✓ All datasets verified! Proceed to Step 2: Data Exploration")
    else:
        print("\n⚠ Some datasets have issues. Please fix before proceeding.")
    
    # Save verification results for reference
    print("\n" + "-"*60)
    print("Saving verification results to: results/metrics/data_verification.txt")
    
    results_dir = Path("./results/metrics")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    with open(results_dir / "data_verification.txt", "w") as f:
        f.write("DATA VERIFICATION RESULTS\n")
        f.write("="*60 + "\n\n")
        for key, result in results.items():
            f.write(f"{result['name']}\n")
            f.write(f"  Status: {result['status']}\n")
            if result['info']:
                for k, v in result['info'].items():
                    f.write(f"  {k}: {v}\n")
            f.write("\n")
    
    print("Done!")
    
    return results


if __name__ == "__main__":
    main()
