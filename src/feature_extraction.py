"""
feature_extraction.py
---------------------
Extracts time-series features from C-MAPSS data using tsfresh.
Uses EfficientFCParameters for speed.
"""

import pandas as pd
import time
from tsfresh import extract_features
from tsfresh.feature_extraction import EfficientFCParameters
from tsfresh.utilities.dataframe_functions import impute

def prepare_for_tsfresh(df, feature_cols):
    """Reshape data into tsfresh long format."""
    ts_df = df[["engine_id", "cycle"] + feature_cols].copy()
    return ts_df

def extract(df, feature_cols, n_jobs=4):
    """
    Extract features using tsfresh EfficientFCParameters.
    Returns extracted feature DataFrame and runtime.
    """
    ts_df = prepare_for_tsfresh(df, feature_cols)
    print(f"[extract] Running tsfresh on {ts_df['engine_id'].nunique()} engines...")
    start = time.time()
    features = extract_features(
        ts_df,
        column_id="engine_id",
        column_sort="cycle",
        default_fc_parameters=EfficientFCParameters(),
        n_jobs=n_jobs,
        disable_progressbar=False
    )
    elapsed = time.time() - start
    impute(features)
    print(f"[extract] Done in {elapsed:.1f}s | Shape: {features.shape}")
    return features, elapsed

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_preprocessing import preprocess
    train_df, test_df, feature_cols, scaler = preprocess("data")
    features, elapsed = extract(train_df, feature_cols)
    features.to_csv("outputs/train_features_raw.csv")
    print(f"Saved to outputs/train_features_raw.csv")
