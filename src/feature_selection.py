"""
feature_selection.py
--------------------
Filter-based feature selection:
1. Variance threshold
2. Correlation filtering
3. Mutual information
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold, mutual_info_regression
import time

def variance_filter(features, threshold=0.01):
    start = time.time()
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(features)
    cols = features.columns[selector.get_support()]
    print(f"[variance] {features.shape[1]} → {len(cols)} features ({time.time()-start:.1f}s)")
    return features[cols]

def correlation_filter(features, threshold=0.95):
    start = time.time()
    corr = features.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
    features = features.drop(columns=to_drop)
    print(f"[correlation] dropped {len(to_drop)} → {features.shape[1]} features ({time.time()-start:.1f}s)")
    return features

def mutual_info_filter(features, target, top_k=200):
    start = time.time()
    mi = mutual_info_regression(features, target, random_state=42)
    mi_series = pd.Series(mi, index=features.columns).sort_values(ascending=False)
    top_cols = mi_series.head(top_k).index.tolist()
    print(f"[mutual_info] top {top_k} features selected ({time.time()-start:.1f}s)")
    return features[top_cols], mi_series

def filter_pipeline(features, target, var_threshold=0.01, corr_threshold=0.95, top_k=200):
    print(f"[filter] Starting with {features.shape[1]} features")
    features = variance_filter(features, var_threshold)
    features = correlation_filter(features, corr_threshold)
    features, mi_scores = mutual_info_filter(features, target, top_k)
    print(f"[filter] Final: {features.shape[1]} features")
    return features, mi_scores

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_preprocessing import preprocess

    train_df, test_df, feature_cols, scaler = preprocess("data")

    # Load extracted features
    features = pd.read_csv("outputs/train_features_raw.csv", index_col=0)
    target = train_df.groupby("engine_id")["RUL"].last().values

    selected, mi_scores = filter_pipeline(features, target)
    selected.to_csv("outputs/train_features_filtered.csv")
    mi_scores.to_csv("outputs/mi_scores.csv")
    print("Saved filtered features!")
