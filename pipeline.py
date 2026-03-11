"""
pipeline.py
-----------
End-to-end RUL prediction pipeline for NASA C-MAPSS dataset.
Runs all steps and reports runtime breakdown.
"""

import pandas as pd
import numpy as np
import time
import sys
sys.path.insert(0, "src")

from data_preprocessing import preprocess
from feature_extraction import extract
from feature_selection import filter_pipeline
from genetic_algorithm import run_ga
from model import train_model, evaluate_model

def run_pipeline(data_dir="data", subset="FD001"):
    timings = {}
    print("\n" + "="*50)
    print("   C-MAPSS RUL PREDICTION PIPELINE")
    print("="*50)

    # Step 1: Preprocess
    t = time.time()
    train_df, test_df, feature_cols, scaler = preprocess(data_dir, subset)
    timings["preprocessing"] = time.time() - t

    # Step 2: Extract features
    t = time.time()
    train_features, _ = extract(train_df, feature_cols, n_jobs=4)
    test_features,  _ = extract(test_df,  feature_cols, n_jobs=4)
    timings["feature_extraction"] = time.time() - t

    # Step 3: Filter-based selection
    t = time.time()
    y_train = train_df.groupby("engine_id")["RUL"].last().values
    selected_features, mi_scores = filter_pipeline(train_features, y_train)
    timings["filter_selection"] = time.time() - t

    # Step 4: Genetic Algorithm
    t = time.time()
    X = selected_features.values
    selected_idx, _, _ = run_ga(X, y_train, n_features=X.shape[1], verbose=False)
    selected_cols = selected_features.columns[selected_idx].tolist()
    timings["genetic_algorithm"] = time.time() - t

    # Step 5: Train & evaluate
    t = time.time()
    X_train = selected_features[selected_cols].values
    X_test  = test_features[selected_cols].values
    y_test  = test_df.groupby("engine_id")["RUL"].last().values
    model   = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    timings["training_evaluation"] = time.time() - t

    # Save outputs
    pd.Series(selected_cols).to_csv("outputs/selected_features.csv", index=False)
    preds = model.predict(X_test)
    pd.DataFrame({"y_true": y_test, "y_pred": preds}).to_csv("outputs/predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv("outputs/metrics.csv", index=False)

    # Report timings
    total = sum(timings.values())
    print("\n" + "="*50)
    print("   PIPELINE RUNTIME BREAKDOWN")
    print("="*50)
    for step, t in timings.items():
        print(f"  {step:<25} {t:>6.1f}s  ({100*t/total:.0f}%)")
    print(f"  {'TOTAL':<25} {total:>6.1f}s")
    print("="*50)
    print(f"\n  Features selected : {len(selected_cols)}")
    print(f"  RMSE              : {metrics['RMSE']:.4f}")
    print(f"  MAE               : {metrics['MAE']:.4f}")
    print(f"  R²                : {metrics['R2']:.4f}")
    print("="*50 + "\n")

    return metrics, timings

if __name__ == "__main__":
    run_pipeline()
