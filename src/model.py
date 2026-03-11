"""
model.py - Train on all cycles, not just last cycle per engine.
"""

import pandas as pd
import numpy as np
import time
import sys
sys.path.insert(0, "src")

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from data_preprocessing import preprocess
from feature_extraction import extract

def train_model(X_train, y_train):
    model = XGBRegressor(
        n_estimators=200, max_depth=6,
        learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=42, verbosity=0
    )
    start = time.time()
    model.fit(X_train, y_train)
    print(f"[model] Trained in {time.time()-start:.1f}s")
    return model

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae  = mean_absolute_error(y_test, preds)
    r2   = r2_score(y_test, preds)
    print(f"\n{'='*40}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"{'='*40}\n")
    return {"RMSE": rmse, "MAE": mae, "R2": r2}

if __name__ == "__main__":
    train_df, test_df, feature_cols, scaler = preprocess("data")

    # Use rolling window features per cycle instead of per engine
    selected_cols = pd.read_csv("outputs/selected_features.csv")["0"].tolist()

    # Train directly on raw scaled features (all cycles)
    X_train = train_df[feature_cols].values
    y_train = train_df["RUL"].values

    X_test  = test_df[feature_cols].values
    y_test  = test_df["RUL"].values

    model   = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    preds = model.predict(X_test)
    pd.DataFrame({"y_true": y_test, "y_pred": preds}).to_csv("outputs/predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv("outputs/metrics.csv", index=False)
    print("Done!")
