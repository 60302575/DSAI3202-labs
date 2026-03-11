"""
data_preprocessing.py
---------------------
Loads and preprocesses the NASA C-MAPSS turbofan engine degradation dataset.
Computes Remaining Useful Life (RUL) labels for training data.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

COLUMN_NAMES = [
    "engine_id", "cycle",
    "op_setting_1", "op_setting_2", "op_setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10",
    "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21"
]

SENSORS_TO_DROP = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                   "sensor_16", "sensor_18", "sensor_19"]

def load_cmapss(data_dir, subset="FD001"):
    train_df = pd.read_csv(f"{data_dir}/train_{subset}.txt", sep=r"\s+", header=None, names=COLUMN_NAMES)
    test_df  = pd.read_csv(f"{data_dir}/test_{subset}.txt",  sep=r"\s+", header=None, names=COLUMN_NAMES)
    rul_df   = pd.read_csv(f"{data_dir}/RUL_{subset}.txt",   sep=r"\s+", header=None, names=["RUL"])
    print(f"[load] train: {train_df.shape}, test: {test_df.shape}")
    return train_df, test_df, rul_df

def compute_rul(train_df, rul_cap=125):
    max_cycles = train_df.groupby("engine_id")["cycle"].max().reset_index()
    max_cycles.columns = ["engine_id", "max_cycle"]
    train_df = train_df.merge(max_cycles, on="engine_id")
    train_df["RUL"] = (train_df["max_cycle"] - train_df["cycle"]).clip(upper=rul_cap)
    return train_df.drop(columns=["max_cycle"])

def compute_rul_test(test_df, rul_df):
    rul_df = rul_df.copy()
    rul_df["engine_id"] = rul_df.index + 1
    max_cycles = test_df.groupby("engine_id")["cycle"].max().reset_index()
    max_cycles.columns = ["engine_id", "max_cycle"]
    test_df = test_df.merge(max_cycles, on="engine_id").merge(rul_df, on="engine_id")
    test_df["RUL"] = (test_df["RUL"] + test_df["max_cycle"] - test_df["cycle"]).clip(upper=125)
    return test_df.drop(columns=["max_cycle"])

def preprocess(data_dir, subset="FD001", rul_cap=125):
    train_df, test_df, rul_df = load_cmapss(data_dir, subset)
    train_df = compute_rul(train_df, rul_cap)
    test_df  = compute_rul_test(test_df, rul_df)
    train_df = train_df.drop(columns=[s for s in SENSORS_TO_DROP if s in train_df.columns])
    test_df  = test_df.drop(columns=[s for s in SENSORS_TO_DROP if s in test_df.columns])
    feature_cols = [c for c in train_df.columns if c.startswith("op_setting") or c.startswith("sensor")]
    scaler = MinMaxScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols]  = scaler.transform(test_df[feature_cols])
    print(f"[preprocess] {len(feature_cols)} features | {train_df['engine_id'].nunique()} train engines")
    return train_df, test_df, feature_cols, scaler

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./data"
    train_df, test_df, feature_cols, scaler = preprocess(data_dir)
    print(train_df[["engine_id","cycle","RUL"]].head())
