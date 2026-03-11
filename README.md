# Lab 5 – Scalable Feature Extraction and Selection for Predictive Maintenance

## Overview
End-to-end pipeline for predicting Remaining Useful Life (RUL) of aircraft engines using the NASA C-MAPSS (FD001) dataset. Features are extracted using tsfresh, filtered using statistical methods, and further refined using a Genetic Algorithm (DEAP).

## Results
| Metric | Value |
|--------|-------|
| RMSE   | 17.06 |
| MAE    | 12.02 |
| R²     | 0.617 |

## Pipeline Runtime Breakdown
| Step | Time |
|------|------|
| Preprocessing | 0.2s |
| Feature Extraction (tsfresh) | 55.7s |
| Filter Selection | 29.8s |
| Genetic Algorithm (DEAP) | 143.2s |
| Training & Evaluation | 0.4s |
| **Total** | **229.3s** |

## Project Structure
```
lab5/
├── data/               # C-MAPSS dataset files
├── src/
│   ├── data_preprocessing.py   # Load, RUL computation, scaling
│   ├── feature_extraction.py   # tsfresh feature extraction
│   ├── feature_selection.py    # Variance, correlation, mutual info filters
│   ├── genetic_algorithm.py    # DEAP-based feature subset evolution
│   └── model.py                # XGBoost training and evaluation
├── outputs/            # Features, predictions, metrics
├── pipeline.py         # Full end-to-end pipeline
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add dataset files to data/
```
data/train_FD001.txt
data/test_FD001.txt
data/RUL_FD001.txt
```

### 3. Run full pipeline
```bash
python pipeline.py
```

## Methodology

### 1. Preprocessing
- Loaded NASA C-MAPSS FD001 subset (100 train engines, 20,631 cycles)
- Computed piecewise-linear RUL labels capped at 125 cycles
- Dropped 7 low-variance sensors
- Applied MinMaxScaler on all feature columns

### 2. Feature Extraction
- Used tsfresh `EfficientFCParameters` to extract 13,209 time-series features per engine
- Parallelized with `n_jobs=4`

### 3. Filter-Based Selection
- **Variance threshold** (0.01): 13,209 → 7,761 features
- **Correlation filter** (0.95): 7,761 → 6,791 features
- **Mutual information** top 200: 6,791 → 200 features

### 4. Genetic Algorithm (DEAP)
- Binary chromosome representing feature inclusion
- Fitness = cross-validated RMSE + 0.01 × feature count penalty
- 30 individuals, 20 generations
- Result: 61 features selected

### 5. Model
- XGBoost regressor trained on all cycles (20,631 samples)
- 17 preprocessed sensor features used as input
- Evaluated on held-out test set

## Azure ML
This pipeline was developed and executed on Azure ML (workspace: Amazon-Electronics-Lab-60302575) using a compute instance with the azureml_py38 environment.
