"""
genetic_algorithm.py
--------------------
Genetic Algorithm using DEAP to evolve optimal feature subsets.
Chromosome: binary vector (1 = feature selected, 0 = not)
Fitness: RMSE of XGBoost model + penalty for too many features
"""

import numpy as np
import pandas as pd
import random
import time
from deap import base, creator, tools, algorithms
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor

# GA parameters
POP_SIZE    = 30
N_GEN       = 20
CX_PROB     = 0.6
MUT_PROB    = 0.2
TOURNAMENT  = 3
MIN_FEATURES = 5

def evaluate(individual, X, y):
    """Fitness = RMSE + penalty for feature count."""
    selected = [i for i, bit in enumerate(individual) if bit == 1]
    if len(selected) < MIN_FEATURES:
        return (9999.0,)
    X_sel = X[:, selected]
    model = XGBRegressor(n_estimators=50, max_depth=4,
                         learning_rate=0.1, n_jobs=2,
                         random_state=42, verbosity=0)
    scores = cross_val_score(model, X_sel, y,
                             cv=3, scoring="neg_root_mean_squared_error")
    rmse = -scores.mean()
    penalty = 0.01 * len(selected)   # small penalty per extra feature
    return (rmse + penalty,)

def run_ga(X, y, n_features, pop_size=POP_SIZE, n_gen=N_GEN, verbose=True):
    # Avoid re-registering if called multiple times
    if "FitnessMin" not in creator.__dict__:
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if "Individual" not in creator.__dict__:
        creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat,
                     creator.Individual, toolbox.attr_bool, n=n_features)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate, X=X, y=y)
    toolbox.register("mate",    tools.cxTwoPoint)
    toolbox.register("mutate",  tools.mutFlipBit, indpb=0.05)
    toolbox.register("select",  tools.selTournament, tournsize=TOURNAMENT)

    pop  = toolbox.population(n=pop_size)
    hof  = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0]
                              if ind.fitness.valid else 9999)
    stats.register("min",  np.min)
    stats.register("avg",  np.mean)

    start = time.time()
    pop, log = algorithms.eaSimple(
        pop, toolbox,
        cxpb=CX_PROB, mutpb=MUT_PROB,
        ngen=n_gen, stats=stats,
        halloffame=hof, verbose=verbose
    )
    elapsed = time.time() - start
    best = hof[0]
    selected_idx = [i for i, b in enumerate(best) if b == 1]
    print(f"\n[GA] Done in {elapsed:.1f}s | "
          f"Best RMSE≈{best.fitness.values[0]:.2f} | "
          f"Features selected: {len(selected_idx)}")
    return selected_idx, log, elapsed

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_preprocessing import preprocess

    train_df, test_df, feature_cols, scaler = preprocess("data")
    features = pd.read_csv("outputs/train_features_filtered.csv", index_col=0)
    target   = train_df.groupby("engine_id")["RUL"].last().values

    X = features.values
    y = target

    selected_idx, log, elapsed = run_ga(X, y, n_features=X.shape[1])
    selected_cols = features.columns[selected_idx].tolist()

    pd.Series(selected_cols).to_csv("outputs/selected_features.csv", index=False)
    print(f"Saved {len(selected_cols)} selected features to outputs/selected_features.csv")
