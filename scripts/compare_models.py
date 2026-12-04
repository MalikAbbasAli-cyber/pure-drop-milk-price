"""Task 4: compare regressors with 5-fold cross-validation and save the best one.

Run from the project root:  python scripts/compare_models.py

1. Load the engineered dataset (data/milk_features.csv) and split 80/20 in time order
2. Define the candidate pipelines (Linear, Ridge, RandomForest, GradientBoosting, HistGradientBoosting)
3. 5-fold time-series cross-validation on the training data -> mean RMSE per model
4. Pick the model with the LOWEST mean CV RMSE and fit it on the full training data
5. Save it to models/model_best.pkl (joblib) and the table to models/model_comparison.csv
The test period is scored for reporting only; it is not used to choose the model.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["day_num", "month", "dayofweek", "dayofyear", "sin_year", "cos_year",
            "lag_1", "lag_7", "lag_30", "roll_mean_7", "roll_mean_30"]

# 1. Load the engineered dataset, chronological 80/20 split (no shuffling)
df = pd.read_csv(ROOT / "data" / "milk_features.csv", parse_dates=["date"])
train, test = train_test_split(df, test_size=0.2, shuffle=False, random_state=42)
X_train, y_train, X_test, y_test = train[FEATURES], train["price"], test[FEATURES], test["price"]

# 2. Candidate pipelines (linear models get scaled inputs, tree models do not need it)
candidates = {
    "Linear Regression": Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
    "Ridge": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    "Random Forest": Pipeline([("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))]),
    "Gradient Boosting": Pipeline([("model", GradientBoostingRegressor(random_state=42))]),
    "HistGradientBoosting": Pipeline([("model", HistGradientBoostingRegressor(random_state=42))]),
}

# 3. 5-fold cross-validation on the training data; each fold trains on the past
#    and validates on the next block, so no model sees the future
rows = []
for name, pipe in candidates.items():
    rmse = -cross_val_score(pipe, X_train, y_train, cv=TimeSeriesSplit(n_splits=5),
                            scoring="neg_root_mean_squared_error")
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    rows.append({"model": name, "cv_rmse_mean": rmse.mean(), "cv_rmse_std": rmse.std(),
                 "test_mae": mean_absolute_error(y_test, pred),
                 "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
                 "test_r2": r2_score(y_test, pred)})

results = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)

# 4. The best model is the one with the lowest mean CV RMSE (already fitted on the full training data)
best_name = results.loc[0, "model"]
best_model = candidates[best_name]

# 5. Save the best model and the comparison table
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(best_model, ROOT / "models" / "model_best.pkl")
results.round(4).to_csv(ROOT / "models" / "model_comparison.csv", index=False)

print(results.round(4).to_string(index=False))
print(f"\nBest model (lowest mean CV RMSE): {best_name}")
print("Saved best model to models/model_best.pkl")
