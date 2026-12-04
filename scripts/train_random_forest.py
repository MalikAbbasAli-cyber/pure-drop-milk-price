"""Task 4: train a RandomForestRegressor with 5-fold cross-validation.

Run from the project root:  python scripts/train_random_forest.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["day_num", "month", "dayofweek", "dayofyear", "sin_year", "cos_year",
            "lag_1", "lag_7", "lag_30", "roll_mean_7", "roll_mean_30"]

# 1. Load the engineered dataset and split 80/20 in time order (no shuffling)
df = pd.read_csv(ROOT / "data" / "milk_features.csv", parse_dates=["date"])
train, test = train_test_split(df, test_size=0.2, shuffle=False, random_state=42)

# 2. Define the RandomForestRegressor pipeline
model = Pipeline([("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))])

# 3. 5-fold cross-validation on the training data (folds respect time order)
rmse = -cross_val_score(model, train[FEATURES], train["price"],
                        cv=TimeSeriesSplit(n_splits=5), scoring="neg_root_mean_squared_error")
print(f"RandomForest 5-fold CV RMSE: mean {rmse.mean():.4f} (std {rmse.std():.4f})")

# 4. Fit on the full training data and score once on the test period
model.fit(train[FEATURES], train["price"])
test_rmse = np.sqrt(mean_squared_error(test["price"], model.predict(test[FEATURES])))
print(f"RandomForest test RMSE     : {test_rmse:.4f}")
