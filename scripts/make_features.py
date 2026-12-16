"""Build the full engineered dataset used for model comparison (Task 4).

Run from the project root:  python scripts/make_features.py
Reads data/milk_prices.csv, writes data/milk_features.csv (same features as
notebooks/03_time_series_features.ipynb).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "milk_prices.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

df["day_num"] = (df["date"] - df["date"].min()).dt.days
df["month"] = df["date"].dt.month
df["dayofweek"] = df["date"].dt.day_of_week
df["dayofyear"] = df["date"].dt.day_of_year
df["sin_year"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)   # smooth yearly cycle
df["cos_year"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
for k in (1, 7, 30):
    df[f"lag_{k}"] = df["price"].shift(k)                        # price k days ago
for w in (7, 30):
    df[f"roll_mean_{w}"] = df["price"].shift(1).rolling(w).mean()  # previous w days only

df = df.dropna().reset_index(drop=True)
df.to_csv(ROOT / "data" / "milk_features.csv", index=False)
print(f"Saved {df.shape[0]} rows x {df.shape[1]} columns to data/milk_features.csv")
