"""The model card must match the model the API serves.

Recomputes the saved model's test metrics from data/milk_features.csv and checks that
the same numbers are printed in MODEL_CARD.md. If the model or data change and the card is
not updated, this test fails.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from app.main import FEATURES

ROOT = Path(__file__).resolve().parents[1]
CARD = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")

df = pd.read_csv(ROOT / "data" / "milk_features.csv", parse_dates=["date"])
train, test = train_test_split(df, test_size=0.2, shuffle=False, random_state=42)
model = joblib.load(ROOT / "models" / "model_best.pkl")
pred = model.predict(test[FEATURES])


def test_card_has_standard_sections():
    for heading in ["## Model Details", "## Intended Use", "## Training Data", "## Evaluation Data",
                    "## Metrics", "## Limitations", "## Ethical Considerations", "## Caveats and Recommendations"]:
        assert heading in CARD, f"missing section: {heading}"


def test_card_metrics_match_saved_model():
    mae = mean_absolute_error(test["price"], pred)
    rmse = float(np.sqrt(mean_squared_error(test["price"], pred)))
    r2 = r2_score(test["price"], pred)
    assert f"| **Ridge (this model)** | {mae:.4f} | {rmse:.4f} | {r2:.4f} |" in CARD


def test_card_describes_the_real_split():
    assert f"**{len(test)} test rows ({test['date'].min().date()} to {test['date'].max().date()})**" in CARD
    assert f"Trained on | Data up to {train['date'].max().date()}" in CARD


def test_card_comparison_table_matches_csv():
    comp = pd.read_csv(ROOT / "models" / "model_comparison.csv")
    for _, row in comp.iterrows():
        assert f"{row['cv_rmse_mean']:.4f}" in CARD and f"{row['test_rmse']:.4f}" in CARD
