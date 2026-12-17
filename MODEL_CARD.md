# Model Card: PureDrop Milk Price Forecaster

All numbers in this card were produced from the saved model (`models/model_best.pkl`) and
`data/milk_features.csv`, and `tests/test_model_card.py` re-checks them automatically, so the card
cannot silently drift from the model the API serves.

## Model Details
| | |
|---|---|
| Name | PureDrop milk price forecaster |
| Version | 1.0 |
| Type | Ridge regression (alpha = 1.0) with standardised inputs, as a scikit-learn Pipeline |
| Library | scikit-learn 1.9.1, saved with joblib |
| File | `models/model_best.pkl` (the same file the live API loads at startup) |
| Task | Regression: predict the selling price for one delivery date |
| Trained on | Data up to 2025-11-18 (1388 rows, 2022-01-31 to 2025-11-18) |
| Author | Malik Abbas Ali (Ezitech internship project for PureDrop Dairy) |
| Live service | https://pure-drop-milk-price.onrender.com (docs at `/docs`) |

## Intended Use
- **Primary use:** a next-day forecast of the selling price of a milk delivery, to help PureDrop plan inventory and pricing. The caller supplies the forecast date and the previous 30 daily prices (or the engineered features directly).
- **Intended users:** PureDrop's technical team, who call the API or re-run the training scripts.
- **Out of scope:** forecasts several days ahead by feeding the model its own predictions (not tested; accuracy will degrade), automated pricing decisions without a human check, and any use that treats these numbers as validated on real PureDrop sales.

## Training Data
- **The data is synthetic.** The dataset link in the project brief returned a 404, and the dataset of that name holds monthly milk production, not price. No PureDrop sales history was provided.
- The stand-in is a generated daily price series from 2022-01-01 to 2026-10-31 (1,765 rows): a slow upward trend, a yearly seasonal wave and random noise, with a fixed seed (`scripts/download_data.py`). Prices range from 0.504 to 0.700, in the units of the data (no currency).
- Features are built by `scripts/make_features.py`. The first 30 rows have no 30-day history and are dropped, leaving 1,735 rows. Only past prices are used (no leakage).

| Feature | Meaning |
|---|---|
| `day_num` | days since 2022-01-01 |
| `month`, `dayofweek`, `dayofyear` | calendar position |
| `sin_year`, `cos_year` | smooth yearly cycle |
| `lag_1`, `lag_7`, `lag_30` | price 1, 7 and 30 days before |
| `roll_mean_7`, `roll_mean_30` | average of the previous 7 and 30 days |

## Evaluation Data and Method
Chronological 80/20 split with no shuffling: 1,388 training rows (2022-01-31 to 2025-11-18) and **347 test rows (2025-11-19 to 2026-10-31)**. Model choice used 5-fold `TimeSeriesSplit` cross-validation on the training period only (each fold trains on the past and validates on the next block); the test period was scored once afterwards and was not used to choose the model.

## Metrics
**Selected model on the 347-row test period** (lower MAE and RMSE is better):

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| **Ridge (this model)** | 0.0081 | 0.0103 | 0.8552 |
| Baseline (straight line on `day_num`, same rows) | 0.0267 | 0.0309 | -0.3161 |

**All candidates** (cross-validation on the training period, then the same test rows):

| Model | CV RMSE (mean) | CV RMSE (std) | Test MAE | Test RMSE | Test R2 |
|---|---|---|---|---|---|
| Ridge (selected) | 0.0136 | 0.0066 | 0.0081 | 0.0103 | 0.8552 |
| Random Forest | 0.0177 | 0.0045 | 0.0127 | 0.0158 | 0.6575 |
| Gradient Boosting | 0.0190 | 0.0090 | 0.0135 | 0.0168 | 0.6139 |
| Linear Regression | 0.0201 | 0.0195 | 0.0082 | 0.0103 | 0.8541 |
| HistGradientBoosting | 0.0226 | 0.0134 | 0.0128 | 0.0160 | 0.6474 |

What the comparison showed:
- Seasonal features gave almost all of the improvement over the baseline (a straight line cannot follow the yearly cycle, so its R2 is negative).
- Ridge has the lowest mean CV RMSE and folds that are far more stable than plain Linear Regression's (std 0.0066 vs 0.0195). Plain Linear Regression scored almost the same on the test period, so the real-world gap between the two is small.
- The tree-based models scored clearly worse on the test period because they cannot extrapolate the upward price trend beyond the range seen in training.
- Lag and rolling features did not add much on this data, because the noise is independent from day to day. On real data they usually help, so this should be re-tested.

## Inputs and Outputs
- **Input** (`POST /predict`): `date` (YYYY-MM-DD) and `recent_prices` (at least 30 daily prices before that date, oldest first, ending the day before). `POST /predict/features` takes the 11 features directly.
- **Output:** `{"date": ..., "predicted_price": ..., "model": "Ridge"}`.
- **Worked example:** `date = 2026-11-12` with the 30 prices `0.62, 0.621, 0.622, 0.623, 0.624` repeated six times returns `predicted_price = 0.6261` (the README has the full curl command). Sending the same request to the live URL should return this value.
- `GET /health` reports the model name, `model_loaded` and the number of features.

## Limitations
- **Not validated on real data.** Every score above comes from generated data with a clean seasonal curve and independent noise. Real prices will be noisier and the scores will be worse.
- **Trained only up to 2025-11-18.** The model has not been retrained on the newest 347 days, and a trend model drifts as time passes. Retrain regularly.
- **The trend is linear.** `day_num` extends the trend in a straight line, so forecasts far beyond the training period become less reliable.
- **No events.** Holidays, supply shocks and promotions are not in the data, so they are not modelled.
- **Inputs are trusted.** The API checks the number of prices, that they are positive and the field ranges, but it cannot tell whether the prices are correct or in date order.
- **One-step-ahead scores.** The test scores use real previous-day prices as inputs. Feeding predictions back in to forecast further ahead was not evaluated.

## Ethical Considerations
- The model uses only dates and prices; it uses no personal data.
- Prices affect stores and customers. A wrong forecast could lead to over- or under-pricing, so outputs should be reviewed by a person before they drive pricing decisions.
- Training on synthetic data means no real customer or store information was used, but it also means the model has learned nothing about real PureDrop behaviour yet.

## Caveats and Recommendations
1. Retrain on PureDrop's real daily price history before relying on the forecasts (`docs/USAGE_GUIDE.md`, section 4), then re-check this card's numbers; the test `tests/test_model_card.py` will fail if the card and the model disagree.
2. Compare the forecasts with actual prices for a few weeks before automating anything.
3. Add authentication and request logging before exposing the API more widely.
4. Only load `model_best.pkl` from a source you trust, and keep scikit-learn at the pinned version (1.9.1) to avoid load errors.

## Maintenance
The date `2022-01-01` used for `day_num` is set in `app/main.py` (`BASE_DATE`) and must match the first date in the training data if the dataset changes. To rebuild everything: `python scripts/make_features.py` then `python scripts/compare_models.py`.
