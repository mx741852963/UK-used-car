# UK Used Car Pricing & Deal Classifier

End-to-end Scikit-Learn pipeline that predicts UK used-car prices (`GBP`) and classifies listings into deterministic pricing tiers.

## Model & Metrics (Test Set)

* **Pipeline:** `Pipeline([("prep", ColumnTransformer(OneHotEncoder + passthrough)), ("model", HistGradientBoostingRegressor)])`
* **Artifact:** `car_pricing_pipeline.pkl`
* **Output:** `listings_classified.csv`
* **R²:** `0.97`
* **RMSE:** `£1,797.00`
* **MAE:** `£1,106.88`
* **MedAE:** `£758.46`
* **MdAPE:** `0.05`
* **Bias:** `-21.96`

## Classification Logic (`classify_listing`)

Based on `pct_err = (y_true - y_pred) / y_true` (evaluated in order via `np.select`):

* `Low_Price_Check`: `y_true < 2000` and `pct_err < -0.15` (33)
* `Suspicious_Low`: `pct_err < -0.50` (25)
* `Deal`: `-0.50 <= pct_err <= -0.15` (1,100)
* `Overpriced`: `0.15 <= pct_err <= 0.50` (679)
* `Suspicious_High`: `pct_err > 0.50` (6)
* `Fair`: default (17,995)

## Scope & Data Limitations

* **Market Scope:** Trained on UK used-car listings (`GBP`, UK `tax`, UK `mpg`). Do not use directly for other markets/currencies without retraining.
* **Missing Trim/Spec:** No `trim` column; high-spec variants (e.g., AMG) can look mispriced relative to base models.
* **Engine Size Anomalies:** `engineSize == 0.0` appears in parts of the dataset (e.g., some Audi listings).
* **Low-Mileage Listings:** `Deal` includes low-mileage/demo cars (`mileage < 2000`; 91 rows in the `top_deals` filter snapshot).

## Quick Usage

```python
import joblib
import numpy as np

pipe = joblib.load("car_pricing_pipeline.pkl")
y_pred = pipe.predict(X_test)
status = classify_listing(y_test, y_pred)

```# UK-used-car
