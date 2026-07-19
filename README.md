# Library Rentals Demand Prediction — MLOps

Predicts hourly book-rental demand for a chain of public libraries in Jeddah, Saudi
Arabia, using weather, time, and branch/membership data. A neural network (trained
in `notebooks/02_library_rentals_full_pipeline.ipynb`) is served behind a small
Flask API, containerized with Docker.

## What's in this repo

```
.
├── app.py                  # Flask API (/health, /predict)
├── preprocessing.py         # Rebuilds the training-time feature engineering
├── models/
│   ├── model.pkl            # Trained Keras neural network (joblib-pickled)
│   └── scaler.pkl           # Fitted StandardScaler (43 input features)
├── data/
│   ├── hail_library_rentals.csv   # Training data (also used to rebuild encodings)
│   └── SeoulBikeData.csv          # Data from an earlier, related exploration
├── notebooks/
│   ├── 01_bike_rental_korea_exploration.ipynb
│   ├── 02_library_rentals_full_pipeline.ipynb   # The actual training pipeline
│   └── 03_mlops_followup_explained.ipynb
├── tests/test_api.py         # Smoke tests for the API
├── requirements.txt
├── Dockerfile
└── README.md
```

## Important fix vs. the original app.py

The model and scaler were trained on **43 engineered features** (cyclical
hour/month encoding, lag/rolling rental averages per branch, temperature²,
heat index, one-hot encoded season/membership/holiday/weekday, and smoothed
target-encoded branch/category — see the notebook, section "Part 5–6"). The
original `app.py` only forwarded 3 raw fields (`Hour`, `Temperature_C`,
`Humidity_pct`), which would fail immediately with a shape-mismatch error
against `scaler.transform()`.

`preprocessing.py` rebuilds the exact same cleaning + feature-engineering +
target-encoding pipeline (using the bundled `data/hail_library_rentals.csv`,
with the same `random_state=42` split used at training time) so a live request
with a handful of human-friendly fields gets turned into the correct 43-column
vector. Two things worth knowing about this reconstruction:

- **Target encoding** (`Branch_Target_Enc`, `Category_Target_Enc`) and the
  **lag/rolling-average fallback values** aren't stored in `model.pkl` /
  `scaler.pkl` — they're recomputed once at app startup from the training CSV.
  If you retrain the model on new data, keep `data/hail_library_rentals.csv`
  in sync so these lookups stay consistent with what the model actually learned.
- For a brand-new request there's no real "previous hour" of rentals to look
  up, so `Rentals_Lag1` / `Rentals_Roll3` fall back to that branch's historical
  median. This is a reasonable approximation, not a real-time signal — treat
  predictions as directional demand estimates, not exact forecasts.

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py                    # dev server on http://localhost:5000
```

### Health check
```bash
curl http://localhost:5000/health
```

### Predict
Only `Hour`, `Temperature_C`, and `Humidity_pct` are required — everything else
defaults to a sensible value if omitted.

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Hour": 18,
    "Temperature_C": 38,
    "Humidity_pct": 30,
    "Library_Branch": "Al Hamra Branch",
    "Top_Category": "Non-Fiction",
    "Season": "Summer",
    "Membership_Type": "Student",
    "Holiday": "No"
  }'
```

Response:
```json
{"predicted_rentals": 47.57}
```

## Running the tests

```bash
pip install pytest
pytest tests/ -v
```

## Docker

Build and run:

```bash
docker build -t library-rentals-api .
docker run -p 5000:5000 library-rentals-api
```

Then hit it the same way as above, against `http://localhost:5000`.

The image uses `gunicorn` (2 workers) rather than the Flask dev server, and
includes a `HEALTHCHECK` against `/health`.

## Publishing to GitHub

This repo is initialized locally with an initial commit. To push it:

```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```

If the repo doesn't exist yet on GitHub, create an empty one first (no README/
license, so it doesn't conflict with what's already committed here), then run
the commands above.

## Notes / limitations

- `model.pkl` was saved with `joblib.dump(nn_model, ...)` where `nn_model` is a
  Keras `Sequential` model — this works, but Keras's native `model.save()`
  (`.keras` format) is the more standard and version-safe way to persist Keras
  models going forward.
- `scaler.pkl` was fit with scikit-learn 1.9.0; `requirements.txt` pins the
  same version to avoid `InconsistentVersionWarning` / subtly different
  transform behavior on load.
- Predictions are clipped at 0 (rentals can't be negative) and rounded to 2
  decimal places.
