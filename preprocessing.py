"""
preprocessing.py

Rebuilds the exact feature-engineering pipeline used to train model.pkl / scaler.pkl
(see notebooks/02_library_rentals_full_pipeline.ipynb) so that a single incoming
API request can be turned into the same 43-column feature vector the model expects.

Why this file exists
---------------------
The original app.py only forwarded 3 raw fields (Hour, Temperature_C, Humidity_pct)
straight into scaler.transform(). The scaler/model were actually fit on 43 engineered
columns (cyclical encodings, lag features, target-encoded branch/category, one-hot
dummies, interaction terms, etc). Calling scaler.transform() with 3 columns would
raise a shape-mismatch error at request time. This module closes that gap.

Two pieces of training-time state can't be recovered from model.pkl/scaler.pkl alone
and have to be rebuilt from the original training data (data/hail_library_rentals.csv):
  1. The smoothed target-encoding lookup tables for Library_Branch and Top_Category.
  2. Per-branch median Rentals_Lag1 / Rentals_Roll3, used as the fallback for a
     brand-new, history-less request (mirrors how the notebook filled the first-row
     NaNs for each branch during training).
Both are rebuilt once at startup using the *same* cleaning + split logic as the
notebook (random_state=42), so the numbers match what the model was actually trained on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/hail_library_rentals.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
SMOOTHING = 10


def _clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors the cleaning cells in 02_library_rentals_full_pipeline.ipynb."""
    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["Date"])

    numeric_cols = [
        "Temperature_C", "Humidity_pct", "Wind_Speed_ms",
        "Visibility_m", "Solar_Radiation_MJm2", "Rainfall_mm",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["Temperature_C"] < 0, "Temperature_C"] = np.nan
    df.loc[df["Rentals_Count"] < 0, "Rentals_Count"] = np.nan

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    text_cols = ["Library_Branch", "Top_Category", "Season", "Membership_Type"]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip().str.title()

    def _yes_no(series: pd.Series) -> pd.Series:
        m = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
        return series.astype(str).str.strip().str.lower().map(m)

    df["Holiday"] = _yes_no(df["Holiday"])
    df["Functioning_Day"] = _yes_no(df["Functioning_Day"])

    cat_cols = ["Season", "Holiday", "Functioning_Day", "Library_Branch", "Top_Category", "Membership_Type"]
    for col in cat_cols:
        df[col] = df[col].replace("", np.nan).replace("Nan", np.nan).fillna("Unknown")

    if "Snowfall_cm" in df.columns:
        df = df.drop(columns=["Snowfall_cm"])

    df = df.drop_duplicates()
    df = df[df["Functioning_Day"] == "Yes"]
    df = df.reset_index(drop=True)
    df["Rentals_Count"] = df["Rentals_Count"].fillna(df["Rentals_Count"].median())
    return df


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors the feature-engineering cells (Month/Day, cyclical, lag, interactions)."""
    df = df.copy()

    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["Is_Peak_Hour"] = df["Hour"].apply(lambda h: 1 if (9 <= h <= 11 or 16 <= h <= 19) else 0)

    def temp_bin(t):
        if t < 25:
            return "Cool"
        elif t <= 35:
            return "Warm"
        return "Hot"

    df["Temperature_Bin"] = df["Temperature_C"].apply(temp_bin)
    df["Is_Weekend"] = df["Date"].dt.weekday.apply(lambda d: 1 if d in [4, 5] else 0)

    df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

    df = df.sort_values(["Library_Branch", "Date", "Hour"]).reset_index(drop=True)
    df["Rentals_Lag1"] = df.groupby("Library_Branch")["Rentals_Count"].shift(1)
    df["Rentals_Roll3"] = (
        df.groupby("Library_Branch")["Rentals_Count"].shift(1).rolling(3).mean()
    )
    df["Rentals_Lag1"] = df.groupby("Library_Branch")["Rentals_Lag1"].transform(lambda s: s.fillna(s.median()))
    df["Rentals_Roll3"] = df.groupby("Library_Branch")["Rentals_Roll3"].transform(lambda s: s.fillna(s.median()))

    df["Temperature_sq"] = df["Temperature_C"] ** 2
    df["Heat_Index"] = df["Temperature_C"] * df["Humidity_pct"] / 100
    df["Peak_Weekday"] = df["Is_Peak_Hour"] * (1 - df["Is_Weekend"])

    df["Is_Raining"] = (df["Rainfall_mm"] > 0).astype(int)
    df["Is_Sunny"] = (df["Solar_Radiation_MJm2"] > df["Solar_Radiation_MJm2"].median()).astype(int)
    df["Holiday_Weekend"] = ((df["Holiday"] == "Yes") & (df["Is_Weekend"] == 1)).astype(int)

    return df


class FeatureBuilder:
    """Rebuilds training-time lookup state once, then transforms single requests."""

    def __init__(self, data_path: str = DATA_PATH, feature_order: list[str] | None = None):
        raw = pd.read_csv(data_path)
        df = _clean_raw(raw)
        df = _engineer(df)

        df = df.drop(columns=["Date"])
        df = pd.get_dummies(
            df,
            columns=["Season", "Membership_Type", "Holiday", "Functioning_Day", "Temperature_Bin", "Day_of_Week"],
            drop_first=True,
        )

        X = df.drop(columns=["Rentals_Count"])
        y = df["Rentals_Count"]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

        self.global_mean = float(y_train.mean())

        def fit_target_encoding(train_col, train_target):
            stats = train_target.groupby(train_col).agg(["mean", "count"])
            return (stats["mean"] * stats["count"] + self.global_mean * SMOOTHING) / (stats["count"] + SMOOTHING)

        self.branch_map = fit_target_encoding(X_train["Library_Branch"], y_train)
        self.category_map = fit_target_encoding(X_train["Top_Category"], y_train)

        # Per-branch fallback for lag/rolling features when a live request has no history.
        self.branch_lag1_median = df.groupby("Library_Branch")["Rentals_Lag1"].median() if "Library_Branch" in df.columns else None
        self.branch_roll3_median = df.groupby("Library_Branch")["Rentals_Roll3"].median() if "Library_Branch" in df.columns else None
        self.overall_lag1_median = float(X_train["Rentals_Lag1"].median())
        self.overall_roll3_median = float(X_train["Rentals_Roll3"].median())

        self.dummy_columns = [c for c in df.columns if any(
            c.startswith(p + "_") for p in
            ["Season", "Membership_Type", "Holiday", "Functioning_Day", "Temperature_Bin", "Day_of_Week"]
        )]

        # Authoritative column order: whatever the fitted scaler was trained on.
        self.feature_order = feature_order

    def build_row(self, payload: dict) -> pd.DataFrame:
        """
        payload keys (raw, human-friendly inputs):
          Date (DD/MM/YYYY, optional - defaults to today), Hour, Temperature_C, Humidity_pct,
          Wind_Speed_ms, Visibility_m, Solar_Radiation_MJm2, Rainfall_mm,
          Library_Branch, Top_Category, Season, Membership_Type, Holiday
        Anything omitted falls back to a sensible default (median/most common value).
        """
        date = pd.to_datetime(payload.get("Date"), format="%d/%m/%Y", errors="coerce")
        if pd.isna(date):
            date = pd.Timestamp.today()

        hour = int(payload.get("Hour", 12))
        temperature_c = float(payload.get("Temperature_C", 25.0))
        humidity = float(payload.get("Humidity_pct", 50.0))
        wind = float(payload.get("Wind_Speed_ms", 2.0))
        visibility = float(payload.get("Visibility_m", 1500))
        solar = float(payload.get("Solar_Radiation_MJm2", 1.0))
        rainfall = float(payload.get("Rainfall_mm", 0.0))
        branch = str(payload.get("Library_Branch", "Unknown")).strip().title()
        category = str(payload.get("Top_Category", "Unknown")).strip().title()
        season = str(payload.get("Season", "Winter")).strip().title()
        membership = str(payload.get("Membership_Type", "Unknown")).strip().title()
        holiday = str(payload.get("Holiday", "No")).strip().title()

        month = date.month
        day = date.day
        day_of_week = date.day_name()
        is_peak_hour = 1 if (9 <= hour <= 11 or 16 <= hour <= 19) else 0
        is_weekend = 1 if date.weekday() in [4, 5] else 0
        temp_bin = "Cool" if temperature_c < 25 else ("Warm" if temperature_c <= 35 else "Hot")

        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)

        lag1 = self.branch_lag1_median.get(branch, self.overall_lag1_median) if self.branch_lag1_median is not None else self.overall_lag1_median
        roll3 = self.branch_roll3_median.get(branch, self.overall_roll3_median) if self.branch_roll3_median is not None else self.overall_roll3_median

        temperature_sq = temperature_c ** 2
        heat_index = temperature_c * humidity / 100
        peak_weekday = is_peak_hour * (1 - is_weekend)
        is_raining = 1 if rainfall > 0 else 0
        is_sunny = 1 if solar > 1.0 else 0  # approx median fallback
        holiday_weekend = 1 if (holiday == "Yes" and is_weekend == 1) else 0

        branch_enc = self.branch_map.get(branch, self.global_mean)
        category_enc = self.category_map.get(category, self.global_mean)

        row = {
            "Hour": hour,
            "Temperature_C": temperature_c,
            "Humidity_pct": humidity,
            "Wind_Speed_ms": wind,
            "Visibility_m": visibility,
            "Solar_Radiation_MJm2": solar,
            "Rainfall_mm": rainfall,
            "Month": month,
            "Day": day,
            "Is_Peak_Hour": is_peak_hour,
            "Is_Weekend": is_weekend,
            "Hour_sin": hour_sin,
            "Hour_cos": hour_cos,
            "Month_sin": month_sin,
            "Month_cos": month_cos,
            "Rentals_Lag1": lag1,
            "Rentals_Roll3": roll3,
            "Temperature_sq": temperature_sq,
            "Heat_Index": heat_index,
            "Peak_Weekday": peak_weekday,
            "Is_Raining": is_raining,
            "Is_Sunny": is_sunny,
            "Holiday_Weekend": holiday_weekend,
            f"Season_{season}": True,
            f"Membership_Type_{membership}": True,
            f"Holiday_{holiday}": True,
            f"Temperature_Bin_{temp_bin}": True,
            f"Day_of_Week_{day_of_week}": True,
            "Branch_Target_Enc": branch_enc,
            "Category_Target_Enc": category_enc,
        }

        for col in self.dummy_columns:
            row.setdefault(col, False)

        ordered_cols = self.feature_order if self.feature_order is not None else list(row.keys())
        full_row = {col: row.get(col, False) for col in ordered_cols}
        return pd.DataFrame([full_row], columns=ordered_cols)
