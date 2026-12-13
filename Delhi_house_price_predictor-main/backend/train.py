import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    BASE_DIR / "data" / "MagicBricks.csv",
    BASE_DIR / "MagicBricks.csv",
    BASE_DIR.parent / "data" / "MagicBricks.csv",
    BASE_DIR.parent / "MagicBricks.csv",
]
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

NUMERIC_FEATURES = ["Area", "BHK", "Bathroom", "Parking"]
CATEGORICAL_FEATURES = ["Locality", "Type", "Furnishing", "Transaction", "Status"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Price"
RARE_LOCALITY_MIN_COUNT = 5


def find_dataset() -> Path:
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    searched = "\n  - ".join(str(p) for p in DATA_CANDIDATES)
    raise FileNotFoundError(
        f"Could not find MagicBricks.csv. Checked:\n  - {searched}\n"
        "Download the dataset from Kaggle and place MagicBricks.csv in backend/data/MagicBricks.csv."
    )


def clean_locality(value: object) -> str:
    if pd.isna(value):
        return "Other"
    text = str(value).strip()
    if not text:
        return "Other"

    # Remove noisy MagicBricks listing suffixes such as "carpet area 650 sqft status..."
    text = re.split(
        r"\b(?:carpet area|super area|built-up area|status|transaction|floor)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    # If a specific society/building precedes a comma (e.g. "Citizen Apartment, Rohini Sector 13"),
    # keep the broader locality segment at the end.
    if "," in text:
        parts = [part.strip() for part in text.split(",") if part.strip()]
        if parts:
            text = parts[-1]

    text = re.sub(r"\s+", " ", text).strip(" ,.-")
    return text if text else "Other"


def clean_category(series: pd.Series, default_label: str) -> pd.Series:
    return (
        series.fillna(default_label)
        .astype(str)
        .str.strip()
        .replace({"": default_label, "nan": default_label, "None": default_label})
    )


def format_inr(amount: float) -> str:
    return f"₹{amount:,.0f}"


def train() -> None:
    dataset_path = find_dataset()
    print(f"Loading dataset from: {dataset_path}")
    df = pd.read_csv(dataset_path)

    # Drop Per_Sqft to prevent target leakage (Per_Sqft is derived from Price / Area)
    if "Per_Sqft" in df.columns:
        df = df.drop(columns=["Per_Sqft"])

    # Coerce numeric columns and drop rows with missing/non-positive Price or Area
    for col in NUMERIC_FEATURES + [TARGET_COLUMN]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET_COLUMN, "Area"]).copy()
    df = df[(df[TARGET_COLUMN] > 0) & (df["Area"] > 0)].copy()

    # Clean locality names and group rare localities into "Other"
    df["Locality"] = df["Locality"].apply(clean_locality)
    locality_counts = df["Locality"].value_counts()
    common_localities = set(locality_counts[locality_counts >= RARE_LOCALITY_MIN_COUNT].index)
    df["Locality"] = df["Locality"].where(df["Locality"].isin(common_localities), "Other")

    # Normalize categorical columns
    for col, fallback in [
        ("Type", "Apartment"),
        ("Furnishing", "Semi-Furnished"),
        ("Transaction", "Resale"),
        ("Status", "Ready_to_move"),
    ]:
        df[col] = clean_category(df[col], fallback)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Train on log-transformed target prices
    y_train_log = np.log1p(y_train)
    pipeline.fit(X_train, y_train_log)

    # Predict and invert log transformation back to INR
    y_pred_log = pipeline.predict(X_test)
    y_pred_inr = np.expm1(y_pred_log)

    r2 = float(r2_score(y_test, y_pred_inr))
    mae = float(mean_absolute_error(y_test, y_pred_inr))

    print(f"Evaluation on test set ({len(X_test)} samples):")
    print(f"  R² Score : {r2:.4f}")
    print(f"  MAE (INR): {format_inr(mae)}")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved trained pipeline to: {MODEL_PATH}")

    localities = sorted([loc for loc in df["Locality"].unique() if loc != "Other"])
    if "Other" in df["Locality"].unique():
        localities.append("Other")

    metadata = {
        "localities": localities,
        "property_types": sorted(df["Type"].unique().tolist()),
        "furnishings": sorted(df["Furnishing"].unique().tolist()),
        "transactions": sorted(df["Transaction"].unique().tolist()),
        "statuses": sorted(df["Status"].unique().tolist()),
        "metrics": {
            "r2_score": round(r2, 4),
            "mae_inr": round(mae, 2),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved dropdown metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    train()
