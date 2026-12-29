"""
Step 2: Time-Based Split (2021-2024 Train -> 2025 Test) & Baseline 3-Class Model
Target: collision_severity (Slight, Serious, Fatal)

Leakage & Scope Rules:
  - Dropped IDs/raw time: collision_index, date, time, year (used only for split)
  - Dropped coords (per project choice): latitude, longitude
  - Dropped raw district ID (high cardinality): local_authority_ons_district
    -> Extracted 3-category `country` (England / Scotland / Wales)
  - Dropped reporting metadata (leakage): collision_injury_based
  - Dropped all casualty outcome columns (leakage):
    number_of_casualties, casualties_fatal, casualties_serious,
    casualties_slight, casualties_pedestrian
  - Dropped indirect proxy: vehicles_unknown_type
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("gb_road_accidents_2021_2025.csv")
CLASSES = ["Slight", "Serious", "Fatal"]

DROP_COLS = [
    "collision_index",
    "date",
    "time",
    "latitude",
    "longitude",
    "local_authority_ons_district",
    "collision_injury_based",
    "vehicles_unknown_type",
    "number_of_casualties",
    "casualties_fatal",
    "casualties_serious",
    "casualties_slight",
    "casualties_pedestrian",
]

CAT_COLS = [
    "country",
    "weekday",
    "road_type",
    "junction_detail",
    "junction_control",
    "weather_conditions",
    "light_conditions",
    "road_surface_conditions",
    "urban_or_rural_area",
]

NUM_COLS = [
    "speed_limit",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_single_vehicle",
    "vehicles_car",
    "vehicles_taxi",
    "vehicles_motorcycle",
    "vehicles_pedal_cycle",
    "vehicles_van_lgv",
    "vehicles_hgv",
    "vehicles_bus_coach",
    "vehicles_other",
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["country"] = out["local_authority_ons_district"].str[0].map(
        {"E": "England", "S": "Scotland", "W": "Wales"}
    )
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * (out["month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * (out["month"] - 1) / 12.0)
    out["is_weekend"] = out["weekday"].isin(["Saturday", "Sunday"]).astype(int)
    out["is_single_vehicle"] = (out["number_of_vehicles"] == 1).astype(int)

    # Note: number_of_vehicles is omitted for linear model to avoid exact
    # multicollinearity with the individual vehicle type counts.
    return out[NUM_COLS + CAT_COLS]


def build_pipeline(class_weight=None) -> Pipeline:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    pre = ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])
    clf = LogisticRegression(
        max_iter=500,
        class_weight=class_weight,
        random_state=42,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(name: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series):
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)
    # Align probability columns with CLASSES order
    col_idx = [list(pipe.classes_).index(c) for c in CLASSES]
    probs_ord = probs[:, col_idx]
    y_test_idx = pd.Series(y_test).map({c: i for i, c in enumerate(CLASSES)}).values

    macro_f1 = f1_score(y_test, preds, average="macro", labels=CLASSES)
    weighted_f1 = f1_score(y_test, preds, average="weighted", labels=CLASSES)
    roc_ovr = roc_auc_score(y_test_idx, probs_ord, multi_class="ovr", average="macro")
    acc = (preds == y_test.values).mean()

    print(f"\n{'=' * 70}")
    print(f"MODEL: {name}")
    print(f"  Accuracy    : {acc:.4f} (majority baseline = {(y_test == 'Slight').mean():.4f})")
    print(f"  Macro F1    : {macro_f1:.4f}")
    print(f"  Weighted F1 : {weighted_f1:.4f}")
    print(f"  Macro AUC   : {roc_ovr:.4f} (One-vs-Rest)")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, labels=CLASSES, digits=3, zero_division=0))
    cm = confusion_matrix(y_test, preds, labels=CLASSES)
    cm_df = pd.DataFrame(
        cm,
        index=[f"True:{c}" for c in CLASSES],
        columns=[f"Pred:{c}" for c in CLASSES],
    )
    print("Confusion Matrix:")
    print(cm_df.to_string())


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Time-based split
    train_mask = df["year"] <= 2024
    test_mask = df["year"] == 2025

    df_train = df.loc[train_mask].reset_index(drop=True)
    df_test = df.loc[test_mask].reset_index(drop=True)

    X_train = prepare_features(df_train)
    y_train = df_train["collision_severity"]
    X_test = prepare_features(df_test)
    y_test = df_test["collision_severity"]

    print("\n=== Time-Based Split Summary ===")
    print(f"  Train (2021–2024): {len(X_train):,} rows ({100 * len(X_train) / len(df):.1f}%)")
    print(f"  Test  (2025)     : {len(X_test):,} rows ({100 * len(X_test) / len(df):.1f}%)")
    print(f"  Features used    : {X_train.shape[1]} ({len(NUM_COLS)} numeric, {len(CAT_COLS)} categorical)")

    # Check both unweighted and class-weighted Logistic Regression
    for name, cw in [
        ("Logistic Regression (unweighted)", None),
        ("Logistic Regression (class_weight='balanced')", "balanced"),
    ]:
        pipe = build_pipeline(class_weight=cw)
        pipe.fit(X_train, y_train)
        evaluate(name, pipe, X_test, y_test)


if __name__ == "__main__":
    main()
