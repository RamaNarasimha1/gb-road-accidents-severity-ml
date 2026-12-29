"""
Step 3: Probabilistic Hot-Deck Imputation + 4-Model Comparison
STRICTLY inside 2021-2024 (Train: 2021-2023, Val: 2024).
2025 is COMPLETELY UNTOUCHED as the final holdout test set.

Imputation rule (fitted on train ONLY, raw CSV never modified):
  - Keep explicit 'Missing' for MNAR columns whose missingness has its own
    distinct severity profile:
      * junction_control        (42.06% missing -> 2.30% Fatal, 24.62% Serious)
      * road_surface_conditions ( 0.70% missing -> 0.28% Fatal, 11.34% Serious)
      * junction_detail         ( 1.23% missing -> 0.77% Fatal, 20.64% Serious)
  - Probabilistic (stochastic) Hot-Deck Imputation matched on
    (road_type, speed_limit, urban_or_rural_area) for tiny-missing columns:
      * light_conditions    (18 missing in 2021-2024)
      * weather_conditions  (12 missing in 2021-2024)
      * urban_or_rural_area ( 8 missing in 2021-2024) -> matched on (road_type, speed_limit)
      * speed_limit         ( 3 missing in 2021-2024) -> matched on (road_type, urban_or_rural_area)
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

DATA_PATH = Path("gb_road_accidents_2021_2025.csv")
CLASSES = ["Slight", "Serious", "Fatal"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

EXPLICIT_MISSING_COLS = [
    "junction_control",
    "junction_detail",
    "road_surface_conditions",
]

HOT_DECK_SPECS = [
    # (target_col, group_cols)
    ("speed_limit", ["road_type", "urban_or_rural_area"]),
    ("urban_or_rural_area", ["road_type", "speed_limit"]),
    ("light_conditions", ["road_type", "speed_limit", "urban_or_rural_area"]),
    ("weather_conditions", ["road_type", "speed_limit", "urban_or_rural_area"]),
]

CAT_COLS = [
    "country",
    "weekday",
    "speed_limit_cat",
    "road_type",
    "junction_detail",
    "junction_control",
    "weather_conditions",
    "light_conditions",
    "road_surface_conditions",
    "urban_or_rural_area",
]

NUM_COLS = [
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


class ProbabilisticHotDeckImputer:
    """
    Stochastic hot-deck imputer:
    For each missing cell, samples a replacement value from the observed
    conditional distribution P(col | group_cols) learned ONLY on train data.
    Falls back to global distribution P(col) if a group is unseen.
    """

    def __init__(self, specs, seed=42):
        self.specs = specs
        self.seed = seed
        self.group_dists_ = {}
        self.global_dists_ = {}

    def fit(self, df: pd.DataFrame):
        for col, gcols in self.specs:
            valid = df.dropna(subset=[col])
            # Global fallback distribution
            vc_global = valid[col].value_counts(normalize=True)
            self.global_dists_[col] = (vc_global.index.to_numpy(), vc_global.to_numpy())

            # Conditional distributions per group key
            g_map = {}
            valid_g = valid.dropna(subset=gcols)
            for key, grp in valid_g.groupby(gcols, sort=False):
                vc = grp[col].value_counts(normalize=True)
                g_map[key] = (vc.index.to_numpy(), vc.to_numpy())
            self.group_dists_[col] = g_map
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        rng = np.random.default_rng(self.seed)
        total_filled = 0
        for col, gcols in self.specs:
            miss_idx = out.index[out[col].isna()]
            if len(miss_idx) == 0:
                continue
            g_map = self.group_dists_[col]
            g_vals, g_probs = self.global_dists_[col]
            filled = []
            for idx in miss_idx:
                if len(gcols) == 1:
                    key = out.at[idx, gcols[0]]
                else:
                    key = tuple(out.at[idx, g] for g in gcols)
                vals, probs = g_map.get(key, (g_vals, g_probs))
                filled.append(rng.choice(vals, p=probs))
            out.loc[miss_idx, col] = filled
            total_filled += len(miss_idx)
        return out, total_filled


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in EXPLICIT_MISSING_COLS:
        out[col] = out[col].fillna("Missing")
    out["country"] = out["local_authority_ons_district"].str[0].map(
        {"E": "England", "S": "Scotland", "W": "Wales"}
    )
    out["speed_limit_cat"] = out["speed_limit"].astype(int).astype(str)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * (out["month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * (out["month"] - 1) / 12.0)
    out["is_weekend"] = out["weekday"].isin(["Saturday", "Sunday"]).astype(int)
    out["is_single_vehicle"] = (out["number_of_vehicles"] == 1).astype(int)
    return out


def compute_metrics(name, y_true_idx, probs_ord, elapsed_s):
    preds_idx = np.argmax(probs_ord, axis=1)
    acc = (preds_idx == y_true_idx).mean()
    macro_f1 = f1_score(y_true_idx, preds_idx, average="macro", labels=[0, 1, 2])
    weighted_f1 = f1_score(y_true_idx, preds_idx, average="weighted", labels=[0, 1, 2])
    auc = roc_auc_score(y_true_idx, probs_ord, multi_class="ovr", average="macro")
    recalls = recall_score(y_true_idx, preds_idx, average=None, labels=[0, 1, 2])
    return {
        "Model": name,
        "AUC (OvR)": round(auc, 4),
        "Macro F1": round(macro_f1, 4),
        "Weighted F1": round(weighted_f1, 4),
        "Accuracy": round(acc, 4),
        "Rec:Slight": round(recalls[0], 3),
        "Rec:Serious": round(recalls[1], 3),
        "Rec:Fatal": round(recalls[2], 3),
        "Time(s)": round(elapsed_s, 1),
    }


def main():
    df_all = pd.read_csv(DATA_PATH, low_memory=False)
    # STRICTLY exclude 2025!
    df_dev = df_all[df_all["year"] <= 2024].copy()
    del df_all

    train_df = df_dev[df_dev["year"] <= 2023].reset_index(drop=True)
    val_df = df_dev[df_dev["year"] == 2024].reset_index(drop=True)

    print(f"STRICT 2021-2024 DEV SPLIT (2025 UNTOUCHED):")
    print(f"  Train (2021-2023): {len(train_df):,} rows")
    print(f"  Val   (2024)     : {len(val_df):,} rows")

    # Apply Probabilistic Hot-Deck Imputation (fit on 2021-2023 ONLY)
    hd = ProbabilisticHotDeckImputer(HOT_DECK_SPECS, seed=42).fit(train_df)
    train_df, n_tr = hd.transform(train_df)
    val_df, n_va = hd.transform(val_df)
    print(f"  Hot-deck filled  : {n_tr} cells in train, {n_va} cells in val")

    train_fe = engineer_features(train_df)
    val_fe = engineer_features(val_df)

    # Linear feature matrix (no number_of_vehicles to avoid collinearity)
    X_tr_lin = train_fe[NUM_COLS + CAT_COLS]
    X_va_lin = val_fe[NUM_COLS + CAT_COLS]

    # Tree feature matrix (adds numeric speed_limit & number_of_vehicles)
    tree_num = NUM_COLS + ["speed_limit", "number_of_vehicles"]
    X_tr_tree = train_fe[tree_num + CAT_COLS].copy()
    X_va_tree = val_fe[tree_num + CAT_COLS].copy()
    for c in CAT_COLS:
        X_tr_tree[c] = X_tr_tree[c].astype("category")
        X_va_tree[c] = pd.Categorical(X_va_tree[c], categories=X_tr_tree[c].cat.categories)

    y_tr = train_fe["collision_severity"].map(CLASS_TO_IDX).values
    y_va = val_fe["collision_severity"].map(CLASS_TO_IDX).values

    print(f"  Majority baseline (Val 2024): {(y_va == 0).mean():.4f} accuracy\n")

    results = []

    # 1. Logistic Regression (unweighted, categorical speed_limit)
    t0 = time.time()
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CAT_COLS),
    ])
    lr = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    lr.fit(X_tr_lin, y_tr)
    results.append(compute_metrics("LogReg (unweighted)", y_va, lr.predict_proba(X_va_lin), time.time() - t0))

    # 2. Logistic Regression (balanced)
    t0 = time.time()
    lr_bal = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
    ])
    lr_bal.fit(X_tr_lin, y_tr)
    results.append(compute_metrics("LogReg (balanced)", y_va, lr_bal.predict_proba(X_va_lin), time.time() - t0))

    # 3. LightGBM (unweighted)
    t0 = time.time()
    lgb = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=100000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb.fit(X_tr_tree, y_tr)
    results.append(compute_metrics("LightGBM (unweighted)", y_va, lgb.predict_proba(X_va_tree), time.time() - t0))

    # 4. LightGBM (balanced)
    t0 = time.time()
    lgb_bal = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_bal.fit(X_tr_tree, y_tr)
    results.append(compute_metrics("LightGBM (balanced)", y_va, lgb_bal.predict_proba(X_va_tree), time.time() - t0))

    # 5. XGBoost (unweighted, native categorical)
    t0 = time.time()
    xgb = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        enable_categorical=True,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_tr_tree, y_tr)
    results.append(compute_metrics("XGBoost (unweighted)", y_va, xgb.predict_proba(X_va_tree), time.time() - t0))

    # 6. CatBoost (unweighted, native categorical)
    t0 = time.time()
    X_tr_cb = train_fe[tree_num + CAT_COLS].copy()
    X_va_cb = val_fe[tree_num + CAT_COLS].copy()
    for c in CAT_COLS:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
    cb = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=500,
        learning_rate=0.07,
        depth=6,
        random_seed=42,
        verbose=0,
    )
    cb.fit(X_tr_cb, y_tr, cat_features=CAT_COLS)
    results.append(compute_metrics("CatBoost (unweighted)", y_va, cb.predict_proba(X_va_cb), time.time() - t0))

    res_df = pd.DataFrame(results).sort_values("AUC (OvR)", ascending=False)
    print("=" * 98)
    print("VALIDATION RESULTS ON 2024 (TRAIN: 2021-2023 | 2025 UNTOUCHED)")
    print("=" * 98)
    print(res_df.to_string(index=False))

    # Save top LightGBM feature importances
    imp = pd.Series(lgb.feature_importances_, index=X_tr_tree.columns).sort_values(ascending=False)
    print("\n=== Top 12 Feature Importances (LightGBM unweighted) ===")
    for k, v in imp.head(12).items():
        print(f"  {k:26s}: {int(v):,}")


if __name__ == "__main__":
    main()
