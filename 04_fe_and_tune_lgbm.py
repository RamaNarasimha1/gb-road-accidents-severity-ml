"""
Step 4: Feature Engineering + LightGBM Hyperparameter Tuning
STRICTLY inside 2021-2024 (Train: 2021-2023, Val: 2024).
2025 is COMPLETELY UNTOUCHED as the final holdout test set.

Tests:
  A. Previous LightGBM baseline (26 features)
  B. + Domain Feature Engineering (interaction & vehicle-mix features)
  C. + LightGBM Hyperparameter Tuning (on engineered features)
  D. Ablation: What if we add local_authority_ons_district (city/council ID)?
     (Just to measure how much location signal exists without lat/lon.)
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from lightgbm import LGBMClassifier, early_stopping

DATA_PATH = Path("gb_road_accidents_2021_2025.csv")
CLASSES = ["Slight", "Serious", "Fatal"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

EXPLICIT_MISSING_COLS = [
    "junction_control",
    "junction_detail",
    "road_surface_conditions",
]

HOT_DECK_SPECS = [
    ("speed_limit", ["road_type", "urban_or_rural_area"]),
    ("urban_or_rural_area", ["road_type", "speed_limit"]),
    ("light_conditions", ["road_type", "speed_limit", "urban_or_rural_area"]),
    ("weather_conditions", ["road_type", "speed_limit", "urban_or_rural_area"]),
]

BASE_CAT = [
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

BASE_NUM = [
    "speed_limit",
    "number_of_vehicles",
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

ENG_CAT = [
    "road_x_speed",
    "rural_x_speed",
    "urban_x_light",
    "junction_x_control",
    "surface_x_weather",
]

ENG_NUM = [
    "hour",
    "month",
    "hour_of_week",
    "is_night",
    "is_rush_hour",
    "is_dark_unlit",
    "is_vulnerable_user",
    "has_motorcycle",
    "has_pedal_cycle",
    "has_hgv",
    "has_high_winds",
    "is_raining",
    "is_pileup_3plus",
    "car_share",
    "vulnerable_share",
    "heavy_share",
    "is_self_rep_any",
]


class ProbabilisticHotDeckImputer:
    def __init__(self, specs, seed=42):
        self.specs = specs
        self.seed = seed
        self.group_dists_ = {}
        self.global_dists_ = {}

    def fit(self, df: pd.DataFrame):
        for col, gcols in self.specs:
            valid = df.dropna(subset=[col])
            vc_global = valid[col].value_counts(normalize=True)
            self.global_dists_[col] = (vc_global.index.to_numpy(), vc_global.to_numpy())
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
        for col, gcols in self.specs:
            miss_idx = out.index[out[col].isna()]
            if len(miss_idx) == 0:
                continue
            g_map = self.group_dists_[col]
            g_vals, g_probs = self.global_dists_[col]
            filled = []
            for idx in miss_idx:
                key = out.at[idx, gcols[0]] if len(gcols) == 1 else tuple(out.at[idx, g] for g in gcols)
                vals, probs = g_map.get(key, (g_vals, g_probs))
                filled.append(rng.choice(vals, p=probs))
            out.loc[miss_idx, col] = filled
        return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in EXPLICIT_MISSING_COLS:
        out[col] = out[col].fillna("Missing")

    # Base features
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

    # Engineered domain interactions & flags
    out["road_x_speed"] = out["road_type"].astype(str) + "_" + out["speed_limit_cat"]
    out["rural_x_speed"] = out["urban_or_rural_area"].astype(str) + "_" + out["speed_limit_cat"]
    out["urban_x_light"] = out["urban_or_rural_area"].astype(str) + "_" + out["light_conditions"].astype(str)
    out["junction_x_control"] = out["junction_detail"].astype(str) + "_" + out["junction_control"].astype(str)
    out["surface_x_weather"] = out["road_surface_conditions"].astype(str) + "_" + out["weather_conditions"].astype(str)

    wd_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    out["hour_of_week"] = out["weekday"].map(wd_map) * 24 + out["hour"]
    out["is_night"] = out["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    out["is_rush_hour"] = out["hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)
    out["is_dark_unlit"] = out["light_conditions"].isin(
        ["Darkness - no lighting", "Darkness - lights unlit"]
    ).astype(int)

    nv = out["number_of_vehicles"].clip(lower=1)
    out["has_motorcycle"] = (out["vehicles_motorcycle"] > 0).astype(int)
    out["has_pedal_cycle"] = (out["vehicles_pedal_cycle"] > 0).astype(int)
    out["is_vulnerable_user"] = ((out["vehicles_motorcycle"] + out["vehicles_pedal_cycle"]) > 0).astype(int)
    out["has_hgv"] = (out["vehicles_hgv"] > 0).astype(int)
    out["has_high_winds"] = out["weather_conditions"].str.contains("high winds", na=False).astype(int)
    out["is_raining"] = out["weather_conditions"].str.contains("Raining", na=False).astype(int)
    out["is_pileup_3plus"] = (out["number_of_vehicles"] >= 3).astype(int)

    out["car_share"] = out["vehicles_car"] / nv
    out["vulnerable_share"] = (out["vehicles_motorcycle"] + out["vehicles_pedal_cycle"]) / nv
    out["heavy_share"] = (out["vehicles_hgv"] + out["vehicles_bus_coach"]) / nv

    out["is_self_rep_any"] = (
        (out["junction_detail"] == "unknown (self reported)")
        | (out["junction_control"] == "unknown (self reported)")
        | (out["road_surface_conditions"] == "unknown (self reported)")
    ).astype(int)

    return out


def prep_matrix(tr_df, va_df, num_cols, cat_cols):
    X_tr = tr_df[num_cols + cat_cols].copy()
    X_va = va_df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype("category")
        X_va[c] = pd.Categorical(X_va[c], categories=X_tr[c].cat.categories)
    return X_tr, X_va


def run_lgbm(name, X_tr, y_tr, X_va, y_va, params):
    t0 = time.time()
    model = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
        **params,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[early_stopping(stopping_rounds=40, verbose=False)],
    )
    probs = model.predict_proba(X_va)
    preds = np.argmax(probs, axis=1)
    auc = roc_auc_score(y_va, probs, multi_class="ovr", average="macro")
    macro_f1 = f1_score(y_va, preds, average="macro", labels=[0, 1, 2])
    acc = (preds == y_va).mean()
    rec = recall_score(y_va, preds, average=None, labels=[0, 1, 2])
    elapsed = time.time() - t0
    return model, {
        "Experiment": name,
        "Features": X_tr.shape[1],
        "BestIter": model.best_iteration_,
        "AUC (OvR)": round(auc, 4),
        "Macro F1": round(macro_f1, 4),
        "Accuracy": round(acc, 4),
        "Rec:Sl": round(rec[0], 3),
        "Rec:Se": round(rec[1], 3),
        "Rec:Fa": round(rec[2], 3),
        "Time(s)": round(elapsed, 1),
    }


def main():
    df_all = pd.read_csv(DATA_PATH, low_memory=False)
    df_dev = df_all[df_all["year"] <= 2024].copy()
    del df_all

    train_df = df_dev[df_dev["year"] <= 2023].reset_index(drop=True)
    val_df = df_dev[df_dev["year"] == 2024].reset_index(drop=True)

    hd = ProbabilisticHotDeckImputer(HOT_DECK_SPECS, seed=42).fit(train_df)
    train_df = hd.transform(train_df)
    val_df = hd.transform(val_df)

    tr_fe = engineer_features(train_df)
    va_fe = engineer_features(val_df)

    y_tr = tr_fe["collision_severity"].map(CLASS_TO_IDX).values
    y_va = va_fe["collision_severity"].map(CLASS_TO_IDX).values

    results = []

    # A. Base LightGBM (for clean apples-to-apples comparison)
    X_tr_base, X_va_base = prep_matrix(tr_fe, va_fe, BASE_NUM, BASE_CAT)
    _, r = run_lgbm("A. Base LightGBM", X_tr_base, y_tr, X_va_base, y_va, {
        "n_estimators": 800, "learning_rate": 0.05, "num_leaves": 31,
        "colsample_bytree": 0.8, "subsample": 0.8,
    })
    results.append(r)

    # B. + Feature Engineering (same hyperparams)
    all_num = BASE_NUM + ENG_NUM
    all_cat = BASE_CAT + ENG_CAT
    X_tr_fe, X_va_fe = prep_matrix(tr_fe, va_fe, all_num, all_cat)
    _, r = run_lgbm("B. + Feature Eng", X_tr_fe, y_tr, X_va_fe, y_va, {
        "n_estimators": 800, "learning_rate": 0.05, "num_leaves": 31,
        "colsample_bytree": 0.8, "subsample": 0.8,
    })
    results.append(r)

    # C. + Tuned LightGBM configs on engineered features
    configs = [
        ("C1. Tuned (lr=0.03, leaves=63, reg)", {
            "n_estimators": 1200, "learning_rate": 0.03, "num_leaves": 63,
            "min_child_samples": 120, "colsample_bytree": 0.7, "subsample": 0.8,
            "subsample_freq": 1, "reg_alpha": 1.0, "reg_lambda": 5.0,
        }),
        ("C2. Tuned (lr=0.03, leaves=31, reg)", {
            "n_estimators": 1200, "learning_rate": 0.03, "num_leaves": 31,
            "min_child_samples": 150, "colsample_bytree": 0.65, "subsample": 0.8,
            "subsample_freq": 1, "reg_alpha": 2.0, "reg_lambda": 10.0,
        }),
        ("C3. Tuned (lr=0.02, leaves=95, reg)", {
            "n_estimators": 1500, "learning_rate": 0.02, "num_leaves": 95,
            "min_child_samples": 200, "colsample_bytree": 0.6, "subsample": 0.8,
            "subsample_freq": 1, "reg_alpha": 3.0, "reg_lambda": 15.0,
        }),
    ]
    best_model = None
    best_auc = -1
    best_cols = None
    for name, params in configs:
        m, r = run_lgbm(name, X_tr_fe, y_tr, X_va_fe, y_va, params)
        results.append(r)
        if r["AUC (OvR)"] > best_auc:
            best_auc = r["AUC (OvR)"]
            best_model = m
            best_cols = X_tr_fe.columns

    # D. Ablation: Add local_authority_ons_district (370 councils) to see value of location ID
    X_tr_loc, X_va_loc = prep_matrix(tr_fe, va_fe, all_num, all_cat + ["local_authority_ons_district"])
    _, r = run_lgbm("D. + District ID (ablation)", X_tr_loc, y_tr, X_va_loc, y_va, {
        "n_estimators": 1200, "learning_rate": 0.03, "num_leaves": 63,
        "min_child_samples": 150, "colsample_bytree": 0.65, "subsample": 0.8,
        "subsample_freq": 1, "reg_alpha": 2.0, "reg_lambda": 10.0,
    })
    results.append(r)

    res_df = pd.DataFrame(results)
    print("=" * 102)
    print("FEATURE ENGINEERING + LIGHTGBM TUNING (TRAIN: 2021-2023 | VAL: 2024 | 2025 UNTOUCHED)")
    print("=" * 102)
    print(res_df.to_string(index=False))

    imp = pd.Series(best_model.feature_importances_, index=best_cols).sort_values(ascending=False)
    print("\n=== Top 15 Feature Importances (Best Tuned C Model) ===")
    for k, v in imp.head(15).items():
        print(f"  {k:26s}: {int(v):,}")


if __name__ == "__main__":
    main()
