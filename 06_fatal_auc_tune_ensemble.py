"""
Step 6: Dedicated Binary Fatal Risk Model — Tuning + Ensembling
Target: is_fatal = (collision_severity == 'Fatal')   [~1.48% positive rate]
Metric: ROC-AUC (Fatal) + PR-AUC + Top-K Fatal Capture / Lift

Discipline:
  - All tuning, feature checks, and ensemble weights are chosen strictly on
    2021-2023 (train) -> 2024 (validation).
  - Final ensemble is refit on ALL 2021-2024 and evaluated ONCE on 2025.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

DATA_PATH = Path("gb_road_accidents_2021_2025.csv")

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

CAT_COLS = [
    "country",
    "local_authority_ons_district",
    "weekday",
    "speed_limit_cat",
    "road_type",
    "junction_detail",
    "junction_control",
    "weather_conditions",
    "light_conditions",
    "road_surface_conditions",
    "urban_or_rural_area",
    "road_x_speed",
    "rural_x_speed",
    "urban_x_light",
    "junction_x_control",
    "surface_x_weather",
    "vehicle_combo",
]

NUM_COLS_NO_GEO = [
    "speed_limit",
    "number_of_vehicles",
    "hour",
    "month",
    "hour_of_week",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_night",
    "is_late_night",
    "is_rush_hour",
    "is_dark_unlit",
    "is_single_vehicle",
    "is_pileup_3plus",
    "vehicles_car",
    "vehicles_taxi",
    "vehicles_motorcycle",
    "vehicles_pedal_cycle",
    "vehicles_van_lgv",
    "vehicles_hgv",
    "vehicles_bus_coach",
    "vehicles_other",
    "has_motorcycle",
    "has_pedal_cycle",
    "is_vulnerable_user",
    "has_hgv",
    "has_high_winds",
    "is_raining",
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
    out["road_x_speed"] = out["road_type"].astype(str) + "_" + out["speed_limit_cat"]
    out["rural_x_speed"] = out["urban_or_rural_area"].astype(str) + "_" + out["speed_limit_cat"]
    out["urban_x_light"] = out["urban_or_rural_area"].astype(str) + "_" + out["light_conditions"].astype(str)
    out["junction_x_control"] = out["junction_detail"].astype(str) + "_" + out["junction_control"].astype(str)
    out["surface_x_weather"] = out["road_surface_conditions"].astype(str) + "_" + out["weather_conditions"].astype(str)

    # Compact vehicle-mix signature (e.g. car+moto, single_car, hgv+car)
    out["vehicle_combo"] = (
        (out["vehicles_car"] > 0).astype(int).astype(str)
        + (out["vehicles_motorcycle"] > 0).astype(int).astype(str)
        + (out["vehicles_pedal_cycle"] > 0).astype(int).astype(str)
        + (out["vehicles_hgv"] > 0).astype(int).astype(str)
        + (out["vehicles_van_lgv"] > 0).astype(int).astype(str)
        + (out["vehicles_bus_coach"] > 0).astype(int).astype(str)
        + (out["is_single_vehicle"]).astype(str)
    )

    wd_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    out["hour_of_week"] = out["weekday"].map(wd_map) * 24 + out["hour"]
    out["is_night"] = out["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    out["is_late_night"] = out["hour"].isin([0, 1, 2, 3, 4]).astype(int)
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

    # Geo coordinates (only used in optional geo ablation)
    out["lat_filled"] = out["latitude"].fillna(out["latitude"].median())
    out["lon_filled"] = out["longitude"].fillna(out["longitude"].median())
    return out


def prep_cat(tr_df, te_df, num_cols, cat_cols):
    X_tr = tr_df[num_cols + cat_cols].copy()
    X_te = te_df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype("category")
        X_te[c] = pd.Categorical(X_te[c], categories=X_tr[c].cat.categories)
    return X_tr, X_te


def optimize_weights(y_val, preds_list):
    n = len(preds_list)
    M = np.column_stack(preds_list)

    def neg_auc(w):
        w = np.maximum(w, 0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        return -roc_auc_score(y_val, M @ w)

    best_w = np.ones(n) / n
    best_auc = -neg_auc(best_w)
    rng = np.random.default_rng(42)
    for _ in range(300):
        w = rng.dirichlet(np.ones(n))
        a = -neg_auc(w)
        if a > best_auc:
            best_auc = a
            best_w = w
    return best_w, best_auc


def top_k_capture(y_true, scores, k):
    cutoff = int(round(k * len(y_true)))
    order = np.argsort(-scores)
    cap = y_true[order[:cutoff]].sum() / y_true.sum()
    return cap, cap / k


def main():
    df_all = pd.read_csv(DATA_PATH, low_memory=False)
    df_dev = df_all[df_all["year"] <= 2024].copy()
    df_test_2025 = df_all[df_all["year"] == 2025].reset_index(drop=True)
    del df_all

    # --- Phase A: Tune & compare strictly on 2021-2023 -> 2024 ---
    tr_raw = df_dev[df_dev["year"] <= 2023].reset_index(drop=True)
    va_raw = df_dev[df_dev["year"] == 2024].reset_index(drop=True)
    hd = ProbabilisticHotDeckImputer(HOT_DECK_SPECS, seed=42).fit(tr_raw)
    tr_fe = engineer_features(hd.transform(tr_raw))
    va_fe = engineer_features(hd.transform(va_raw))

    y_tr = (tr_fe["collision_severity"] == "Fatal").astype(int).values
    y_va = (va_fe["collision_severity"] == "Fatal").astype(int).values

    # Check 1: Without lat/lon (strictly matching earlier scope)
    X_tr, X_va = prep_cat(tr_fe, va_fe, NUM_COLS_NO_GEO, CAT_COLS)

    val_preds = {}
    print("=== PHASE A: BINARY FATAL MODELS ON 2024 VAL (TRAIN: 2021-2023) ===")

    # LightGBM tuned configs
    lgb_configs = {
        "LGBM_reg_31": dict(n_estimators=1500, learning_rate=0.02, num_leaves=31, min_child_samples=200,
                            colsample_bytree=0.65, subsample=0.8, subsample_freq=1, reg_alpha=2.0, reg_lambda=15.0),
        "LGBM_reg_63": dict(n_estimators=1500, learning_rate=0.02, num_leaves=63, min_child_samples=250,
                            colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_alpha=3.0, reg_lambda=20.0),
        "LGBM_shallow_15": dict(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=200,
                                colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=10.0),
    }
    best_lgb_name, best_lgb_auc, best_lgb_iter, best_lgb_params = None, -1, 300, None
    for name, params in lgb_configs.items():
        t0 = time.time()
        m = LGBMClassifier(objective="binary", random_state=42, n_jobs=-1, verbose=-1, **params)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
              callbacks=[lgb_es(60, verbose=False)])
        p = m.predict_proba(X_va)[:, 1]
        auc = roc_auc_score(y_va, p)
        pr = average_precision_score(y_va, p)
        print(f"  {name:18s} | iter={m.best_iteration_:4d} | AUC={auc:.4f} | PR-AUC={pr:.4f} | {time.time()-t0:.1f}s")
        val_preds[name] = p
        if auc > best_lgb_auc:
            best_lgb_name, best_lgb_auc, best_lgb_iter, best_lgb_params = name, auc, m.best_iteration_, params

    # XGBoost binary (tuned)
    t0 = time.time()
    xgb = XGBClassifier(
        objective="binary:logistic",
        n_estimators=1500,
        learning_rate=0.02,
        max_depth=5,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=3.0,
        reg_lambda=20.0,
        enable_categorical=True,
        tree_method="hist",
        eval_metric="auc",
        early_stopping_rounds=60,
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    p_xgb = xgb.predict_proba(X_va)[:, 1]
    print(f"  {'XGB_binary':18s} | iter={xgb.best_iteration:4d} | AUC={roc_auc_score(y_va, p_xgb):.4f} | PR-AUC={average_precision_score(y_va, p_xgb):.4f} | {time.time()-t0:.1f}s")
    val_preds["XGB_binary"] = p_xgb

    # CatBoost binary (tuned, fast)
    t0 = time.time()
    X_tr_cb = tr_fe[NUM_COLS_NO_GEO + CAT_COLS].copy()
    X_va_cb = va_fe[NUM_COLS_NO_GEO + CAT_COLS].copy()
    for c in CAT_COLS:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
    cb = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=500,
        learning_rate=0.06,
        depth=6,
        l2_leaf_reg=10,
        random_seed=42,
        early_stopping_rounds=50,
        thread_count=-1,
        verbose=0,
    )
    cb.fit(X_tr_cb, y_tr, cat_features=CAT_COLS, eval_set=(X_va_cb, y_va), verbose=False)
    p_cb = cb.predict_proba(X_va_cb)[:, 1]
    print(f"  {'CatBoost_binary':18s} | iter={cb.get_best_iteration():4d} | AUC={roc_auc_score(y_va, p_cb):.4f} | PR-AUC={average_precision_score(y_va, p_cb):.4f} | {time.time()-t0:.1f}s")
    val_preds["CatBoost_binary"] = p_cb

    # Logistic Regression binary (for linear diversity)
    t0 = time.time()
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS_NO_GEO),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT_COLS),
    ])
    lr = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(C=0.3, max_iter=500, random_state=42)),
    ])
    lr.fit(tr_fe[NUM_COLS_NO_GEO + CAT_COLS], y_tr)
    p_lr = lr.predict_proba(va_fe[NUM_COLS_NO_GEO + CAT_COLS])[:, 1]
    print(f"  {'LogReg_binary':18s} | iter=  -- | AUC={roc_auc_score(y_va, p_lr):.4f} | PR-AUC={average_precision_score(y_va, p_lr):.4f} | {time.time()-t0:.1f}s")
    val_preds["LogReg_binary"] = p_lr

    # Ensemble weights on 2024 val (no geo)
    ens_keys = [best_lgb_name, "XGB_binary", "CatBoost_binary", "LogReg_binary"]
    ens_list = [val_preds[k] for k in ens_keys]
    best_w, ens_auc = optimize_weights(y_va, ens_list)
    print(f"\n  >> ENSEMBLE (prob avg, no geo) AUC = {ens_auc:.4f}")
    print("     Weights:", {k: round(float(w), 3) for k, w in zip(ens_keys, best_w)})

    # Quick ablation: What if we add latitude + longitude to LightGBM binary?
    X_tr_g, X_va_g = prep_cat(tr_fe, va_fe, NUM_COLS_NO_GEO + ["lat_filled", "lon_filled"], CAT_COLS)
    m_geo = LGBMClassifier(objective="binary", random_state=42, n_jobs=-1, verbose=-1, **best_lgb_params)
    m_geo.fit(X_tr_g, y_tr, eval_set=[(X_va_g, y_va)], eval_metric="auc",
              callbacks=[lgb_es(60, verbose=False)])
    p_geo = m_geo.predict_proba(X_va_g)[:, 1]
    print(f"  >> ABLATION (+lat/lon to LGBM) AUC = {roc_auc_score(y_va, p_geo):.4f} (iter={m_geo.best_iteration_})")

    # --- Phase B: Refit winning ensemble on ALL 2021-2024 -> evaluate ONCE on 2025 ---
    print("\n=== PHASE B: FINAL REFIT (2021-2024) -> UNTOUCHED 2025 HOLDOUT ===")
    tr_full_raw = df_dev.reset_index(drop=True)
    hd_f = ProbabilisticHotDeckImputer(HOT_DECK_SPECS, seed=42).fit(tr_full_raw)
    tr_full = engineer_features(hd_f.transform(tr_full_raw))
    te_full = engineer_features(hd_f.transform(df_test_2025))

    y_tr_f = (tr_full["collision_severity"] == "Fatal").astype(int).values
    y_te_f = (te_full["collision_severity"] == "Fatal").astype(int).values

    Xf_tr, Xf_te = prep_cat(tr_full, te_full, NUM_COLS_NO_GEO, CAT_COLS)

    # 1. Best LGBM
    lgb_f_params = dict(best_lgb_params)
    lgb_f_params["n_estimators"] = max(best_lgb_iter, 100)
    m_lgb_f = LGBMClassifier(objective="binary", random_state=42, n_jobs=-1, verbose=-1, **lgb_f_params)
    m_lgb_f.fit(Xf_tr, y_tr_f)
    pt_lgb = m_lgb_f.predict_proba(Xf_te)[:, 1]

    # 2. XGB
    m_xgb_f = XGBClassifier(
        objective="binary:logistic",
        n_estimators=max(xgb.best_iteration, 100),
        learning_rate=0.02,
        max_depth=5,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=3.0,
        reg_lambda=20.0,
        enable_categorical=True,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    m_xgb_f.fit(Xf_tr, y_tr_f)
    pt_xgb = m_xgb_f.predict_proba(Xf_te)[:, 1]

    # 3. CatBoost
    Xf_tr_cb = tr_full[NUM_COLS_NO_GEO + CAT_COLS].copy()
    Xf_te_cb = te_full[NUM_COLS_NO_GEO + CAT_COLS].copy()
    for c in CAT_COLS:
        Xf_tr_cb[c] = Xf_tr_cb[c].astype(str)
        Xf_te_cb[c] = Xf_te_cb[c].astype(str)
    m_cb_f = CatBoostClassifier(
        loss_function="Logloss",
        iterations=max(cb.get_best_iteration(), 100),
        learning_rate=0.06,
        depth=6,
        l2_leaf_reg=10,
        random_seed=42,
        thread_count=-1,
        verbose=0,
    )
    m_cb_f.fit(Xf_tr_cb, y_tr_f, cat_features=CAT_COLS, verbose=False)
    pt_cb = m_cb_f.predict_proba(Xf_te_cb)[:, 1]

    # 4. LogReg
    m_lr_f = Pipeline([
        ("pre", ColumnTransformer([
            ("num", StandardScaler(), NUM_COLS_NO_GEO),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT_COLS),
        ])),
        ("clf", LogisticRegression(C=0.3, max_iter=500, random_state=42)),
    ])
    m_lr_f.fit(tr_full[NUM_COLS_NO_GEO + CAT_COLS], y_tr_f)
    pt_lr = m_lr_f.predict_proba(te_full[NUM_COLS_NO_GEO + CAT_COLS])[:, 1]

    # Weighted probability blend
    pt_ens = (
        best_w[0] * pt_lgb
        + best_w[1] * pt_xgb
        + best_w[2] * pt_cb
        + best_w[3] * pt_lr
    )
    # Also check rank blend
    pt_rank = (
        best_w[0] * rankdata(pt_lgb)
        + best_w[1] * rankdata(pt_xgb)
        + best_w[2] * rankdata(pt_cb)
        + best_w[3] * rankdata(pt_lr)
    ) / len(pt_lgb)

    for nm, pr_arr in [
        (f"{best_lgb_name} (2025)", pt_lgb),
        ("XGB_binary (2025)", pt_xgb),
        ("CatBoost_binary (2025)", pt_cb),
        ("LogReg_binary (2025)", pt_lr),
        ("ENSEMBLE prob (2025)", pt_ens),
        ("ENSEMBLE rank (2025)", pt_rank),
    ]:
        auc = roc_auc_score(y_te_f, pr_arr)
        ap = average_precision_score(y_te_f, pr_arr)
        c10, l10 = top_k_capture(y_te_f, pr_arr, 0.10)
        c20, l20 = top_k_capture(y_te_f, pr_arr, 0.20)
        print(f"  {nm:24s} | AUC={auc:.4f} | PR-AUC={ap:.4f} | Top10%={100*c10:.1f}% ({l10:.2f}x) | Top20%={100*c20:.1f}% ({l20:.2f}x)")


if __name__ == "__main__":
    main()
