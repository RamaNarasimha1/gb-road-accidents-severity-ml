"""
Step 5: Final Model — Crash Risk Ranking / Triage Evaluation on Untouched 2025 Holdout
- Tunes class probability multipliers strictly on 2024 (from 2021-2023 model)
- Refits winning Tuned LightGBM on ALL 2021-2024 (412,276 rows)
- Evaluates ONCE on completely untouched 2025 (101,525 rows)
- Computes:
    * Per-class ROC-AUC (OvR) and Macro AUC
    * Raw argmax vs multiplier-tuned Macro F1 & recall
    * Risk Ranking / Triage Top-K Capture & Lift table (Fatal and KSI)
- Saves charts to outputs/final/
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from lightgbm import LGBMClassifier

DATA_PATH = Path("gb_road_accidents_2021_2025.csv")
OUT_DIR = Path("outputs/final")
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
]

NUM_COLS = [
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

BEST_PARAMS = dict(
    objective="multiclass",
    num_class=3,
    n_estimators=180,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=150,
    colsample_bytree=0.65,
    subsample=0.8,
    subsample_freq=1,
    reg_alpha=2.0,
    reg_lambda=10.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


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
    wd_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    out["hour_of_week"] = out["weekday"].map(wd_map) * 24 + out["hour"]
    out["is_night"] = out["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    out["is_rush_hour"] = out["hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)
    out["is_dark_unlit"] = out["light_conditions"].isin(["Darkness - no lighting", "Darkness - lights unlit"]).astype(int)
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


def prep_matrix(tr_df, te_df):
    X_tr = tr_df[NUM_COLS + CAT_COLS].copy()
    X_te = te_df[NUM_COLS + CAT_COLS].copy()
    for c in CAT_COLS:
        X_tr[c] = X_tr[c].astype("category")
        X_te[c] = pd.Categorical(X_te[c], categories=X_tr[c].cat.categories)
    return X_tr, X_te


def tune_multipliers(y_val, probs_val):
    """Grid-search simple class multipliers [1.0, m_se, m_fa] strictly on 2024 val."""
    best_f1 = -1.0
    best_m = (1.0, 1.0, 1.0)
    for m_se in np.arange(1.2, 3.1, 0.2):
        for m_fa in np.arange(4.0, 20.1, 2.0):
            scaled = probs_val * np.array([1.0, m_se, m_fa])
            preds = np.argmax(scaled, axis=1)
            f1 = f1_score(y_val, preds, average="macro", labels=[0, 1, 2])
            if f1 > best_f1:
                best_f1 = f1
                best_m = (1.0, round(float(m_se), 2), round(float(m_fa), 2))
    return best_m, best_f1


def top_k_table(y_binary, scores, ks=(0.05, 0.10, 0.20, 0.30, 0.50)):
    order = np.argsort(-scores)
    y_sorted = y_binary[order]
    total_pos = y_sorted.sum()
    n = len(y_sorted)
    rows = []
    for k in ks:
        cutoff = int(round(k * n))
        captured = int(y_sorted[:cutoff].sum())
        capture_rate = captured / total_pos
        lift = capture_rate / k
        precision = captured / cutoff
        rows.append({
            "Top K%": f"{int(k * 100)}%",
            "Collisions": f"{cutoff:,}",
            "Captured": f"{captured:,} / {int(total_pos):,}",
            "Capture%": f"{100 * capture_rate:.1f}%",
            "Lift": f"{lift:.2f}x",
            "Precision": f"{100 * precision:.2f}%",
        })
    return pd.DataFrame(rows)


def main():
    df_all = pd.read_csv(DATA_PATH, low_memory=False)
    df_dev = df_all[df_all["year"] <= 2024].copy()
    df_test_2025 = df_all[df_all["year"] == 2025].reset_index(drop=True)
    del df_all

    # --- Phase A: Tune class multipliers strictly on 2021-2023 -> 2024 ---
    tr_sub = df_dev[df_dev["year"] <= 2023].reset_index(drop=True)
    va_sub = df_dev[df_dev["year"] == 2024].reset_index(drop=True)
    hd_sub = ProbabilisticHotDeckImputer(HOT_DECK_SPECS, seed=42).fit(tr_sub)
    tr_sub = engineer_features(hd_sub.transform(tr_sub))
    va_sub = engineer_features(hd_sub.transform(va_sub))
    X_tr_sub, X_va_sub = prep_matrix(tr_sub, va_sub)
    y_tr_sub = tr_sub["collision_severity"].map(CLASS_TO_IDX).values
    y_va_sub = va_sub["collision_severity"].map(CLASS_TO_IDX).values

    m_sub = LGBMClassifier(**BEST_PARAMS)
    m_sub.fit(X_tr_sub, y_tr_sub)
    probs_va = m_sub.predict_proba(X_va_sub)
    best_m, val_macro_f1 = tune_multipliers(y_va_sub, probs_va)
    print(f"Tuned multipliers on 2024 val ONLY: {best_m} (2024 Macro F1 = {val_macro_f1:.4f})")

    # --- Phase B: Refit on ALL 2021-2024 -> evaluate ONCE on untouched 2025 ---
    df_train = df_dev.reset_index(drop=True)
    hd_final = ProbabilisticHotDeckImputer(HOT_DECK_SPECS, seed=42).fit(df_train)
    df_train_fe = engineer_features(hd_final.transform(df_train))
    df_test_fe = engineer_features(hd_final.transform(df_test_2025))
    X_train, X_test = prep_matrix(df_train_fe, df_test_fe)
    y_train = df_train_fe["collision_severity"].map(CLASS_TO_IDX).values
    y_test = df_test_fe["collision_severity"].map(CLASS_TO_IDX).values

    model = LGBMClassifier(**BEST_PARAMS)
    model.fit(X_train, y_train)
    probs_2025 = model.predict_proba(X_test)

    # Per-class ROC-AUC
    aucs = {}
    for i, c in enumerate(CLASSES):
        aucs[c] = roc_auc_score((y_test == i).astype(int), probs_2025[:, i])
    macro_auc = roc_auc_score(y_test, probs_2025, multi_class="ovr", average="macro")
    ksi_true = (y_test >= 1).astype(int)
    ksi_score = probs_2025[:, 1] + probs_2025[:, 2]
    ksi_auc = roc_auc_score(ksi_true, ksi_score)

    print("\n" + "=" * 78)
    print("FINAL UNTOUCHED 2025 HOLDOUT RESULTS (101,525 collisions)")
    print("=" * 78)
    print(f"  Macro ROC-AUC (OvR) : {macro_auc:.4f}")
    print(f"  Fatal ROC-AUC       : {aucs['Fatal']:.4f}")
    print(f"  Serious ROC-AUC     : {aucs['Serious']:.4f}")
    print(f"  Slight ROC-AUC      : {aucs['Slight']:.4f}")
    print(f"  KSI (F+Se) ROC-AUC  : {ksi_auc:.4f}")

    # Apply multipliers tuned ONLY on 2024
    preds_raw = np.argmax(probs_2025, axis=1)
    preds_tuned = np.argmax(probs_2025 * np.array(best_m), axis=1)

    print(f"\n  Raw argmax   -> Acc: {(preds_raw == y_test).mean():.4f} | Macro F1: {f1_score(y_test, preds_raw, average='macro'):.4f}")
    print(f"  Tuned mults  -> Acc: {(preds_tuned == y_test).mean():.4f} | Macro F1: {f1_score(y_test, preds_tuned, average='macro'):.4f}")
    print("\nClassification Report (Tuned Multipliers on 2025):")
    print(classification_report(y_test, preds_tuned, target_names=CLASSES, digits=3, zero_division=0))

    # Risk-ranking Top-K capture tables
    fatal_true = (y_test == 2).astype(int)
    fatal_score = probs_2025[:, 2]

    print("=== RISK RANKING / TRIAGE: FATAL COLLISIONS (2025) ===")
    ft = top_k_table(fatal_true, fatal_score)
    print(ft.to_string(index=False))

    print("\n=== RISK RANKING / TRIAGE: KSI (FATAL + SERIOUS) (2025) ===")
    kt = top_k_table(ksi_true, ksi_score)
    print(kt.to_string(index=False))

    # --- Plot 1: Cumulative Gains / Risk Capture Curve (2025) ---
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x_pct = np.linspace(0, 100, 200)
    for label, y_bin, score, color in [
        (f"Fatal Risk Score (AUC={aucs['Fatal']:.3f})", fatal_true, fatal_score, "#d64550"),
        (f"KSI Risk Score (AUC={ksi_auc:.3f})", ksi_true, ksi_score, "#dd6b20"),
    ]:
        ord_idx = np.argsort(-score)
        cum = np.cumsum(y_bin[ord_idx]) / y_bin.sum() * 100
        xs = np.linspace(0, 100, len(cum))
        ax.plot(xs, cum, color=color, linewidth=2.2, label=label)
    ax.plot([0, 100], [0, 100], "--", color="#718096", linewidth=1.2, label="Random Baseline")
    ax.axvline(20, color="#2c5282", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.set_title("Cumulative Risk Capture on Untouched 2025 Holdout (101,525 Collisions)")
    ax.set_xlabel("% of Collisions Inspected (Highest Predicted Risk First)")
    ax.set_ylabel("% of True Severe Collisions Captured")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_risk_ranking_2025.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: Normalized Confusion Matrix (Tuned Multipliers, 2025) ---
    cm = confusion_matrix(y_test, preds_tuned, labels=[0, 1, 2])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels([f"Pred: {c}" for c in CLASSES])
    ax.set_yticklabels([f"True: {c}" for c in CLASSES])
    for i in range(3):
        for j in range(3):
            txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{cm[i, j]:,}\n({100 * cm_norm[i, j]:.1f}%)",
                    ha="center", va="center", color=txt_color, fontsize=9)
    ax.set_title(f"2025 Confusion Matrix (Tuned Multipliers {best_m})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_confusion_matrix_2025.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved final charts to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
