"""
Step 1: Exploratory Data Analysis (EDA)
Dataset: gb_road_accidents_2021_2025.csv (513,801 collisions, 2021-2025)
Saves summary charts to outputs/eda/ and prints key statistics.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = Path("gb_road_accidents_2021_2025.csv")
OUT_DIR = Path("outputs/eda")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df_all = pd.read_csv(DATA_PATH, low_memory=False)
    # Strictly restrict all EDA to the 2021-2024 training period (2025 is holdout test)
    df = df_all[df_all["year"] <= 2024].copy()
    print(f"Loaded {DATA_PATH} -> full: {df_all.shape}, EDA (2021-2024 train only): {df.shape}")

    # Derived helper columns for EDA only
    df["country"] = df["local_authority_ons_district"].str[0].map(
        {"E": "England", "S": "Scotland", "W": "Wales"}
    )
    df["is_ksi"] = df["collision_severity"].isin(["Fatal", "Serious"]).astype(int)

    # 1. Target distribution
    target_order = ["Slight", "Serious", "Fatal"]
    vc = df["collision_severity"].value_counts().reindex(target_order)
    print("\n=== Target Distribution (collision_severity) ===")
    for k, v in vc.items():
        print(f"  {k:8s}: {v:>7,} ({100 * v / len(df):.2f}%)")

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#4c9f70", "#f2a65a", "#d64550"]
    bars = ax.bar(vc.index, vc.values, color=colors)
    for bar, val in zip(bars, vc.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 5000,
            f"{val:,}\n({100 * val / len(df):.1f}%)",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_title("Collision Severity Distribution (2021–2024 Train Only)")
    ax.set_ylabel("Number of Collisions")
    ax.set_ylim(0, vc.max() * 1.18)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Yearly severity trend vs injury-based reporting share
    yr_sev = pd.crosstab(df["year"], df["collision_severity"], normalize="index") * 100
    yr_inj = (df["collision_injury_based"] == "Based on Injury code reporting").groupby(df["year"]).mean() * 100

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(yr_sev.index, yr_sev["Serious"], marker="o", color="#f2a65a", label="Serious %")
    ax1.plot(yr_sev.index, yr_sev["Fatal"], marker="s", color="#d64550", label="Fatal %")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Severity Share (%)")
    ax1.set_xticks(yr_sev.index)
    ax1.set_ylim(0, 30)

    ax2 = ax1.twinx()
    ax2.plot(yr_inj.index, yr_inj.values, marker="^", linestyle="--", color="#2c5282", label="Injury-based reporting %")
    ax2.set_ylabel("Injury-Based Reporting (%)")
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)
    ax1.set_title("Yearly Serious/Fatal Share vs Injury-Based Reporting (2021–2024 Train)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_yearly_shift.png", dpi=150)
    plt.close(fig)

    # 3. Missing values & self-reported share
    print("\n=== Missing Values (non-zero only) ===")
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    for col, n in miss.items():
        print(f"  {col:28s}: {n:>7,} ({100 * n / len(df):.3f}%)")

    # 4. Severity rates (KSI% and Fatal%) across key features
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    # Speed limit
    sp = df.groupby("speed_limit")["is_ksi"].mean() * 100
    sp_f = (df["collision_severity"] == "Fatal").groupby(df["speed_limit"]).mean() * 100
    axes[0, 0].bar(sp.index.astype(int).astype(str), sp.values, color="#3182ce")
    axes[0, 0].set_title("KSI % by Speed Limit (mph)")
    axes[0, 0].set_ylabel("KSI % (Fatal + Serious)")
    for i, (k, v) in enumerate(zip(sp.values, sp_f.values)):
        axes[0, 0].text(i, k + 0.6, f"{k:.1f}%\n(F:{v:.1f}%)", ha="center", fontsize=8)
    axes[0, 0].set_ylim(0, 42)

    # Light conditions
    lc = df.groupby("light_conditions")["is_ksi"].mean().sort_values() * 100
    axes[0, 1].barh(lc.index, lc.values, color="#805ad5")
    axes[0, 1].set_title("KSI % by Light Conditions")
    axes[0, 1].set_xlabel("KSI %")
    for i, v in enumerate(lc.values):
        axes[0, 1].text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=8)
    axes[0, 1].set_xlim(0, 42)

    # Hour of day
    hr_ksi = df.groupby("hour")["is_ksi"].mean() * 100
    hr_cnt = df.groupby("hour").size()
    ax_h = axes[1, 0]
    ax_h.plot(hr_ksi.index, hr_ksi.values, marker="o", color="#d64550", label="KSI %")
    ax_h.set_title("KSI % and Volume by Hour of Day")
    ax_h.set_xlabel("Hour (0–23)")
    ax_h.set_ylabel("KSI %", color="#d64550")
    ax_h.set_xticks(range(0, 24, 2))
    ax_h2 = ax_h.twinx()
    ax_h2.bar(hr_cnt.index, hr_cnt.values, alpha=0.22, color="#718096", label="Collisions")
    ax_h2.set_ylabel("Collisions", color="#4a5568")

    # Vehicle type presence
    vcols = [
        ("vehicles_motorcycle", "Motorcycle"),
        ("vehicles_other", "Other"),
        ("vehicles_hgv", "HGV (>3.5t)"),
        ("vehicles_pedal_cycle", "Pedal cycle"),
        ("vehicles_bus_coach", "Bus/Coach"),
        ("vehicles_van_lgv", "Van/LGV"),
        ("vehicles_car", "Car"),
        ("vehicles_taxi", "Taxi"),
    ]
    v_labels, v_ksi, v_fat = [], [], []
    for col, label in vcols:
        sub = df[df[col] > 0]
        v_labels.append(label)
        v_ksi.append(sub["is_ksi"].mean() * 100)
        v_fat.append((sub["collision_severity"] == "Fatal").mean() * 100)
    y_pos = np.arange(len(v_labels))
    axes[1, 1].barh(y_pos, v_ksi[::-1], color="#dd6b20")
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(v_labels[::-1])
    axes[1, 1].set_title("KSI % When Vehicle Type Involved (>0)")
    axes[1, 1].set_xlabel("KSI %")
    for i, (k, f) in enumerate(zip(v_ksi[::-1], v_fat[::-1])):
        axes[1, 1].text(k + 0.4, i, f"{k:.1f}% (F:{f:.1f}%)", va="center", fontsize=8)
    axes[1, 1].set_xlim(0, 46)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_key_severity_drivers.png", dpi=150)
    plt.close(fig)

    # 5. Correlation check on numeric pre-collision features
    num_cols = [
        "speed_limit", "hour", "month", "number_of_vehicles",
        "vehicles_car", "vehicles_motorcycle", "vehicles_pedal_cycle",
        "vehicles_van_lgv", "vehicles_hgv", "vehicles_bus_coach",
        "vehicles_taxi", "vehicles_other", "is_ksi",
    ]
    corr = df[num_cols].corr()["is_ksi"].drop("is_ksi").sort_values(ascending=False)
    print("\n=== Linear Correlation with KSI (Fatal or Serious) ===")
    for k, v in corr.items():
        print(f"  {k:24s}: {v:+.4f}")

    print(f"\nSaved 3 EDA charts to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
