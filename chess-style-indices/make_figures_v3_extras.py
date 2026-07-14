#!/usr/bin/env python3
"""
make_figures_v3_extras.py — Improved Fig 3 + New Fig 5
=======================================================

Fig 3 (revised): Within-player Elo-quartile style trajectory.
    For each of 200 players, split their games into 4 Elo quartiles
    (Q1 = their lowest-Elo games, Q4 = highest). Compute mean F, S, T
    within each quartile. Average across all players. Plot the
    population-level trajectory with error bars (SE across 200 players).
    This is a within-player fixed-effects version of the cross-sectional
    result — far more convincing than 4 cherry-picked examples.

Fig 5 (new): Style shift under time pressure.
    Compute mean F, S, T within each relative time-pressure bucket,
    stratified by Elo band. If F rises under pressure, players resort
    to more tactical forcing when the clock is low — that's a
    measurable style tilt.

Usage:
    python make_figures_v3_extras.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

# ── Config ───────────────────────────────────────────────────────────────────

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.environ.get("CHESS_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(BASE_DIR, "data_processed/features_v2.csv")
PROFILES_CSV = os.path.join(BASE_DIR, "data_processed/player_profiles.csv")
FIGS_DIR = os.path.join(BASE_DIR, "figs")

DPI = 180

ELO_BAND_ORDER = ["<1200", "1200–1400", "1400–1600", "1600–1800", "1800–2000", "2000+"]
ELO_COLORS = {
    "<1200":     "#e74c3c",
    "1200–1400": "#e67e22",
    "1400–1600": "#f1c40f",
    "1600–1800": "#2ecc71",
    "1800–2000": "#3498db",
    "2000+":     "#9b59b6",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
})


# ── Helpers ──────────────────────────────────────────────────────────────────

def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def assign_elo_band(elo):
    if pd.isna(elo): return "unknown"
    if elo < 1200: return "<1200"
    if elo < 1400: return "1200–1400"
    if elo < 1600: return "1400–1600"
    if elo < 1800: return "1600–1800"
    if elo < 2000: return "1800–2000"
    return "2000+"


def parse_base_seconds(tc):
    if pd.isna(tc): return np.nan
    s = str(tc).strip()
    if "+" not in s: return np.nan
    try:
        base = float(s.split("+", 1)[0])
        return base if base > 0 else np.nan
    except ValueError:
        return np.nan


def load_data():
    feats = pd.read_csv(FEATURES_CSV)
    profs = pd.read_csv(PROFILES_CSV)
    return feats, profs


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 (revised): Within-player Elo-quartile style trajectory
# ══════════════════════════════════════════════════════════════════════════════

def fig3_within_player_quartiles(feats):
    """
    For each player, split games into 4 Elo quartiles (within THEIR OWN
    Elo range). Compute mean F, S, T in each quartile. Then average
    across all 200 players to get a population-level within-player
    trajectory.

    This controls for between-player differences (a fixed-effects
    analog) and tests whether the cross-sectional F-vs-Elo pattern
    also holds within individual improvement trajectories.
    """
    print("  Computing within-player Elo quartiles...")

    feats = feats.copy()
    feats["player_elo"] = safe_numeric(feats["player_elo"])
    feats["F_rate"] = safe_numeric(feats["F_rate"])
    feats["S_avg"] = safe_numeric(feats["S_avg"])

    # Use T_stable if available, else T
    if "T_stable" in feats.columns:
        feats["T_use"] = safe_numeric(feats["T_stable"])
        # Fill missing stable with inclusive T
        if "T" in feats.columns:
            feats["T_use"] = feats["T_use"].fillna(safe_numeric(feats["T"]))
    elif "T" in feats.columns:
        feats["T_use"] = safe_numeric(feats["T"])
    else:
        feats["T_use"] = np.nan

    # Assign within-player Elo quartile using a loop (avoids groupby-apply index bugs)
    feats["elo_quartile"] = pd.Series([np.nan] * len(feats), dtype="object")

    quartile_labels = ["Q1\n(lowest)", "Q2", "Q3", "Q4\n(highest)"]

    for player, idx in feats.groupby("sampled_player").groups.items():
        elo = feats.loc[idx, "player_elo"].dropna()
        if len(elo) < 20:
            continue
        try:
            labels = pd.qcut(
                feats.loc[idx, "player_elo"], q=4, labels=quartile_labels
            ).astype(str)
            feats.loc[labels.index, "elo_quartile"] = labels.values
        except ValueError:
            continue

    feats = feats.dropna(subset=["elo_quartile"])

    quartile_order = quartile_labels

    # Compute per-player, per-quartile means
    player_q = feats.groupby(["sampled_player", "elo_quartile"]).agg(
        mean_F=("F_rate", "mean"),
        mean_S=("S_avg", "mean"),
        mean_T=("T_use", "mean"),
        mean_elo=("player_elo", "mean"),
        n_games=("F_rate", "count"),
    ).reset_index()

    # Now compute population-level means and SEs across players for each quartile
    metrics = [
        ("mean_F", "Forcing Rate (F)", "#e74c3c"),
        ("mean_S", "Space Pressure (S)", "#3498db"),
        ("mean_T", "Tightness (T)", "#9b59b6"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    summary_rows = []

    for ax, (col, label, color) in zip(axes, metrics):
        means = []
        ses = []
        ns = []
        elo_means = []

        for q in quartile_order:
            qdata = player_q[player_q["elo_quartile"] == q][col].dropna()
            elo_data = player_q[player_q["elo_quartile"] == q]["mean_elo"].dropna()
            m = qdata.mean()
            se = qdata.std(ddof=1) / np.sqrt(len(qdata)) if len(qdata) >= 2 else np.nan
            means.append(m)
            ses.append(se)
            ns.append(len(qdata))
            elo_means.append(elo_data.mean())

            summary_rows.append({
                "metric": col, "quartile": q.replace("\n", " "),
                "mean": round(m, 6), "se": round(se, 6) if pd.notna(se) else np.nan,
                "n_players": len(qdata), "mean_elo_in_quartile": round(elo_data.mean(), 1),
            })

        x = np.arange(len(quartile_order))
        ax.errorbar(x, means, yerr=[1.96 * s if pd.notna(s) else 0 for s in ses],
                    marker="o", markersize=8, linewidth=2.5, capsize=5,
                    color=color, capthick=1.5)

        # Annotate with mean Elo at each quartile
        for i, (xi, yi, elo_m) in enumerate(zip(x, means, elo_means)):
            ax.text(xi, yi + (max(means) - min(means)) * 0.08,
                    f"Elo ≈ {elo_m:.0f}", ha="center", va="bottom",
                    fontsize=8, color="0.4")

        ax.set_xticks(x)
        ax.set_xticklabels(quartile_order)
        ax.set_xlabel("Within-player Elo quartile")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(alpha=0.25)

        # Add trend test: paired t-test Q1 vs Q4
        q1_vals = player_q[player_q["elo_quartile"] == quartile_order[0]][col].dropna()
        q4_vals = player_q[player_q["elo_quartile"] == quartile_order[3]][col].dropna()

        # Align by player for paired test
        q1_df = player_q[player_q["elo_quartile"] == quartile_order[0]][["sampled_player", col]].set_index("sampled_player")
        q4_df = player_q[player_q["elo_quartile"] == quartile_order[3]][["sampled_player", col]].set_index("sampled_player")
        paired = q1_df.join(q4_df, lsuffix="_q1", rsuffix="_q4").dropna()

        if len(paired) >= 10:
            t_stat, p_val = stats.ttest_rel(paired.iloc[:, 0], paired.iloc[:, 1])
            delta = paired.iloc[:, 1].mean() - paired.iloc[:, 0].mean()
            p_str = f"<1e-4" if p_val < 1e-4 else f"{p_val:.4f}"
            ann = f"Q4−Q1 Δ = {delta:+.4f}\npaired t = {t_stat:.2f}\np = {p_str}\nn = {len(paired)} players"
            ax.text(0.97, 0.03, ann, transform=ax.transAxes, va="bottom", ha="right",
                    fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                            alpha=0.85, edgecolor="0.8"))

    fig.suptitle("Figure 3 — Within-Player Style Change Across Elo Quartiles\n"
                 "(population-level, n = 200 players, 95% CI)",
                 fontsize=14, y=1.04)
    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig3_within_player_quartiles.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")

    # Save summary table
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(FIGS_DIR, "fig3_quartile_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  Saved {summary_path}")

    return summary_df


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 (new): Style shift under time pressure
# ══════════════════════════════════════════════════════════════════════════════

def fig5_style_under_pressure(feats):
    """
    Compute mean F, S, T within each relative time-pressure bucket,
    stratified by Elo band. If F rises under pressure, players resort
    to tactical forcing when the clock is low — measurable style tilt.

    Three panels: F vs pressure, S vs pressure, T vs pressure.
    Each panel has one line per Elo band.
    """
    print("  Computing style metrics under time pressure...")

    df = feats.copy()
    df["player_elo"] = safe_numeric(df["player_elo"])
    df["F_rate"] = safe_numeric(df["F_rate"])
    df["S_avg"] = safe_numeric(df["S_avg"])
    df["min_clock_remaining"] = safe_numeric(df["min_clock_remaining"])
    df["base_seconds"] = df["time_control"].apply(parse_base_seconds)

    if "T_stable" in df.columns:
        df["T_use"] = safe_numeric(df["T_stable"])
        if "T" in df.columns:
            df["T_use"] = df["T_use"].fillna(safe_numeric(df["T"]))
    elif "T" in df.columns:
        df["T_use"] = safe_numeric(df["T"])
    else:
        df["T_use"] = np.nan

    df = df.dropna(subset=["player_elo", "F_rate", "S_avg", "min_clock_remaining", "base_seconds"])
    df = df[df["base_seconds"] > 0].copy()

    df["min_clock_ratio"] = df["min_clock_remaining"] / df["base_seconds"]
    df["elo_band"] = df["player_elo"].apply(assign_elo_band)

    def bucket_ratio(r):
        if pd.isna(r): return np.nan
        if r < 0.05: return "<5%"
        if r < 0.10: return "5–10%"
        if r < 0.20: return "10–20%"
        return ">20%"

    df["tp_bucket"] = df["min_clock_ratio"].apply(bucket_ratio)
    df = df.dropna(subset=["tp_bucket"])

    bucket_order = ["<5%", "5–10%", "10–20%", ">20%"]
    min_n = 30

    metrics = [
        ("F_rate", "Forcing Rate (F)", "Do players force more tactics\nunder time pressure?"),
        ("S_avg", "Space Pressure (S)", "Does positional control\ncollapse under pressure?"),
        ("T_use", "Tightness (T)", "Do opening choices narrow\nunder pressure?"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    summary_rows = []

    for ax, (col, ylabel, question) in zip(axes, metrics):
        for band_idx, band in enumerate(ELO_BAND_ORDER):
            band_df = df[df["elo_band"] == band]

            means = []
            ses = []
            valid_buckets = []
            ns = []

            for bucket in bucket_order:
                sub = band_df[band_df["tp_bucket"] == bucket][col].dropna()
                if len(sub) < min_n:
                    means.append(np.nan)
                    ses.append(np.nan)
                    valid_buckets.append(bucket)
                    ns.append(len(sub))
                    continue

                m = sub.mean()
                se = sub.std(ddof=1) / np.sqrt(len(sub))
                means.append(m)
                ses.append(se)
                valid_buckets.append(bucket)
                ns.append(len(sub))

                summary_rows.append({
                    "metric": col, "elo_band": band, "tp_bucket": bucket,
                    "mean": round(m, 6), "se": round(se, 6),
                    "ci95": round(1.96 * se, 6), "n_games": len(sub),
                })

            # Plot
            x_pos = [bucket_order.index(b) for b in valid_buckets]
            offset = (band_idx - 2.5) * 0.06

            valid_mask = [not np.isnan(m) for m in means]
            plot_x = [x + offset for x, v in zip(x_pos, valid_mask) if v]
            plot_y = [m for m, v in zip(means, valid_mask) if v]
            plot_err = [1.96 * s if pd.notna(s) else 0 for s, v in zip(ses, valid_mask) if v]

            if plot_y:
                ax.errorbar(plot_x, plot_y, yerr=plot_err, marker="o",
                            linewidth=2.0, markersize=5, capsize=3,
                            color=ELO_COLORS[band], label=band, alpha=0.95)

        ax.set_xticks(range(len(bucket_order)))
        ax.set_xticklabels(bucket_order)
        ax.set_xlabel("Min clock remaining (% of starting time)")
        ax.set_ylabel(ylabel)
        ax.set_title(question, fontsize=11)
        ax.grid(axis="y", alpha=0.25)

    # Single legend on rightmost panel
    axes[2].legend(title="Elo band", loc="best", framealpha=0.9, fontsize=8)

    fig.suptitle("Figure 5 — Style Shift Under Time Pressure by Elo Band",
                 fontsize=14, y=1.03)
    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig5_style_under_pressure.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(FIGS_DIR, "fig5_style_pressure_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  Saved {summary_path}")

    # Print headline stats
    print("\n  Headline: F_rate by time pressure (all Elo bands pooled):")
    for bucket in bucket_order:
        sub = df[df["tp_bucket"] == bucket]["F_rate"].dropna()
        if len(sub) >= 30:
            print(f"    {bucket:>6}: mean F = {sub.mean():.4f} (n = {len(sub):,})")

    print("\n  Headline: S_avg by time pressure (all Elo bands pooled):")
    for bucket in bucket_order:
        sub = df[df["tp_bucket"] == bucket]["S_avg"].dropna()
        if len(sub) >= 30:
            print(f"    {bucket:>6}: mean S = {sub.mean():.4f} (n = {len(sub):,})")

    return summary_df


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("make_figures_v3_extras.py — Improved Fig 3 + New Fig 5")
    print("=" * 72)

    os.makedirs(FIGS_DIR, exist_ok=True)
    feats, profs = load_data()

    print(f"\nLoaded:")
    print(f"  Features: {len(feats):,} rows | {feats['sampled_player'].nunique():,} players")
    print(f"  Profiles: {len(profs):,} rows")

    print("\n── Figure 3 (revised): Within-player Elo-quartile trajectory ──")
    q_summary = fig3_within_player_quartiles(feats)

    print("\n── Figure 5 (new): Style shift under time pressure ──")
    tp_summary = fig5_style_under_pressure(feats)

    print(f"\nAll figures saved to {FIGS_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()