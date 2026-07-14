#!/usr/bin/env python3
"""
make_figures_v2.py — Revised Publication Figures
==================================================
Improvements over v1 based on results analysis:

Fig 1: Panel A = Elo vs F scatter (strong result, kept).
        Panel B = Grouped bar chart of mean F and mean S by Elo band (replaces
        the null S-vs-Elo scatter; shows F decline clearly and S flatness as a
        finding in itself).

Fig 2: Panel A = T vs Elo (does opening discipline change with skill?).
        Panel B = T vs S (kept — significant negative correlation).

Fig 3: Shows all three indices (T, S, F) as rolling z-scores for improving
        players. Adds F (red) alongside T (purple) and S (blue).

Fig 4: Adds 50% reference line; adds n-labels per point; tighter layout.

Also outputs:
    figs/regression_summary_v2.csv
    figs/time_pressure_summary_v2.csv

Usage:
    python make_figures_v2.py
"""

import math
import os
from typing import List, Dict, Tuple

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

REGRESSION_SUMMARY_CSV = os.path.join(FIGS_DIR, "regression_summary_v2.csv")
TIME_PRESSURE_SUMMARY_CSV = os.path.join(FIGS_DIR, "time_pressure_summary_v2.csv")

DPI = 180
ROLLING_WINDOW = 20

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

def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def format_pvalue(p):
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def round_or_nan(x, ndigits=4):
    return round(float(x), ndigits) if pd.notna(x) else np.nan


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


def add_regression_line(ax, x, y, color="black", linestyle="-", linewidth=1.6):
    x = safe_numeric(pd.Series(x))
    y = safe_numeric(pd.Series(y))
    mask = x.notna() & y.notna()
    if mask.sum() < 2:
        return None
    slope, intercept, r_val, p_val, stderr = stats.linregress(x[mask], y[mask])
    xs = np.linspace(x[mask].min(), x[mask].max(), 200)
    ys = intercept + slope * xs
    ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=linewidth, alpha=0.9)
    rho, rho_p = stats.spearmanr(x[mask], y[mask])
    return {
        "n": int(mask.sum()),
        "slope": slope,
        "intercept": intercept,
        "pearson_r": r_val,
        "pearson_p": p_val,
        "spearman_rho": rho,
        "spearman_p": rho_p,
    }


def point_sizes_from_counts(n_games, min_size=28, max_size=90):
    s = pd.to_numeric(n_games, errors="coerce").fillna(0)
    if s.max() <= s.min():
        return np.full(len(s), (min_size + max_size) / 2.0)
    scaled = (np.sqrt(s) - np.sqrt(s.min())) / (np.sqrt(s.max()) - np.sqrt(s.min()))
    return min_size + scaled * (max_size - min_size)


def infer_player_result_score(df):
    if "player_result_score" in df.columns:
        s = pd.to_numeric(df["player_result_score"], errors="coerce")
        if s.notna().any():
            return s
    result = df["result"].astype(str).str.strip()
    color = df["player_color"].astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out[(result == "1-0") & (color == "white")] = 1.0
    out[(result == "0-1") & (color == "black")] = 1.0
    out[result == "1/2-1/2"] = 0.5
    out[(result == "1-0") & (color == "black")] = 0.0
    out[(result == "0-1") & (color == "white")] = 0.0
    return out


def rolling_mean(series, window=ROLLING_WINDOW, min_periods=None):
    if min_periods is None:
        min_periods = max(5, window // 2)
    return pd.to_numeric(series, errors="coerce").rolling(window=window, min_periods=min_periods).mean()


def zscore_series(series):
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    out = pd.Series(np.nan, index=s.index, dtype=float)
    if len(valid) == 0:
        return out
    mean = valid.mean()
    std = valid.std(ddof=1)
    if pd.isna(std) or std < 1e-9:
        out.loc[valid.index] = 0.0
        return out
    out.loc[valid.index] = (valid - mean) / std
    return out


def add_sort_key_to_features(feats):
    df = feats.copy()
    if "game_order" in df.columns:
        df["_sort_order"] = safe_numeric(df["game_order"])
        return df
    if "utc_date" in df.columns:
        utc_date = pd.to_datetime(df["utc_date"], format="%Y.%m.%d", errors="coerce")
    else:
        utc_date = pd.Series(pd.NaT, index=df.index)
    if "utc_time" in df.columns:
        utc_time = pd.to_timedelta(df["utc_time"].astype(str).replace({"?": np.nan, "nan": np.nan}), errors="coerce")
    else:
        utc_time = pd.Series(pd.NaT, index=df.index)
    if "date" in df.columns:
        date = pd.to_datetime(df["date"], format="%Y.%m.%d", errors="coerce")
    else:
        date = pd.Series(pd.NaT, index=df.index)
    dt = date.copy()
    mask = utc_date.notna() & utc_time.notna()
    if mask.any():
        dt.loc[mask] = utc_date.loc[mask] + utc_time.loc[mask]
    df["_sort_dt"] = dt
    df = df.sort_values(["sampled_player", "_sort_dt", "game_id"], kind="mergesort", na_position="last").reset_index(drop=True)
    df["_sort_order"] = df.groupby("sampled_player").cumcount() + 1
    return df


def load_data():
    feats = pd.read_csv(FEATURES_CSV)
    profs = pd.read_csv(PROFILES_CSV)
    return feats, profs


# ── Figure 1: Elo vs F scatter + Grouped bars by Elo band ───────────────────

def fig1_elo_vs_style(profs):
    """
    Panel A: Elo vs F scatter with regression (strong result).
    Panel B: Grouped bar chart — mean F and mean S by Elo band with SE bars.
    Shows F decline clearly; S flatness is itself a reportable finding.
    """
    stats_rows = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # ── Panel A: scatter ──
    sub = profs[["mean_elo", "mean_F", "elo_band", "n_games"]].dropna(subset=["mean_elo", "mean_F"])
    for band in ELO_BAND_ORDER:
        bsub = sub[sub["elo_band"] == band]
        if len(bsub) == 0:
            continue
        sizes = point_sizes_from_counts(bsub["n_games"])
        ax1.scatter(bsub["mean_elo"], bsub["mean_F"], s=sizes,
                    c=ELO_COLORS[band], edgecolors="white", linewidths=0.6,
                    alpha=0.82, label=band)

    fit = add_regression_line(ax1, sub["mean_elo"], sub["mean_F"], color="black")
    if fit is not None:
        stats_rows.append({"figure": "fig1", "panel": "(A) Elo vs F scatter",
                           "x": "mean_elo", "y": "mean_F",
                           **{k: round_or_nan(v, 6) for k, v in fit.items()}})
        ann = (f"Spearman ρ = {fit['spearman_rho']:.3f}\n"
               f"p = {format_pvalue(fit['spearman_p'])}\n"
               f"n = {fit['n']}")
        ax1.text(0.03, 0.97, ann, transform=ax1.transAxes, va="top", ha="left",
                 fontsize=9, bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                       alpha=0.85, edgecolor="0.8"))

    ax1.set_title("(A) Forcing Rate Declines with Elo")
    ax1.set_xlabel("Mean player Elo")
    ax1.set_ylabel("Forcing Rate (mean F)")
    ax1.legend(title="Elo band", loc="upper right", framealpha=0.9, fontsize=8)
    ax1.grid(alpha=0.25)

    # ── Panel B: grouped bars ──
    bands_present = [b for b in ELO_BAND_ORDER if b in profs["elo_band"].values]
    x_pos = np.arange(len(bands_present))
    width = 0.35

    means_F, ses_F, means_S, ses_S, counts = [], [], [], [], []
    for band in bands_present:
        bsub = profs[profs["elo_band"] == band]
        means_F.append(bsub["mean_F"].mean())
        ses_F.append(bsub["mean_F"].sem())
        means_S.append(bsub["mean_S"].mean())
        ses_S.append(bsub["mean_S"].sem())
        counts.append(len(bsub))

    bars_F = ax2.bar(x_pos - width / 2, means_F, width, yerr=ses_F,
                     color="#e74c3c", alpha=0.85, capsize=4, error_kw={"lw": 1.2},
                     label="Forcing Rate (F)")
    ax2.set_ylabel("Forcing Rate (F)", color="#e74c3c")
    ax2.tick_params(axis="y", labelcolor="#e74c3c")

    ax2_twin = ax2.twinx()
    bars_S = ax2_twin.bar(x_pos + width / 2, means_S, width, yerr=ses_S,
                          color="#3498db", alpha=0.85, capsize=4, error_kw={"lw": 1.2},
                          label="Space Pressure (S)")
    ax2_twin.set_ylabel("Space Pressure (S)", color="#3498db")
    ax2_twin.tick_params(axis="y", labelcolor="#3498db")
    ax2_twin.spines["right"].set_visible(True)

    # Add n-labels on top of F bars
    for i, (bar, n) in enumerate(zip(bars_F, counts)):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ses_F[i] + 0.002,
                 f"n={n}", ha="center", va="bottom", fontsize=7, color="0.4")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(bands_present, rotation=15)
    ax2.set_xlabel("Elo Band")
    ax2.set_title("(B) Style Metrics by Elo Band")

    lines = [bars_F, bars_S]
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper center", framealpha=0.9, fontsize=9)

    fig.suptitle("Figure 1 — Forcing Rate and Space Pressure vs Player Strength",
                 fontsize=14, y=1.02)
    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig1_elo_vs_style_v2.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")
    return stats_rows


# ── Figure 2: T vs Elo + T vs S ─────────────────────────────────────────────

def fig2_style_space(profs):
    """
    Panel A: T vs Elo (does repertoire discipline change with skill?).
    Panel B: T vs S (significant negative — tighter players have lower space pressure).
    """
    stats_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))

    panels = [
        ("mean_elo", "mean_T", "Mean player Elo", "Tightness (mean T)",
         "(A) Tightness vs Elo"),
        ("mean_T", "mean_S", "Tightness (mean T)", "Space Pressure (mean S)",
         "(B) Tightness vs Space Pressure"),
    ]

    for ax, (xcol, ycol, xlabel, ylabel, title) in zip(axes, panels):
        sub = profs[[xcol, ycol, "elo_band", "n_games"]].copy()
        sub[xcol] = safe_numeric(sub[xcol])
        sub[ycol] = safe_numeric(sub[ycol])
        sub = sub.dropna(subset=[xcol, ycol])

        for band in ELO_BAND_ORDER:
            bsub = sub[sub["elo_band"] == band]
            if len(bsub) == 0:
                continue
            sizes = point_sizes_from_counts(bsub["n_games"])
            ax.scatter(bsub[xcol], bsub[ycol], s=sizes, c=ELO_COLORS[band],
                       edgecolors="white", linewidths=0.6, alpha=0.82, label=band)

        fit = add_regression_line(ax, sub[xcol], sub[ycol], color="black")
        if fit is not None:
            stats_rows.append({"figure": "fig2", "panel": title,
                               "x": xcol, "y": ycol,
                               **{k: round_or_nan(v, 6) for k, v in fit.items()}})
            ann = (f"Spearman ρ = {fit['spearman_rho']:.3f}\n"
                   f"p = {format_pvalue(fit['spearman_p'])}\n"
                   f"n = {fit['n']}")
            ax.text(0.03, 0.97, ann, transform=ax.transAxes, va="top", ha="left",
                    fontsize=9, bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                          alpha=0.85, edgecolor="0.8"))

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    axes[0].legend(title="Elo band", loc="best", framealpha=0.9)
    fig.suptitle("Figure 2 — Tightness in the Style Space", fontsize=14, y=1.02)
    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig2_style_space_v2.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")
    return stats_rows


# ── Figure 3: Style drift with all three indices ────────────────────────────

def select_drift_players(feats, top_n=4, min_games=80, min_stable_t=20):
    rows = []
    for player, pdata in feats.groupby("sampled_player", sort=False):
        pdata = pdata.sort_values("_sort_order").copy()
        n = len(pdata)
        if n < min_games:
            continue
        elo = safe_numeric(pdata["player_elo"])
        if elo.notna().sum() < min_games:
            continue
        stable_t_n = int(pd.to_numeric(pdata.get("T_stable", np.nan), errors="coerce").notna().sum())
        if stable_t_n < min_stable_t:
            continue
        x = safe_numeric(pdata["_sort_order"])
        mask = x.notna() & elo.notna()
        if mask.sum() < 10:
            continue
        slope, intercept, r_val, p_val, stderr = stats.linregress(x[mask], elo[mask])
        q = max(10, n // 4)
        first_q = float(elo.iloc[:q].mean())
        last_q = float(elo.iloc[-q:].mean())
        rows.append({
            "sampled_player": player, "n_games": n, "stable_t_n": stable_t_n,
            "elo_slope": slope, "elo_delta_q": last_q - first_q,
            "elo_first_q_mean": first_q, "elo_last_q_mean": last_q,
        })
    if not rows:
        return pd.DataFrame(columns=["sampled_player"])
    sel = pd.DataFrame(rows)
    sel = sel.sort_values(["elo_delta_q", "elo_slope", "n_games"],
                          ascending=[False, False, False]).reset_index(drop=True)
    positive = sel[sel["elo_delta_q"] > 0]
    return positive.head(top_n) if len(positive) >= top_n else sel.head(top_n)


def fig3_style_drift(feats):
    """
    All three indices (T, S, F) as rolling z-scores alongside Elo for
    improving players. F added in red.
    """
    feats = add_sort_key_to_features(feats)
    selected = select_drift_players(feats, top_n=4, min_games=80, min_stable_t=20)
    if selected.empty:
        print("  Skipped Figure 3: no players met criteria.")
        return

    players = selected["sampled_player"].tolist()
    n_players = len(players)
    ncols = 2 if n_players > 1 else 1
    nrows = math.ceil(n_players / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.8 * nrows),
                             sharex=False, sharey=True)
    axes = np.atleast_1d(axes).flatten()

    print("  Drift players selected:")
    for _, row in selected.iterrows():
        print(f"    {row['sampled_player']}: Q4−Q1 Elo Δ = {row['elo_delta_q']:.1f}, "
              f"slope = {row['elo_slope']:.4f}, n = {int(row['n_games'])}")

    for ax, player in zip(axes, players):
        pdata = feats[feats["sampled_player"] == player].copy()
        pdata = pdata.sort_values("_sort_order").reset_index(drop=True)
        x = safe_numeric(pdata["_sort_order"])

        elo_roll = rolling_mean(pdata["player_elo"], window=ROLLING_WINDOW, min_periods=10)
        s_roll = rolling_mean(pdata["S_avg"], window=ROLLING_WINDOW, min_periods=10)
        f_roll = rolling_mean(pdata["F_rate"], window=ROLLING_WINDOW, min_periods=10)

        if "T_stable" in pdata.columns and pd.to_numeric(pdata["T_stable"], errors="coerce").notna().sum() >= 10:
            t_source = pdata["T_stable"]
        elif "T" in pdata.columns:
            t_source = pdata["T"]
        else:
            t_source = pd.Series(np.nan, index=pdata.index)
        t_roll = rolling_mean(t_source, window=ROLLING_WINDOW, min_periods=10)

        elo_z = zscore_series(elo_roll)
        t_z = zscore_series(t_roll)
        s_z = zscore_series(s_roll)
        f_z = zscore_series(f_roll)

        ax.plot(x, elo_z, color="#222222", linewidth=2.2, label="Elo")
        ax.plot(x, t_z, color="#9b59b6", linewidth=1.6, label="Tightness (T)")
        ax.plot(x, s_z, color="#3498db", linewidth=1.6, label="Space Pressure (S)")
        ax.plot(x, f_z, color="#e74c3c", linewidth=1.6, linestyle="--",
                label="Forcing Rate (F)", alpha=0.85)

        meta = selected[selected["sampled_player"] == player].iloc[0]
        ax.set_title(f"{player}\nQ4−Q1 Elo Δ = {meta['elo_delta_q']:.1f}, "
                     f"slope = {meta['elo_slope']:.4f}", fontsize=10.5)
        ax.set_xlabel("Game number")
        ax.set_ylabel("Rolling z-score")
        ax.axhline(0, color="0.75", linewidth=1.0, linestyle="--")
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=7.5, framealpha=0.9, ncol=2)

    for ax in axes[n_players:]:
        ax.axis("off")

    fig.suptitle("Figure 3 — Within-Player Style Drift for Improving Players",
                 fontsize=14, y=1.02)
    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig3_style_drift_v2.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 4: Time pressure tilt ────────────────────────────────────────────

def build_time_pressure_summary(feats):
    df = feats.copy()
    df["player_result_score"] = infer_player_result_score(df)
    df["base_seconds"] = df["time_control"].apply(parse_base_seconds)
    df["min_clock_remaining"] = safe_numeric(df["min_clock_remaining"])
    df["player_elo"] = safe_numeric(df["player_elo"])
    df = df.dropna(subset=["player_result_score", "base_seconds", "min_clock_remaining", "player_elo"])
    df = df[df["base_seconds"] > 0].copy()
    df["min_clock_ratio"] = df["min_clock_remaining"] / df["base_seconds"]
    df["elo_band"] = df["player_elo"].apply(assign_elo_band)

    def bucket_ratio(r):
        if pd.isna(r): return np.nan
        if r < 0.05: return "<5%"
        if r < 0.10: return "5–10%"
        if r < 0.20: return "10–20%"
        return ">20%"

    df["time_pressure_bucket"] = df["min_clock_ratio"].apply(bucket_ratio)
    df = df.dropna(subset=["time_pressure_bucket"]).copy()

    bucket_order = ["<5%", "5–10%", "10–20%", ">20%"]
    rows = []
    for band in ELO_BAND_ORDER:
        band_df = df[df["elo_band"] == band]
        for bucket in bucket_order:
            sub = band_df[band_df["time_pressure_bucket"] == bucket]
            n = len(sub)
            if n == 0:
                rows.append({"elo_band": band, "time_pressure_bucket": bucket,
                             "n_games": 0, "score_rate": np.nan,
                             "score_se": np.nan, "score_ci95": np.nan})
                continue
            score = sub["player_result_score"].mean()
            se = sub["player_result_score"].std(ddof=1) / np.sqrt(n) if n >= 2 else np.nan
            ci95 = 1.96 * se if pd.notna(se) else np.nan
            rows.append({"elo_band": band, "time_pressure_bucket": bucket,
                         "n_games": int(n), "score_rate": float(score),
                         "score_se": float(se) if pd.notna(se) else np.nan,
                         "score_ci95": float(ci95) if pd.notna(ci95) else np.nan})
    return pd.DataFrame(rows)


def fig4_time_pressure(feats):
    """
    Score rate vs relative time pressure, stratified by Elo band.
    Adds 50% reference line and n-labels.
    """
    summary = build_time_pressure_summary(feats)
    summary.to_csv(TIME_PRESSURE_SUMMARY_CSV, index=False)
    print(f"  Saved {TIME_PRESSURE_SUMMARY_CSV}")

    bucket_order = ["<5%", "5–10%", "10–20%", ">20%"]
    min_n = 30

    fig, ax = plt.subplots(figsize=(10, 6))

    # 50% reference line
    ax.axhline(0.50, color="0.6", linewidth=1.0, linestyle=":", zorder=0, label="_nolegend_")
    ax.text(len(bucket_order) - 0.6, 0.505, "50% (break-even)", fontsize=8,
            color="0.5", va="bottom")

    for band_idx, band in enumerate(ELO_BAND_ORDER):
        sub = summary[summary["elo_band"] == band].copy()
        sub["time_pressure_bucket"] = pd.Categorical(
            sub["time_pressure_bucket"], categories=bucket_order, ordered=True)
        sub = sub.sort_values("time_pressure_bucket")
        plot_sub = sub[sub["n_games"] >= min_n].copy()
        if plot_sub.empty:
            continue

        full_x = [bucket_order.index(b) for b in plot_sub["time_pressure_bucket"].astype(str)]
        y = plot_sub["score_rate"].values
        yerr = plot_sub["score_ci95"].fillna(0).values
        ns = plot_sub["n_games"].values

        # Slight horizontal offset per band to reduce overlap
        offset = (band_idx - 2.5) * 0.06
        full_x_offset = [xi + offset for xi in full_x]

        ax.errorbar(full_x_offset, y, yerr=yerr, marker="o", linewidth=2.0,
                    markersize=5.5, capsize=3.0, color=ELO_COLORS[band],
                    label=band, alpha=0.95)

        # n-labels for the most extreme bucket only (to avoid clutter)
        for xi, yi, ni in zip(full_x_offset, y, ns):
            if xi < 0.5:  # only label the <5% bucket
                ax.text(xi, yi - 0.025, f"n={ni}", fontsize=6.5,
                        ha="center", va="top", color=ELO_COLORS[band], alpha=0.8)

    ax.set_xticks(range(len(bucket_order)))
    ax.set_xticklabels(bucket_order)
    ax.set_xlabel("Minimum clock remaining (share of starting time)")
    ax.set_ylabel("Score rate")
    ax.set_title("Figure 4 — Score Rate vs Relative Time Pressure by Elo Band",
                 fontsize=14)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_ylim(0.12, 0.75)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Elo band", loc="lower right", framealpha=0.9)

    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig4_time_pressure_v2.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("make_figures_v2.py — Revised Publication Figures")
    print("=" * 72)

    os.makedirs(FIGS_DIR, exist_ok=True)
    feats, profs = load_data()

    print(f"\nLoaded:")
    print(f"  Features: {len(feats):,} rows | {feats['sampled_player'].nunique():,} players")
    print(f"  Profiles: {len(profs):,} rows")

    regression_rows = []

    print("\n── Figure 1: Elo vs F scatter + bar chart ──")
    regression_rows.extend(fig1_elo_vs_style(profs))

    print("\n── Figure 2: T vs Elo + T vs S ──")
    regression_rows.extend(fig2_style_space(profs))

    print("\n── Figure 3: Style drift (T + S + F) ──")
    fig3_style_drift(feats)

    print("\n── Figure 4: Time pressure tilt ──")
    fig4_time_pressure(feats)

    if regression_rows:
        reg_df = pd.DataFrame(regression_rows)
        reg_df.to_csv(REGRESSION_SUMMARY_CSV, index=False)
        print(f"\nSaved {REGRESSION_SUMMARY_CSV}")

    print(f"\nAll figures saved to {FIGS_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()