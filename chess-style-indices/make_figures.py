#!/usr/bin/env python3
"""
make_figures.py — Script 4 of 4
================================
Produces publication-quality figures and supporting summary tables.

This version is designed to support the paper's actual claims more directly:
- Figure 1 focuses on the core continuous relationships: Elo vs F and Elo vs S
- Figure 2 shows the style space using the player-level T/F/S profile
- Figure 3 shows within-player style drift using a stabler improvement criterion
- Figure 4 uses relative time pressure (fraction of starting time), not raw seconds

Expected inputs
---------------
- data_processed/features_v2.csv
- data_processed/player_profiles.csv

Outputs
-------
- figs/fig1_elo_vs_style.png
- figs/fig2_style_space.png
- figs/fig3_style_drift.png
- figs/fig4_time_pressure_score.png
- figs/regression_summary.csv
- figs/time_pressure_summary.csv

Usage:
    python make_figures.py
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

REGRESSION_SUMMARY_CSV = os.path.join(FIGS_DIR, "regression_summary.csv")
TIME_PRESSURE_SUMMARY_CSV = os.path.join(FIGS_DIR, "time_pressure_summary.csv")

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
DEFAULT_POINT_COLOR = "#4c4c4c"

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

def validate_inputs(feats: pd.DataFrame, profs: pd.DataFrame) -> None:
    required_feats = {"sampled_player", "player_elo", "F_rate", "S_avg"}
    required_profs = {"sampled_player", "mean_elo", "mean_F", "mean_S", "mean_T", "elo_band", "n_games"}

    missing_feats = required_feats - set(feats.columns)
    missing_profs = required_profs - set(profs.columns)

    if missing_feats:
        raise ValueError(f"features_v2.csv missing required columns: {sorted(missing_feats)}")
    if missing_profs:
        raise ValueError(f"player_profiles.csv missing required columns: {sorted(missing_profs)}")
    if feats.empty:
        raise ValueError("features_v2.csv is empty.")
    if profs.empty:
        raise ValueError("player_profiles.csv is empty.")


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    feats = pd.read_csv(FEATURES_CSV)
    profs = pd.read_csv(PROFILES_CSV)
    validate_inputs(feats, profs)
    return feats, profs


def format_pvalue(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def round_or_nan(x, ndigits=4):
    return round(float(x), ndigits) if pd.notna(x) else np.nan


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def assign_elo_band(elo: float) -> str:
    if pd.isna(elo):
        return "unknown"
    if elo < 1200:
        return "<1200"
    if elo < 1400:
        return "1200–1400"
    if elo < 1600:
        return "1400–1600"
    if elo < 1800:
        return "1600–1800"
    if elo < 2000:
        return "1800–2000"
    return "2000+"


def parse_base_seconds(tc) -> float:
    """
    Parse base time from a Lichess TimeControl string like '900+10'.
    Returns NaN when parsing fails.
    """
    if pd.isna(tc):
        return np.nan
    s = str(tc).strip()
    if "+" not in s:
        return np.nan
    try:
        base = float(s.split("+", 1)[0])
        return base if base > 0 else np.nan
    except ValueError:
        return np.nan


def infer_player_result_score(df: pd.DataFrame) -> pd.Series:
    """
    Use player_result_score if present; otherwise infer from result + player_color.
    """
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


def rolling_mean(series: pd.Series, window: int = ROLLING_WINDOW, min_periods: int = None) -> pd.Series:
    if min_periods is None:
        min_periods = max(5, window // 2)
    return pd.to_numeric(series, errors="coerce").rolling(window=window, min_periods=min_periods).mean()


def zscore_series(series: pd.Series) -> pd.Series:
    """
    Standardize a numeric series, preserving NaNs.
    If variance is ~0, return 0 for non-missing entries.
    """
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


def add_sort_key_to_features(feats: pd.DataFrame) -> pd.DataFrame:
    """
    Build a robust chronological sort key for within-player plotting.
    Prefer game_order if already present. Otherwise fall back to parsed dates + game_id.
    """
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
        fallback_missing = date.isna()
        if fallback_missing.any():
            date.loc[fallback_missing] = pd.to_datetime(df.loc[fallback_missing, "date"], errors="coerce")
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


def point_sizes_from_counts(n_games: pd.Series, min_size=28, max_size=90) -> np.ndarray:
    s = pd.to_numeric(n_games, errors="coerce").fillna(0)
    if s.max() <= s.min():
        return np.full(len(s), (min_size + max_size) / 2.0)
    scaled = (np.sqrt(s) - np.sqrt(s.min())) / (np.sqrt(s.max()) - np.sqrt(s.min()))
    return min_size + scaled * (max_size - min_size)


# ── Figure 1: Core Elo relationships ─────────────────────────────────────────

def fig1_elo_vs_style(profs: pd.DataFrame) -> List[Dict]:
    """
    Figure 1:
    Player-level scatterplots of mean Elo vs mean F, and mean Elo vs mean S.
    This targets the paper's main claim directly.
    """
    stats_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True)

    panels = [
        ("mean_F", "Forcing Rate (mean F)", "(A) Mean Elo vs Forcing Rate"),
        ("mean_S", "Space Pressure (mean S)", "(B) Mean Elo vs Space Pressure"),
    ]

    for ax, (ycol, ylabel, title) in zip(axes, panels):
        sub = profs[["mean_elo", ycol, "elo_band", "n_games"]].copy()
        sub["mean_elo"] = safe_numeric(sub["mean_elo"])
        sub[ycol] = safe_numeric(sub[ycol])
        sub = sub.dropna(subset=["mean_elo", ycol])

        sizes = point_sizes_from_counts(sub["n_games"])

        # plot by band for visual context
        for band in ELO_BAND_ORDER:
            band_sub = sub[sub["elo_band"] == band]
            if len(band_sub) == 0:
                continue
            band_sizes = point_sizes_from_counts(band_sub["n_games"])
            ax.scatter(
                band_sub["mean_elo"],
                band_sub[ycol],
                s=band_sizes,
                c=ELO_COLORS[band],
                edgecolors="white",
                linewidths=0.6,
                alpha=0.82,
                label=band,
            )

        fit = add_regression_line(ax, sub["mean_elo"], sub[ycol], color="black")
        if fit is not None:
            stats_rows.append({
                "figure": "fig1",
                "panel": title,
                "x": "mean_elo",
                "y": ycol,
                **{k: round_or_nan(v, 6) for k, v in fit.items()},
            })
            ann = f"Spearman ρ = {fit['spearman_rho']:.3f}\np = {format_pvalue(fit['spearman_p'])}\nn = {fit['n']}"
            ax.text(
                0.03, 0.97, ann,
                transform=ax.transAxes,
                va="top", ha="left",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="0.8"),
            )

        ax.set_title(title)
        ax.set_xlabel("Mean player Elo")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    axes[0].legend(title="Elo band", loc="best", framealpha=0.9)
    fig.suptitle("Figure 1 — Core Style Metrics vs Player Strength", fontsize=14, y=1.02)
    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig1_elo_vs_style.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")

    return stats_rows


# ── Figure 2: Style space ────────────────────────────────────────────────────

def fig2_style_space(profs: pd.DataFrame) -> List[Dict]:
    """
    Figure 2:
    Player-level style space using Tightness vs F and Tightness vs S.
    """
    stats_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True)

    panels = [
        ("mean_F", "Forcing Rate (mean F)", "(A) Tightness vs Forcing Rate"),
        ("mean_S", "Space Pressure (mean S)", "(B) Tightness vs Space Pressure"),
    ]

    for ax, (ycol, ylabel, title) in zip(axes, panels):
        sub = profs[["mean_T", ycol, "elo_band", "n_games"]].copy()
        sub["mean_T"] = safe_numeric(sub["mean_T"])
        sub[ycol] = safe_numeric(sub[ycol])
        sub = sub.dropna(subset=["mean_T", ycol])

        for band in ELO_BAND_ORDER:
            band_sub = sub[sub["elo_band"] == band]
            if len(band_sub) == 0:
                continue
            band_sizes = point_sizes_from_counts(band_sub["n_games"])
            ax.scatter(
                band_sub["mean_T"],
                band_sub[ycol],
                s=band_sizes,
                c=ELO_COLORS[band],
                edgecolors="white",
                linewidths=0.6,
                alpha=0.82,
                label=band,
            )

        fit = add_regression_line(ax, sub["mean_T"], sub[ycol], color="black")
        if fit is not None:
            stats_rows.append({
                "figure": "fig2",
                "panel": title,
                "x": "mean_T",
                "y": ycol,
                **{k: round_or_nan(v, 6) for k, v in fit.items()},
            })
            ann = f"Spearman ρ = {fit['spearman_rho']:.3f}\np = {format_pvalue(fit['spearman_p'])}\nn = {fit['n']}"
            ax.text(
                0.03, 0.97, ann,
                transform=ax.transAxes,
                va="top", ha="left",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="0.8"),
            )

        ax.set_title(title)
        ax.set_xlabel("Tightness (mean T)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    axes[0].legend(title="Elo band", loc="best", framealpha=0.9)
    fig.suptitle("Figure 2 — Player Style Space", fontsize=14, y=1.02)
    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig2_style_space.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")

    return stats_rows


# ── Figure 3: Style drift ────────────────────────────────────────────────────

def select_drift_players(feats: pd.DataFrame, top_n: int = 4, min_games: int = 80, min_stable_t: int = 20) -> pd.DataFrame:
    """
    Select players with the strongest positive Elo improvement using a stabler criterion:
    difference between last-quartile mean Elo and first-quartile mean Elo,
    plus positive Elo slope over game order.
    """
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
        first_q_mean = float(elo.iloc[:q].mean())
        last_q_mean = float(elo.iloc[-q:].mean())
        elo_delta_q = last_q_mean - first_q_mean

        rows.append({
            "sampled_player": player,
            "n_games": n,
            "stable_t_n": stable_t_n,
            "elo_slope": slope,
            "elo_delta_q": elo_delta_q,
            "elo_first_q_mean": first_q_mean,
            "elo_last_q_mean": last_q_mean,
        })

    if not rows:
        return pd.DataFrame(columns=["sampled_player"])

    sel = pd.DataFrame(rows)
    sel = sel.sort_values(
        by=["elo_delta_q", "elo_slope", "n_games"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    positive = sel[sel["elo_delta_q"] > 0]
    if len(positive) >= top_n:
        return positive.head(top_n)
    return sel.head(top_n)


def fig3_style_drift(feats: pd.DataFrame) -> None:
    """
    Figure 3:
    Within-player drift for a few exemplar improving players.
    Uses rolling means, then z-scores within player to compare co-movement
    of Elo, Tightness, and Space Pressure without dual-axis distortion.
    """
    feats = add_sort_key_to_features(feats)

    selected = select_drift_players(feats, top_n=4, min_games=80, min_stable_t=20)
    if selected.empty:
        print("  Skipped Figure 3: no players met drift-selection criteria.")
        return

    players = selected["sampled_player"].tolist()
    n_players = len(players)
    ncols = 2 if n_players > 1 else 1
    nrows = math.ceil(n_players / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.6 * nrows), sharex=False, sharey=True)
    axes = np.atleast_1d(axes).flatten()

    print("  Drift players selected:")
    for _, row in selected.iterrows():
        print(
            f"    {row['sampled_player']}: "
            f"Q4-Q1 Elo Δ = {row['elo_delta_q']:.1f}, "
            f"slope = {row['elo_slope']:.4f}, "
            f"n_games = {int(row['n_games'])}"
        )

    for ax, player in zip(axes, players):
        pdata = feats[feats["sampled_player"] == player].copy()
        pdata = pdata.sort_values("_sort_order").reset_index(drop=True)

        x = safe_numeric(pdata["_sort_order"])
        elo_roll = rolling_mean(pdata["player_elo"], window=ROLLING_WINDOW, min_periods=10)
        s_roll = rolling_mean(pdata["S_avg"], window=ROLLING_WINDOW, min_periods=10)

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

        ax.plot(x, elo_z, color="#222222", linewidth=2.0, label="Elo (rolling z)")
        ax.plot(x, t_z, color="#9b59b6", linewidth=1.8, label="Tightness (rolling z)")
        ax.plot(x, s_z, color="#3498db", linewidth=1.8, label="Space Pressure (rolling z)")

        meta = selected[selected["sampled_player"] == player].iloc[0]
        ax.set_title(
            f"{player}\nQ4−Q1 Elo Δ = {meta['elo_delta_q']:.1f}, slope = {meta['elo_slope']:.4f}",
            fontsize=10.5
        )
        ax.set_xlabel("Game number")
        ax.set_ylabel("Within-player rolling z-score")
        ax.axhline(0, color="0.75", linewidth=1.0, linestyle="--")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8, framealpha=0.9)

    # hide unused axes
    for ax in axes[n_players:]:
        ax.axis("off")

    fig.suptitle("Figure 3 — Within-Player Style Drift for Improving Players", fontsize=14, y=1.02)
    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig3_style_drift.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Figure 4: Time pressure ──────────────────────────────────────────────────

def build_time_pressure_summary(feats: pd.DataFrame) -> pd.DataFrame:
    """
    Build a summary table for score rate vs relative minimum clock remaining.

    Relative time pressure = min_clock_remaining / base_seconds
    This is much less confounded than using raw seconds across mixed controls.
    """
    df = feats.copy()
    df["player_result_score"] = infer_player_result_score(df)
    df["base_seconds"] = df["time_control"].apply(parse_base_seconds)
    df["min_clock_remaining"] = safe_numeric(df["min_clock_remaining"])
    df["player_elo"] = safe_numeric(df["player_elo"])

    df = df.dropna(subset=["player_result_score", "base_seconds", "min_clock_remaining", "player_elo"])
    df = df[df["base_seconds"] > 0].copy()

    df["min_clock_ratio"] = df["min_clock_remaining"] / df["base_seconds"]
    df["elo_band"] = df["player_elo"].apply(assign_elo_band)

    # Bucket relative time pressure
    def bucket_ratio(r):
        if pd.isna(r):
            return np.nan
        if r < 0.05:
            return "<5%"
        if r < 0.10:
            return "5–10%"
        if r < 0.20:
            return "10–20%"
        return ">20%"

    df["time_pressure_bucket"] = df["min_clock_ratio"].apply(bucket_ratio)
    df = df.dropna(subset=["time_pressure_bucket"]).copy()

    rows = []
    bucket_order = ["<5%", "5–10%", "10–20%", ">20%"]

    for band in ELO_BAND_ORDER:
        band_df = df[df["elo_band"] == band]
        for bucket in bucket_order:
            sub = band_df[band_df["time_pressure_bucket"] == bucket]
            n = len(sub)
            if n == 0:
                rows.append({
                    "elo_band": band,
                    "time_pressure_bucket": bucket,
                    "n_games": 0,
                    "score_rate": np.nan,
                    "score_se": np.nan,
                    "score_ci95": np.nan,
                })
                continue

            score = sub["player_result_score"].mean()
            se = sub["player_result_score"].std(ddof=1) / np.sqrt(n) if n >= 2 else np.nan
            ci95 = 1.96 * se if pd.notna(se) else np.nan

            rows.append({
                "elo_band": band,
                "time_pressure_bucket": bucket,
                "n_games": int(n),
                "score_rate": float(score),
                "score_se": float(se) if pd.notna(se) else np.nan,
                "score_ci95": float(ci95) if pd.notna(ci95) else np.nan,
            })

    out = pd.DataFrame(rows)
    return out


def fig4_time_pressure(feats: pd.DataFrame) -> None:
    """
    Figure 4:
    Score rate vs relative time pressure bucket, stratified by Elo band.
    Uses error bars and excludes very small cells from the line plot.
    """
    summary = build_time_pressure_summary(feats)
    summary.to_csv(TIME_PRESSURE_SUMMARY_CSV, index=False)
    print(f"  Saved {TIME_PRESSURE_SUMMARY_CSV}")

    bucket_order = ["<5%", "5–10%", "10–20%", ">20%"]
    min_n_to_plot = 30

    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    for band in ELO_BAND_ORDER:
        sub = summary[summary["elo_band"] == band].copy()
        sub["time_pressure_bucket"] = pd.Categorical(sub["time_pressure_bucket"], categories=bucket_order, ordered=True)
        sub = sub.sort_values("time_pressure_bucket")

        plot_sub = sub[sub["n_games"] >= min_n_to_plot].copy()
        if plot_sub.empty:
            continue

        x = np.arange(len(plot_sub))
        y = plot_sub["score_rate"].values
        yerr = plot_sub["score_ci95"].fillna(0).values

        # map back to bucket positions for shared categorical x-axis
        full_x = [bucket_order.index(b) for b in plot_sub["time_pressure_bucket"].astype(str)]
        ax.errorbar(
            full_x,
            y,
            yerr=yerr,
            marker="o",
            linewidth=2.0,
            markersize=5.5,
            capsize=3.0,
            color=ELO_COLORS[band],
            label=band,
            alpha=0.95,
        )

    ax.set_xticks(range(len(bucket_order)))
    ax.set_xticklabels(bucket_order)
    ax.set_xlabel("Minimum clock remaining as share of starting time")
    ax.set_ylabel("Score rate")
    ax.set_title("Figure 4 — Score Rate vs Relative Time Pressure by Elo Band", fontsize=14)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_ylim(0.20, 0.90)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Elo band", loc="best", framealpha=0.9)

    fig.tight_layout()

    path = os.path.join(FIGS_DIR, "fig4_time_pressure_score.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  Saved {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("make_figures.py — Publication Figures")
    print("=" * 72)

    os.makedirs(FIGS_DIR, exist_ok=True)

    feats, profs = load_data()

    print(f"\nLoaded:")
    print(f"  Features: {len(feats):,} rows | {feats['sampled_player'].nunique():,} players")
    print(f"  Profiles: {len(profs):,} rows")

    regression_rows = []

    print("\n── Figure 1: Elo vs style ──")
    regression_rows.extend(fig1_elo_vs_style(profs))

    print("\n── Figure 2: style space ──")
    regression_rows.extend(fig2_style_space(profs))

    print("\n── Figure 3: style drift ──")
    fig3_style_drift(feats)

    print("\n── Figure 4: time pressure ──")
    fig4_time_pressure(feats)

    if regression_rows:
        reg_df = pd.DataFrame(regression_rows)
        reg_df.to_csv(REGRESSION_SUMMARY_CSV, index=False)
        print(f"\nSaved {REGRESSION_SUMMARY_CSV}")

    print(f"\nAll figure outputs saved to {FIGS_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()