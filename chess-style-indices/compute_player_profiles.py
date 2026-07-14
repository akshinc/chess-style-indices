#!/usr/bin/env python3
"""
compute_player_profiles.py — Script 3 of 4
==========================================
Aggregates features_v2.csv to one row per player.

This version is built for paper-quality downstream analysis:
- uses stable tightness when available
- preserves backward-compatible columns used by existing figure code
- adds uncertainty and coverage statistics
- uses player-perspective outcome fields if present
- records basic time-control composition for later robustness checks

Backward-compatible core columns
--------------------------------
- sampled_player
- mean_F
- mean_S
- mean_T
- mean_elo
- elo_band
- win_rate
- n_games

Additional columns
------------------
- median_F, sd_F, se_F
- median_S, sd_S, se_S
- mean_T_inclusive, mean_T_prior20, mean_T_stable, mean_T_prior_stable
- n_games_with_T_stable, frac_games_with_T_stable
- median_elo, sd_elo, min_elo, max_elo, elo_range
- score_rate, draw_rate, loss_rate
- n_time_controls, primary_time_control, primary_time_control_share

Usage:
    python compute_player_profiles.py
"""

import os
import numpy as np
import pandas as pd

# ── Config ───────────────────────────────────────────────────────────────────

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.environ.get("CHESS_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(BASE_DIR, "data_processed/features_v2.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "data_processed/player_profiles.csv")

ELO_BANDS = [
    (0, 1200, "<1200"),
    (1200, 1400, "1200–1400"),
    (1400, 1600, "1400–1600"),
    (1600, 1800, "1600–1800"),
    (1800, 2000, "1800–2000"),
    (2000, float("inf"), "2000+"),
]

REQUIRED_COLUMNS = {"sampled_player", "player_elo", "F_rate", "S_avg"}

# ── Helpers ──────────────────────────────────────────────────────────────────

def validate_input_df(df):
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"features_v2.csv is missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("features_v2.csv is empty.")


def assign_elo_band(elo):
    """Assign a player's mean Elo to a band."""
    if pd.isna(elo):
        return "unknown"
    for lo, hi, label in ELO_BANDS:
        if lo <= elo < hi:
            return label
    return "2000+"


def infer_player_result(row):
    """
    Derive sampled player's result if player_result is absent.
    Returns one of: win, draw, loss, unknown
    """
    if "player_result" in row and pd.notna(row["player_result"]):
        s = str(row["player_result"]).strip().lower()
        if s in {"win", "draw", "loss"}:
            return s

    result = str(row.get("result", "")).strip()
    color = str(row.get("player_color", "")).strip().lower()

    if result == "1-0":
        return "win" if color == "white" else "loss" if color == "black" else "unknown"
    if result == "0-1":
        return "loss" if color == "white" else "win" if color == "black" else "unknown"
    if result == "1/2-1/2":
        return "draw"
    return "unknown"


def infer_score_from_result(player_result):
    if player_result == "win":
        return 1.0
    if player_result == "draw":
        return 0.5
    if player_result == "loss":
        return 0.0
    return np.nan


def safe_mean(s):
    s = pd.to_numeric(s, errors="coerce")
    return float(s.mean()) if s.notna().any() else np.nan


def safe_median(s):
    s = pd.to_numeric(s, errors="coerce")
    return float(s.median()) if s.notna().any() else np.nan


def safe_std(s):
    s = pd.to_numeric(s, errors="coerce")
    return float(s.std(ddof=1)) if s.notna().sum() >= 2 else np.nan


def safe_sem(s):
    s = pd.to_numeric(s, errors="coerce")
    n = s.notna().sum()
    if n < 2:
        return np.nan
    return float(s.std(ddof=1) / np.sqrt(n))


def mode_and_share(series):
    """
    Return most common non-missing value and its share.
    """
    s = series.dropna().astype(str)
    s = s[s.str.strip() != ""]
    if len(s) == 0:
        return np.nan, np.nan

    counts = s.value_counts(dropna=True)
    top_value = counts.index[0]
    top_share = counts.iloc[0] / counts.sum()
    return top_value, float(top_share)


def round_or_nan(x, ndigits):
    return round(float(x), ndigits) if pd.notna(x) else np.nan


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("compute_player_profiles.py — Player Aggregation")
    print("=" * 72)

    print(f"\nLoading {FEATURES_CSV}...")
    df = pd.read_csv(FEATURES_CSV)
    validate_input_df(df)

    print(f"  Rows:    {len(df):,}")
    print(f"  Players: {df['sampled_player'].nunique():,}")

    # Ensure outcome fields exist in a clean player-perspective form
    if "player_result" not in df.columns:
        df["player_result"] = df.apply(infer_player_result, axis=1)
    else:
        df["player_result"] = df.apply(infer_player_result, axis=1)

    if "player_result_score" not in df.columns:
        df["player_result_score"] = df["player_result"].apply(infer_score_from_result)
    else:
        existing_scores = pd.to_numeric(df["player_result_score"], errors="coerce")
        fallback_scores = df["player_result"].apply(infer_score_from_result)
        df["player_result_score"] = existing_scores.fillna(fallback_scores)

    df["win_flag"] = (df["player_result"] == "win").astype(int)
    df["draw_flag"] = (df["player_result"] == "draw").astype(int)
    df["loss_flag"] = (df["player_result"] == "loss").astype(int)

    # Tightness columns: use stable first for profile-level headline metric
    if "T_stable" not in df.columns:
        df["T_stable"] = np.nan
    if "T_prior_stable" not in df.columns:
        df["T_prior_stable"] = np.nan
    if "T_prior20" not in df.columns:
        df["T_prior20"] = np.nan
    if "T" not in df.columns:
        df["T"] = np.nan

    print("\nAggregating per player...")

    profiles = []

    for player, pdata in df.groupby("sampled_player", sort=True):
        pdata = pdata.copy()

        # Headline tightness metric:
        # stable if available, otherwise fall back to inclusive T
        T_headline_series = pdata["T_stable"].where(pdata["T_stable"].notna(), pdata["T"])

        primary_tc, primary_tc_share = mode_and_share(pdata["time_control"]) if "time_control" in pdata.columns else (np.nan, np.nan)

        mean_elo = safe_mean(pdata["player_elo"])
        band = assign_elo_band(mean_elo)

        n_games = len(pdata)
        n_games_with_T_stable = int(pdata["T_stable"].notna().sum())

        profile = {
            # Core backward-compatible columns
            "sampled_player": player,
            "mean_F": round_or_nan(safe_mean(pdata["F_rate"]), 6),
            "mean_S": round_or_nan(safe_mean(pdata["S_avg"]), 4),
            "mean_T": round_or_nan(safe_mean(T_headline_series), 4),
            "mean_elo": round_or_nan(mean_elo, 1),
            "elo_band": band,
            "win_rate": round_or_nan(safe_mean(pdata["win_flag"]), 4),
            "n_games": int(n_games),

            # Feature dispersion / uncertainty
            "median_F": round_or_nan(safe_median(pdata["F_rate"]), 6),
            "sd_F": round_or_nan(safe_std(pdata["F_rate"]), 6),
            "se_F": round_or_nan(safe_sem(pdata["F_rate"]), 6),

            "median_S": round_or_nan(safe_median(pdata["S_avg"]), 4),
            "sd_S": round_or_nan(safe_std(pdata["S_avg"]), 4),
            "se_S": round_or_nan(safe_sem(pdata["S_avg"]), 4),

            # Tightness variants
            "mean_T_inclusive": round_or_nan(safe_mean(pdata["T"]), 4),
            "mean_T_prior20": round_or_nan(safe_mean(pdata["T_prior20"]), 4),
            "mean_T_stable": round_or_nan(safe_mean(pdata["T_stable"]), 4),
            "mean_T_prior_stable": round_or_nan(safe_mean(pdata["T_prior_stable"]), 4),
            "n_games_with_T_stable": n_games_with_T_stable,
            "frac_games_with_T_stable": round_or_nan(n_games_with_T_stable / n_games if n_games > 0 else np.nan, 4),

            # Elo profile
            "median_elo": round_or_nan(safe_median(pdata["player_elo"]), 1),
            "sd_elo": round_or_nan(safe_std(pdata["player_elo"]), 4),
            "min_elo": round_or_nan(pd.to_numeric(pdata["player_elo"], errors="coerce").min(), 1),
            "max_elo": round_or_nan(pd.to_numeric(pdata["player_elo"], errors="coerce").max(), 1),
            "elo_range": round_or_nan(
                pd.to_numeric(pdata["player_elo"], errors="coerce").max()
                - pd.to_numeric(pdata["player_elo"], errors="coerce").min(),
                1,
            ),

            # Outcome profile
            "score_rate": round_or_nan(safe_mean(pdata["player_result_score"]), 4),
            "draw_rate": round_or_nan(safe_mean(pdata["draw_flag"]), 4),
            "loss_rate": round_or_nan(safe_mean(pdata["loss_flag"]), 4),

            # Time-control composition
            "n_time_controls": int(pdata["time_control"].nunique()) if "time_control" in pdata.columns else 0,
            "primary_time_control": primary_tc,
            "primary_time_control_share": round_or_nan(primary_tc_share, 4),
        }

        profiles.append(profile)

    prof_df = pd.DataFrame(profiles)

    # Sort by Elo descending for readability
    prof_df = prof_df.sort_values(["mean_elo", "sampled_player"], ascending=[False, True]).reset_index(drop=True)

    # Summary
    print(f"\nPlayers aggregated: {len(prof_df):,}")

    print("\nElo band distribution:")
    band_counts = prof_df["elo_band"].value_counts()
    for _, _, label in ELO_BANDS:
        ct = int(band_counts.get(label, 0))
        print(f"  {label:>12}: {ct:>4} players")
    if "unknown" in band_counts:
        print(f"  {'unknown':>12}: {int(band_counts['unknown']):>4} players")

    print(f"\nHeadline profile means:")
    print(f"  mean_F     — overall mean: {prof_df['mean_F'].mean():.4f}")
    print(f"  mean_S     — overall mean: {prof_df['mean_S'].mean():.4f}")
    print(f"  mean_T     — overall mean: {prof_df['mean_T'].mean():.4f}")
    print(f"  mean_elo   — overall mean: {prof_df['mean_elo'].mean():.1f}")
    print(f"  win_rate   — overall mean: {prof_df['win_rate'].mean():.4f}")
    print(f"  score_rate — overall mean: {prof_df['score_rate'].mean():.4f}")

    print(f"\nTightness coverage:")
    print(f"  Players with any stable T: {(prof_df['n_games_with_T_stable'] > 0).sum():,}")
    print(f"  Mean stable-T coverage:    {prof_df['frac_games_with_T_stable'].mean():.4f}")

    # Write
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    prof_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(prof_df):,} rows to {OUTPUT_CSV}")
    print(f"Columns: {list(prof_df.columns)}")

    print("\nDone. Next: run make_figures.py")


if __name__ == "__main__":
    main()