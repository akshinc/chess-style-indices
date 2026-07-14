#!/usr/bin/env python3
"""
compute_tightness.py — Script 2 of 4
====================================
Reads features_v2.csv, computes rolling Tightness (T) per player using
Shannon entropy of ECO 2-char codes, and writes the updated file back.

This version is designed for reuse in later analyses:
- sorts games more robustly within player histories
- computes both inclusive and prior-only rolling tightness
- preserves window sizes and "full-window" flags
- keeps a backward-compatible `T` column

Definitions
-----------
Let a window of ECO 2-char codes have category probabilities p(i).

    H = -sum_i p(i) * log2(p(i))
    H_max = log2(K), where K = number of unique ECO codes in the window
    T = (1 - H / H_max) * 100

Interpretation:
- T = 100 means maximum repertoire concentration in the window
- T near 0 means highly spread repertoire usage in the window

Columns added
-------------
- game_order: within-player chronological order (1-indexed)
- T_inclusive20: rolling T over the last up-to-20 games including current game
- T_prior20: rolling T over the last up-to-20 PRIOR games (excludes current game)
- T_window_n_inclusive: valid ECO count in the inclusive window
- T_window_n_prior: valid ECO count in the prior-only window
- T_is_full_window_inclusive: 1 if inclusive window has WINDOW valid games
- T_is_full_window_prior: 1 if prior-only window has WINDOW valid games
- T_stable: T_inclusive20 only when the inclusive window is full; else NaN
- T_prior_stable: T_prior20 only when the prior-only window is full; else NaN
- T: backward-compatible alias of T_inclusive20

Usage:
    python compute_tightness.py
"""

import os
from collections import Counter

import numpy as np
import pandas as pd

# ── Config ───────────────────────────────────────────────────────────────────

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.environ.get("CHESS_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
FEATURES_CSV = os.path.join(BASE_DIR, "data_processed/features_v2.csv")
WINDOW = 20

REQUIRED_COLUMNS = {"sampled_player", "game_id"}
PREFERRED_DATE_COLUMNS = ["utc_date", "utc_time", "date"]

# ── Helpers ──────────────────────────────────────────────────────────────────

def validate_input_df(df):
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"features_v2.csv is missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("features_v2.csv is empty.")

    if "eco_2char" not in df.columns and "eco" not in df.columns:
        raise ValueError("features_v2.csv must contain either 'eco_2char' or 'eco'.")


def normalize_eco_2char(val):
    """
    Normalize an ECO family code to its first 2 characters.

    Examples:
      'B23' -> 'B2'
      'C4'  -> 'C4'
      '?'   -> None
      NaN   -> None
    """
    if pd.isna(val):
        return None

    s = str(val).strip().upper()
    if not s or s in {"?", "NAN", "NONE"}:
        return None

    return s[:2]


def parse_date_column(series):
    """
    Parse date-like strings robustly.
    Tries the common Lichess format YYYY.MM.DD first, then falls back.
    """
    out = pd.to_datetime(series, format="%Y.%m.%d", errors="coerce")
    missing = out.isna()
    if missing.any():
        out.loc[missing] = pd.to_datetime(series.loc[missing], errors="coerce")
    return out


def parse_time_column(series):
    """
    Parse HH:MM:SS-like UTC time strings into timedeltas.
    """
    s = series.astype(str).str.strip()
    s = s.replace({"?": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_timedelta(s, errors="coerce")


def add_chronology_columns(df):
    """
    Build robust within-player chronology keys.

    Priority:
    - utc_date + utc_time when available
    - else date
    - stable tiebreak by game_id
    """
    df = df.copy()

    if "date" in df.columns:
        df["_date_parsed"] = parse_date_column(df["date"])
    else:
        df["_date_parsed"] = pd.NaT

    if "utc_date" in df.columns:
        df["_utc_date_parsed"] = parse_date_column(df["utc_date"])
    else:
        df["_utc_date_parsed"] = pd.NaT

    if "utc_time" in df.columns:
        df["_utc_time_parsed"] = parse_time_column(df["utc_time"])
    else:
        df["_utc_time_parsed"] = pd.to_timedelta(pd.Series([np.nan] * len(df)), errors="coerce")

    # Best available timestamp:
    # utc_date + utc_time if both available, else date
    df["_game_dt"] = df["_date_parsed"]

    utc_mask = df["_utc_date_parsed"].notna() & df["_utc_time_parsed"].notna()
    if utc_mask.any():
        df.loc[utc_mask, "_game_dt"] = (
            df.loc[utc_mask, "_utc_date_parsed"] + df.loc[utc_mask, "_utc_time_parsed"]
        )

    return df


def shannon_entropy(labels):
    """
    Compute Shannon entropy in bits for a list of categorical labels.
    """
    n = len(labels)
    if n == 0:
        return 0.0

    counts = Counter(labels)
    probs = [c / n for c in counts.values()]
    return -sum(p * np.log2(p) for p in probs if p > 0)


def compute_tightness(window_codes):
    """
    Compute tightness for a list of valid ECO family codes.

    Returns NaN for empty windows.
    Returns 100 for windows with a single unique code.
    """
    if not window_codes:
        return np.nan

    n_unique = len(set(window_codes))
    if n_unique <= 1:
        return 100.0

    H = shannon_entropy(window_codes)
    H_max = np.log2(n_unique)

    if H_max == 0:
        return 100.0

    T = (1.0 - H / H_max) * 100.0
    return round(float(T), 4)


def rolling_valid_window(values, start, end):
    """
    Return non-missing values in values[start:end].
    """
    return [v for v in values[start:end] if v is not None]


def main():
    print("=" * 72)
    print("compute_tightness.py — Rolling Tightness (T)")
    print("=" * 72)

    print(f"\nLoading {FEATURES_CSV}...")
    df = pd.read_csv(FEATURES_CSV)
    validate_input_df(df)

    print(f"  Rows:    {len(df):,}")
    print(f"  Players: {df['sampled_player'].nunique():,}")

    # Normalize eco family codes
    if "eco_2char" in df.columns:
        df["eco_2char"] = df["eco_2char"].apply(normalize_eco_2char)
    else:
        df["eco_2char"] = df["eco"].apply(normalize_eco_2char)

    missing_eco = df["eco_2char"].isna().sum()
    if missing_eco:
        print(f"  Warning: {missing_eco:,} rows have missing/invalid ECO family codes.")

    # Robust chronology
    df = add_chronology_columns(df)

    # Stable sort within player
    df = df.sort_values(
        by=["sampled_player", "_game_dt", "game_id"],
        ascending=[True, True, True],
        kind="mergesort",  # stable
        na_position="last",
    ).reset_index(drop=True)

    print(f"\nComputing rolling Tightness (window={WINDOW})...")

    n = len(df)
    game_order = np.zeros(n, dtype=int)

    T_inclusive20 = np.full(n, np.nan)
    T_prior20 = np.full(n, np.nan)

    T_window_n_inclusive = np.zeros(n, dtype=int)
    T_window_n_prior = np.zeros(n, dtype=int)

    T_is_full_window_inclusive = np.zeros(n, dtype=int)
    T_is_full_window_prior = np.zeros(n, dtype=int)

    players = df["sampled_player"].unique()

    for i, player in enumerate(players, start=1):
        mask = df["sampled_player"] == player
        idx = df.index[mask].to_list()
        eco_codes = df.loc[idx, "eco_2char"].tolist()

        for j, row_idx in enumerate(idx):
            game_order[row_idx] = j + 1

            # Inclusive window: includes current game
            inc_start = max(0, j - WINDOW + 1)
            inc_codes = rolling_valid_window(eco_codes, inc_start, j + 1)

            T_inclusive20[row_idx] = compute_tightness(inc_codes)
            T_window_n_inclusive[row_idx] = len(inc_codes)
            T_is_full_window_inclusive[row_idx] = int(len(inc_codes) == WINDOW)

            # Prior-only window: excludes current game
            prior_start = max(0, j - WINDOW)
            prior_codes = rolling_valid_window(eco_codes, prior_start, j)

            T_prior20[row_idx] = compute_tightness(prior_codes)
            T_window_n_prior[row_idx] = len(prior_codes)
            T_is_full_window_prior[row_idx] = int(len(prior_codes) == WINDOW)

        if i % 20 == 0 or i == len(players):
            print(f"  Processed {i:>4} / {len(players)} players")

    # Drop pre-existing T columns if rerunning
    cols_to_remove_if_present = [
        "game_order",
        "T",
        "T_inclusive20",
        "T_prior20",
        "T_window_n_inclusive",
        "T_window_n_prior",
        "T_is_full_window_inclusive",
        "T_is_full_window_prior",
        "T_stable",
        "T_prior_stable",
    ]
    existing_drop = [c for c in cols_to_remove_if_present if c in df.columns]
    if existing_drop:
        df = df.drop(columns=existing_drop)

    # Attach new columns
    df["game_order"] = game_order
    df["T_inclusive20"] = T_inclusive20
    df["T_prior20"] = T_prior20
    df["T_window_n_inclusive"] = T_window_n_inclusive
    df["T_window_n_prior"] = T_window_n_prior
    df["T_is_full_window_inclusive"] = T_is_full_window_inclusive
    df["T_is_full_window_prior"] = T_is_full_window_prior

    # Stable-only variants
    df["T_stable"] = np.where(df["T_is_full_window_inclusive"] == 1, df["T_inclusive20"], np.nan)
    df["T_prior_stable"] = np.where(df["T_is_full_window_prior"] == 1, df["T_prior20"], np.nan)

    # Backward-compatible alias
    df["T"] = df["T_inclusive20"]

    # Summary
    valid_T = df["T"].dropna()
    valid_T_stable = df["T_stable"].dropna()
    valid_T_prior = df["T_prior20"].dropna()

    print(f"\nSummary:")
    print(f"  T (inclusive)      — mean: {valid_T.mean():.2f}, std: {valid_T.std():.2f}, n: {len(valid_T):,}")
    print(f"  T_stable           — mean: {valid_T_stable.mean():.2f}, std: {valid_T_stable.std():.2f}, n: {len(valid_T_stable):,}")
    print(f"  T_prior20          — mean: {valid_T_prior.mean():.2f}, std: {valid_T_prior.std():.2f}, n: {len(valid_T_prior):,}")
    print(f"  Full inclusive windows: {df['T_is_full_window_inclusive'].sum():,}")
    print(f"  Full prior windows:     {df['T_is_full_window_prior'].sum():,}")

    # Clean helper columns
    helper_cols = ["_date_parsed", "_utc_date_parsed", "_utc_time_parsed", "_game_dt"]
    existing_helpers = [c for c in helper_cols if c in df.columns]
    if existing_helpers:
        df = df.drop(columns=existing_helpers)

    # Write back
    df.to_csv(FEATURES_CSV, index=False)
    print(f"\nOverwrote {FEATURES_CSV} with rolling tightness columns added.")
    print(f"  Columns: {list(df.columns)}")

    print("\nDone. Next: run compute_player_profiles.py")


if __name__ == "__main__":
    main()