#!/usr/bin/env python3
"""
quick_check.py — Sanity check all pipeline outputs
====================================================
Run after compute_features.py (or after the full pipeline).
Reads whatever CSVs exist and prints stats + basic plots.

Usage:
    python quick_check.py
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.environ.get("CHESS_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
FIGS_DIR = os.path.join(BASE_DIR, "figs")
os.makedirs(FIGS_DIR, exist_ok=True)

FILES = {
    "games_v1":        os.path.join(BASE_DIR, "data_processed/games_v1.csv"),
    "features_v2":     os.path.join(BASE_DIR, "data_processed/features_v2.csv"),
    "player_profiles": os.path.join(BASE_DIR, "data_processed/player_profiles.csv"),
    "sampled_players": os.path.join(BASE_DIR, "data_processed/sampled_players_v1.csv"),
}


def section(title):
    print(f"\n{'━' * 60}")
    print(f"  {title}")
    print(f"{'━' * 60}")


def try_load(key):
    path = FILES[key]
    if not os.path.exists(path):
        print(f"  ⏭  {key}: not found at {path}")
        return None
    df = pd.read_csv(path)
    print(f"  ✓  {key}: {len(df):,} rows × {len(df.columns)} cols")
    return df


def describe_col(df, col, label=None):
    if col not in df.columns:
        return
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    lab = label or col
    if len(s) == 0:
        print(f"    {lab}: all NaN")
        return
    print(f"    {lab}: mean={s.mean():.4f}  std={s.std():.4f}  "
          f"min={s.min():.4f}  med={s.median():.4f}  max={s.max():.4f}  n={len(s):,}")


def main():
    print("=" * 60)
    print("  quick_check.py — Pipeline Sanity Check")
    print("=" * 60)

    # ── Load everything that exists ──────────────────────────────────
    section("1. Loading CSVs")
    dfs = {}
    for key in FILES:
        dfs[key] = try_load(key)

    # ── games_v1 ─────────────────────────────────────────────────────
    if dfs["games_v1"] is not None:
        g = dfs["games_v1"]
        section("2. games_v1.csv")
        print(f"    Players: {g['sampled_player'].nunique()}")
        print(f"    Unique game IDs: {g['game_id'].nunique():,}")
        print(f"    Columns: {list(g.columns)}")
        describe_col(g, "player_elo", "player_elo")
        describe_col(g, "white_elo")
        describe_col(g, "num_plies")

        if "time_control" in g.columns:
            print(f"\n    Time control distribution:")
            for tc, ct in g["time_control"].value_counts().head(10).items():
                print(f"      {tc}: {ct:,}")

        if "has_clocks" in g.columns:
            clk = g["has_clocks"].sum()
            print(f"\n    Games with clocks: {clk:,} / {len(g):,} ({100*clk/len(g):.1f}%)")

    # ── features_v2 ──────────────────────────────────────────────────
    if dfs["features_v2"] is not None:
        f = dfs["features_v2"]
        section("3. features_v2.csv")
        print(f"    Players: {f['sampled_player'].nunique()}")
        print(f"    Columns: {list(f.columns)}")

        describe_col(f, "F_rate")
        describe_col(f, "S_avg")
        describe_col(f, "n_mid_moves")
        describe_col(f, "avg_clock_remaining")
        describe_col(f, "min_clock_remaining")

        if "n_checks" in f.columns:
            describe_col(f, "n_checks")
            describe_col(f, "n_captures")
            describe_col(f, "n_sacrifice_proxy")

        if "T" in f.columns:
            describe_col(f, "T", "T (tightness)")
        if "T_stable" in f.columns:
            describe_col(f, "T_stable", "T_stable")

        # ── Quick diagnostic plots ───────────────────────────────────
        section("4. Diagnostic plots (features_v2)")

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))

        # F_rate histogram
        ax = axes[0, 0]
        vals = pd.to_numeric(f["F_rate"], errors="coerce").dropna()
        ax.hist(vals, bins=50, color="#e74c3c", alpha=0.8, edgecolor="white")
        ax.set_title("F_rate distribution")
        ax.set_xlabel("Forcing Rate")

        # S_avg histogram
        ax = axes[0, 1]
        vals = pd.to_numeric(f["S_avg"], errors="coerce").dropna()
        ax.hist(vals, bins=50, color="#3498db", alpha=0.8, edgecolor="white")
        ax.set_title("S_avg distribution")
        ax.set_xlabel("Space Pressure")

        # n_mid_moves histogram
        ax = axes[0, 2]
        vals = pd.to_numeric(f["n_mid_moves"], errors="coerce").dropna()
        ax.hist(vals, bins=50, color="#2ecc71", alpha=0.8, edgecolor="white")
        ax.set_title("n_mid_moves distribution")
        ax.set_xlabel("Mid-game moves")

        # F vs player_elo scatter (sample for speed)
        ax = axes[1, 0]
        samp = f.sample(min(5000, len(f)), random_state=42)
        elo = pd.to_numeric(samp["player_elo"], errors="coerce")
        fr = pd.to_numeric(samp["F_rate"], errors="coerce")
        ax.scatter(elo, fr, alpha=0.15, s=8, c="#e74c3c")
        ax.set_title("F_rate vs Elo (sample)")
        ax.set_xlabel("Player Elo")
        ax.set_ylabel("F_rate")

        # S vs player_elo scatter
        ax = axes[1, 1]
        sa = pd.to_numeric(samp["S_avg"], errors="coerce")
        ax.scatter(elo, sa, alpha=0.15, s=8, c="#3498db")
        ax.set_title("S_avg vs Elo (sample)")
        ax.set_xlabel("Player Elo")
        ax.set_ylabel("S_avg")

        # min_clock histogram
        ax = axes[1, 2]
        vals = pd.to_numeric(f["min_clock_remaining"], errors="coerce").dropna()
        ax.hist(vals.clip(upper=300), bins=50, color="#9b59b6", alpha=0.8, edgecolor="white")
        ax.set_title("min_clock_remaining (clipped 300s)")
        ax.set_xlabel("Seconds")

        fig.suptitle("features_v2.csv — Diagnostic Plots", fontsize=14)
        fig.tight_layout()
        path = os.path.join(FIGS_DIR, "diagnostic_features.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"    Saved {path}")

        # T distribution if available
        if "T" in f.columns:
            fig, ax = plt.subplots(figsize=(7, 4))
            vals = pd.to_numeric(f["T"], errors="coerce").dropna()
            ax.hist(vals, bins=50, color="#9b59b6", alpha=0.8, edgecolor="white")
            ax.set_title("Tightness (T) distribution")
            ax.set_xlabel("T")
            fig.tight_layout()
            path = os.path.join(FIGS_DIR, "diagnostic_tightness.png")
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"    Saved {path}")

    # ── player_profiles ──────────────────────────────────────────────
    if dfs["player_profiles"] is not None:
        p = dfs["player_profiles"]
        section("5. player_profiles.csv")
        print(f"    Players: {len(p)}")
        print(f"    Columns: {list(p.columns)}")

        describe_col(p, "mean_F")
        describe_col(p, "mean_S")
        describe_col(p, "mean_T")
        describe_col(p, "mean_elo")
        describe_col(p, "win_rate")
        describe_col(p, "n_games")

        if "elo_band" in p.columns:
            print(f"\n    Elo band distribution:")
            for band, ct in p["elo_band"].value_counts().sort_index().items():
                print(f"      {band}: {ct}")

        # Quick profile scatter
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        ax = axes[0]
        elo = pd.to_numeric(p["mean_elo"], errors="coerce")
        mf = pd.to_numeric(p["mean_F"], errors="coerce")
        ax.scatter(elo, mf, alpha=0.7, s=40, c="#e74c3c", edgecolors="white")
        ax.set_title("mean_F vs mean_elo")
        ax.set_xlabel("Mean Elo"); ax.set_ylabel("Mean F")

        ax = axes[1]
        ms = pd.to_numeric(p["mean_S"], errors="coerce")
        ax.scatter(elo, ms, alpha=0.7, s=40, c="#3498db", edgecolors="white")
        ax.set_title("mean_S vs mean_elo")
        ax.set_xlabel("Mean Elo"); ax.set_ylabel("Mean S")

        fig.suptitle("player_profiles.csv — Quick Scatter", fontsize=14)
        fig.tight_layout()
        path = os.path.join(FIGS_DIR, "diagnostic_profiles.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"    Saved {path}")

    # ── sampled_players ──────────────────────────────────────────────
    if dfs["sampled_players"] is not None:
        sp = dfs["sampled_players"]
        section("6. sampled_players_v1.csv")
        print(f"    Players: {len(sp)}")
        if "eligible_games_collected" in sp.columns:
            describe_col(sp, "eligible_games_collected", "games_per_player")

    section("Done")
    print("  Check figs/ for diagnostic PNGs.\n")


if __name__ == "__main__":
    main()