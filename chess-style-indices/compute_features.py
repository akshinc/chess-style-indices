#!/usr/bin/env python3
"""
compute_features.py — Script 1 of 4
====================================
Streams the .zst PGN file, finds games belonging to the sampled players
(identified from games_v1.csv), computes Forcing Rate (F) and Space Pressure (S)
per game for the sampled player's perspective, and writes features_v2.csv.

This version is built for the corrected games_v1.csv produced by the new
sample_games.py:
- game_id is the real normalized Lichess game ID
- one real game may legitimately appear twice in games_v1.csv if both players
  are sampled players
- downstream analysis benefits from preserving raw component counts, not just
  composite rates

Usage:
    python compute_features.py
"""

import io
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import chess
import chess.pgn
import zstandard as zstd

# ── Config ───────────────────────────────────────────────────────────────────

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.environ.get("CHESS_BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
ZST_PATH = os.path.join(BASE_DIR, "data_raw/lichess_db_standard_rated_2026-02.pgn.zst")
GAMES_CSV = os.path.join(BASE_DIR, "data_processed/games_v1.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "data_processed/features_v2.csv")

PROGRESS_EVERY = 10_000

# Piece values for sacrifice proxy (centipawns)
PIECE_VAL = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

REQUIRED_COLUMNS = {
    "game_id",
    "sampled_player",
    "white",
    "black",
    "date",
    "time_control",
    "white_elo",
    "black_elo",
    "result",
    "eco",
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def normalize_game_id(x):
    """
    Normalize a Lichess game identifier from either:
      - bare ID: AJrdLVya
      - full URL: https://lichess.org/AJrdLVya
      - full URL with suffix/query: https://lichess.org/AJrdLVya/black?foo=bar
    """
    if pd.isna(x):
        return None

    s = str(x).strip()
    if not s or s.lower() == "nan":
        return None

    if "lichess.org/" in s:
        s = s.split("lichess.org/", 1)[1]

    s = s.split("?", 1)[0]
    s = s.strip("/")
    s = s.split("/", 1)[0].strip()

    return s or None


def extract_game_id(headers):
    """Extract normalized Lichess game ID from the Site header."""
    return normalize_game_id(headers.get("Site", ""))


def board_material(board, color):
    """Sum of non-king piece values for a given color."""
    total = 0
    for pt in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
        total += len(board.pieces(pt, color)) * PIECE_VAL[pt]
    return total


def get_player_color(row):
    """
    Determine sampled player's color using sampled_player_color if present,
    otherwise infer from white/black names.
    """
    color_val = str(row.get("sampled_player_color", "")).strip().lower()
    if color_val == "white":
        return chess.WHITE, "white"
    if color_val == "black":
        return chess.BLACK, "black"

    sampled_player = str(row["sampled_player"]).strip()
    white = str(row["white"]).strip()
    black = str(row["black"]).strip()

    if sampled_player.lower() == white.lower():
        return chess.WHITE, "white"
    if sampled_player.lower() == black.lower():
        return chess.BLACK, "black"

    raise ValueError(
        f"Could not determine color for sampled_player={sampled_player!r}, "
        f"white={white!r}, black={black!r}"
    )


def extract_mainline_moves_and_clocks(game):
    """
    Extract mainline moves and per-ply clocks.

    node.clock() returns the clock shown after that move, if present in the PGN.
    """
    moves = []
    clocks = []

    node = game
    while node.variations:
        next_node = node.variation(0)
        moves.append(next_node.move)

        clk = next_node.clock()
        clocks.append(float(clk) if clk is not None else None)

        node = next_node

    return moves, clocks


def compute_forcing_and_space(game, player_color):
    """
    Walk through the game in a single pass, computing:
      - Forcing Rate (F): (checks + captures + sacrifice_proxy) / mid-game moves
      - Space Pressure (S): avg squares attacked in opponent's half during mid-game
      - raw component counts for later robustness analysis
      - number of middle-game plies by this player
      - clock stats: avg and min clock remaining for this player

    Middle-game = plies 11 through N-5
    (0-indexed: ply 10 to ply N-6 inclusive).
    We only count plies where it's the sampled player's turn.
    """
    moves, clocks = extract_mainline_moves_and_clocks(game)

    total_plies = len(moves)
    if total_plies < 16:
        return None

    mid_start = 10
    mid_end = total_plies - 5  # exclusive
    if mid_end <= mid_start:
        return None

    if player_color == chess.WHITE:
        opp_half = [chess.square(f, r) for r in range(4, 8) for f in range(8)]
    else:
        opp_half = [chess.square(f, r) for r in range(0, 4) for f in range(8)]

    board = game.board()

    checks = 0
    captures = 0
    sacrifice_proxy = 0
    space_sum = 0
    player_clocks = []
    n_player_mid = 0

    for ply_idx, move in enumerate(moves):
        in_mid = mid_start <= ply_idx < mid_end
        is_player_ply = board.turn == player_color

        if in_mid and is_player_ply:
            n_player_mid += 1

            if board.is_capture(move):
                captures += 1

            mat_before = board_material(board, player_color)
            board.push(move)
            mat_after = board_material(board, player_color)
            mat_loss = mat_before - mat_after

            if board.is_check():
                checks += 1

            if mat_loss >= 150:
                sacrifice_proxy += 1

            attacked = sum(1 for sq in opp_half if board.is_attacked_by(player_color, sq))
            space_sum += attacked

            clk = clocks[ply_idx]
            if clk is not None:
                player_clocks.append(clk)
        else:
            board.push(move)

    if n_player_mid == 0:
        return None

    f_rate = (checks + captures + sacrifice_proxy) / n_player_mid
    s_avg = space_sum / n_player_mid

    avg_clock = float(np.mean(player_clocks)) if player_clocks else np.nan
    min_clock = float(np.min(player_clocks)) if player_clocks else np.nan

    return {
        "F_rate": round(f_rate, 6),
        "S_avg": round(s_avg, 4),
        "n_mid_moves": int(n_player_mid),
        "n_checks": int(checks),
        "n_captures": int(captures),
        "n_sacrifice_proxy": int(sacrifice_proxy),
        "space_sum": int(space_sum),
        "avg_clock_remaining": round(avg_clock, 2) if not np.isnan(avg_clock) else np.nan,
        "min_clock_remaining": round(min_clock, 2) if not np.isnan(min_clock) else np.nan,
    }


def build_game_lookup(games_df):
    """
    Build mapping:
        game_id -> list of row dicts

    Important: one real game may have multiple sampled-player rows.
    """
    lookup = defaultdict(list)

    for row in games_df.to_dict("records"):
        gid = normalize_game_id(row.get("game_id"))
        if gid is None:
            continue
        row["game_id"] = gid
        lookup[gid].append(row)

    return dict(lookup)


def validate_input_df(df):
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"games_v1.csv is missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("games_v1.csv is empty.")

    bad_ids = df["game_id"].isna().sum()
    if bad_ids:
        print(f"Warning: {bad_ids:,} rows have missing game_id and will be ignored.")


def make_output_row(row, color_str, feats):
    """
    Preserve useful upstream metadata and append computed features.
    Keep backward compatibility with existing downstream scripts where possible.
    """
    eco_full = str(row.get("eco", "")).strip()
    eco_2char = eco_full[:2] if len(eco_full) >= 2 else eco_full

    out = dict(row)
    out["game_id"] = normalize_game_id(row.get("game_id"))
    out["eco"] = eco_full
    out["eco_2char"] = eco_2char
    out["player_color"] = color_str

    # Ensure these exist even if upstream columns evolve slightly later
    if "player_elo" not in out or pd.isna(out["player_elo"]):
        out["player_elo"] = row["white_elo"] if color_str == "white" else row["black_elo"]
    if "opponent_elo" not in out or pd.isna(out["opponent_elo"]):
        out["opponent_elo"] = row["black_elo"] if color_str == "white" else row["white_elo"]

    out.update(feats)
    return out


def main():
    print("=" * 72)
    print("compute_features.py — Feature Extraction (F, S)")
    print("=" * 72)

    print(f"\nLoading game index from {GAMES_CSV}...")
    games_df = pd.read_csv(GAMES_CSV)
    validate_input_df(games_df)

    # Normalize IDs up front
    games_df["game_id"] = games_df["game_id"].apply(normalize_game_id)
    games_df = games_df.dropna(subset=["game_id"]).reset_index(drop=True)

    print(f"  Total player-perspective rows in index: {len(games_df):,}")

    game_lookup = build_game_lookup(games_df)
    pending_lookup = dict(game_lookup)  # will pop matched IDs as we go

    total_target_rows = sum(len(v) for v in game_lookup.values())
    total_target_games = len(game_lookup)
    duplicate_game_rows = sum(1 for rows in game_lookup.values() if len(rows) > 1)

    print(f"  Unique game IDs to find: {total_target_games:,}")
    print(f"  Expected output rows:    {total_target_rows:,}")
    print(f"  Multi-row game IDs:      {duplicate_game_rows:,}")

    print(f"\nStreaming PGN from {ZST_PATH}...")
    print(f"  Progress every {PROGRESS_EVERY:,} games scanned\n")

    dctx = zstd.ZstdDecompressor()
    scanned = 0
    matched_games = 0
    written_rows = 0
    skipped_short_rows = 0
    errors = 0
    t_start = time.time()

    results = []

    with open(ZST_PATH, "rb") as fh:
        stream_reader = dctx.stream_reader(fh)
        text_stream = io.TextIOWrapper(stream_reader, encoding="utf-8", errors="replace")

        while True:
            try:
                game = chess.pgn.read_game(text_stream)
            except Exception:
                errors += 1
                continue

            if game is None:
                break

            scanned += 1

            if scanned % PROGRESS_EVERY == 0:
                elapsed = time.time() - t_start
                rate = scanned / elapsed if elapsed > 0 else 0
                print(
                    f"  Scanned: {scanned:>10,} | "
                    f"Matched games: {matched_games:>7,} | "
                    f"Wrote rows: {written_rows:>7,} | "
                    f"Errors: {errors:>5,} | "
                    f"Rate: {rate:,.0f} games/s"
                )

            game_id = extract_game_id(game.headers)
            if game_id is None or game_id not in pending_lookup:
                continue

            matched_rows = pending_lookup.pop(game_id)
            matched_games += 1

            # Compute once per needed color
            feats_by_color = {}
            color_names = {}

            needed_colors = set()
            for row in matched_rows:
                try:
                    player_color, color_str = get_player_color(row)
                    needed_colors.add(player_color)
                    color_names[player_color] = color_str
                except Exception:
                    errors += 1

            for player_color in needed_colors:
                try:
                    feats_by_color[player_color] = compute_forcing_and_space(game, player_color)
                except Exception:
                    feats_by_color[player_color] = None
                    errors += 1

            for row in matched_rows:
                try:
                    player_color, color_str = get_player_color(row)
                except Exception:
                    errors += 1
                    continue

                feats = feats_by_color.get(player_color)
                if feats is None:
                    skipped_short_rows += 1
                    continue

                results.append(make_output_row(row, color_str, feats))
                written_rows += 1

            if not pending_lookup:
                print(f"\n  All {total_target_games:,} target game IDs found — stopping scan.")
                break

    elapsed = time.time() - t_start

    out_df = pd.DataFrame(results)

    # Keep a stable, readable column order for common fields first
    preferred_order = [
        "game_id",
        "site_url",
        "sampled_player",
        "sampled_player_color",
        "player_color",
        "opponent",
        "white",
        "black",
        "date",
        "utc_date",
        "utc_time",
        "event",
        "time_control",
        "white_elo",
        "black_elo",
        "player_elo",
        "opponent_elo",
        "result",
        "player_result",
        "player_result_score",
        "opening",
        "eco",
        "eco_2char",
        "termination",
        "variant",
        "rated",
        "berserk_white",
        "berserk_black",
        "sampled_player_berserk",
        "opponent_berserk",
        "has_clocks",
        "has_evals",
        "num_plies",
        "num_moves",
        "F_rate",
        "S_avg",
        "n_mid_moves",
        "n_checks",
        "n_captures",
        "n_sacrifice_proxy",
        "space_sum",
        "avg_clock_remaining",
        "min_clock_remaining",
    ]

    ordered_cols = [c for c in preferred_order if c in out_df.columns]
    remaining_cols = [c for c in out_df.columns if c not in ordered_cols]
    out_df = out_df[ordered_cols + remaining_cols]

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'-' * 56}")
    print(f"  Total scanned:        {scanned:>10,}")
    print(f"  Matched games:        {matched_games:>10,}")
    print(f"  Expected games:       {total_target_games:>10,}")
    print(f"  Written rows:         {written_rows:>10,}")
    print(f"  Expected rows:        {total_target_rows:>10,}")
    print(f"  Skipped short rows:   {skipped_short_rows:>10,}")
    print(f"  Unmatched game IDs:   {len(pending_lookup):>10,}")
    print(f"  Errors:               {errors:>10,}")
    print(f"  Elapsed:              {elapsed:>10.1f}s")
    print(f"{'-' * 56}")

    print(f"\n  Wrote {len(out_df):,} rows to {OUTPUT_CSV}")
    print(f"  Columns: {list(out_df.columns)}")

    if len(out_df) > 0:
        print(f"\n  F_rate — mean: {out_df['F_rate'].mean():.4f}, std: {out_df['F_rate'].std():.4f}")
        print(f"  S_avg  — mean: {out_df['S_avg'].mean():.4f}, std: {out_df['S_avg'].std():.4f}")
        print(f"  Players — {out_df['sampled_player'].nunique()} unique")

        if "n_checks" in out_df.columns and "n_captures" in out_df.columns:
            print(
                f"  Raw components — checks mean: {out_df['n_checks'].mean():.2f}, "
                f"captures mean: {out_df['n_captures'].mean():.2f}, "
                f"sac proxy mean: {out_df['n_sacrifice_proxy'].mean():.2f}"
            )

    print("\nDone. Next: run compute_tightness.py")


if __name__ == "__main__":
    main()