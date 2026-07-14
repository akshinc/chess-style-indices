#!/usr/bin/env python3
"""
sample_games.py
===============

Builds a robust player-perspective game sample from a Lichess PGN .zst dump.

What this script does
---------------------
1. Pass 1:
   - Streams the PGN once
   - Counts how many eligible games each player appears in
   - Identifies all players with at least MIN_GAMES eligible games
   - Samples TARGET_PLAYERS of them (deterministically, using RANDOM_SEED)

2. Pass 2:
   - Streams the PGN again
   - Writes ALL eligible games for the sampled players
   - Writes one row per sampled-player/game to OUTPUT_CSV
   - Writes one row per unique game to UNIQUE_GAMES_CSV
   - Writes sampled-player counts to PLAYERS_OUTPUT_CSV
   - Writes a manifest JSON with filters and summary stats

Why this is better than the original version
--------------------------------------------
- Fixes the fake `game_id` bug by storing the real Lichess game ID
- Avoids silently truncating each sampled player's history at MIN_GAMES
- Avoids locking players mid-stream in a way that biases the sample
- Preserves more headers and sidecar outputs for future work
- Keeps the main CSV compatible with later feature computation

Notes
-----
- OUTPUT_CSV is "player-perspective": the same real game can appear twice if both
  white and black are sampled players.
- UNIQUE_GAMES_CSV is "game-level": one row per real Lichess game.
- `num_moves` is kept for backward compatibility and is equal to `num_plies`.
"""

import csv
import io
import json
import os
import random
import time
from collections import Counter

import chess.pgn
import zstandard as zstd

# ── Config ───────────────────────────────────────────────────────────────────

PGN_ZST = "data_raw/lichess_db_standard_rated_2026-02.pgn.zst"

OUTPUT_CSV = "data_processed/games_v1.csv"
UNIQUE_GAMES_CSV = "data_processed/games_unique_v1.csv"
PLAYERS_OUTPUT_CSV = "data_processed/sampled_players_v1.csv"
MANIFEST_JSON = "data_processed/games_v1_manifest.json"

TARGET_TC = {"600+0", "900+10", "900+0", "1800+0", "300+0", "180+0"}
MIN_ELO = 1000
MAX_ELO = 2200

MIN_GAMES = 150
TARGET_PLAYERS = 200

# Set to None to scan the full file. Set to an integer for a safety cap.
MAX_GAMES_READ = None

RANDOM_SEED = 42
PROGRESS_EVERY = 100_000

# If True, UNIQUE_GAMES_CSV stores a JSON dump of all PGN headers for sampled games.
# Useful because rescanning the PGN is expensive.
WRITE_HEADERS_JSON = True

# ── Helpers ──────────────────────────────────────────────────────────────────

def normalize_game_id_from_site(site):
    """
    Extract normalized Lichess game ID from a Site header like:
      https://lichess.org/AJrdLVya
      https://lichess.org/AJrdLVya/black
      https://lichess.org/AJrdLVya?some=query
    """
    s = str(site).strip()
    if not s:
        return None

    if "lichess.org/" in s:
        s = s.split("lichess.org/", 1)[1]

    s = s.split("?", 1)[0]
    s = s.strip("/")
    s = s.split("/", 1)[0].strip()

    return s or None


def safe_int(x, default=0):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def parse_boolish(x):
    """
    Normalize common truthy/falsey header values to 0/1.
    """
    s = str(x).strip().lower()
    if s in {"1", "true", "yes"}:
        return 1
    if s in {"0", "false", "no", "", "none", "?"}:
        return 0
    # Fall back: anything nonempty and nonzero-ish is treated as truthy
    return 1


def eligible_time_control(tc):
    return tc in TARGET_TC


def eligible_elos(w_elo, b_elo):
    return MIN_ELO <= w_elo <= MAX_ELO and MIN_ELO <= b_elo <= MAX_ELO


def result_from_perspective(result, is_white):
    """
    Convert PGN result to the sampled player's perspective.
    Returns one of: win, loss, draw, unknown
    """
    if result == "1-0":
        return "win" if is_white else "loss"
    if result == "0-1":
        return "loss" if is_white else "win"
    if result == "1/2-1/2":
        return "draw"
    return "unknown"


def result_score(player_result):
    """
    Numeric result from sampled player's perspective.
    win=1.0, draw=0.5, loss=0.0, unknown=None
    """
    if player_result == "win":
        return 1.0
    if player_result == "draw":
        return 0.5
    if player_result == "loss":
        return 0.0
    return None


def analyze_game_annotations(game):
    """
    Single walk through the move tree for sampled games only.
    Returns:
      - has_clocks (0/1)
      - has_evals  (0/1)
      - num_plies  (int)
    """
    has_clocks = 0
    has_evals = 0
    num_plies = 0

    node = game
    while not node.is_end():
        node = node.next()
        num_plies += 1

        if not has_clocks and node.clock() is not None:
            has_clocks = 1

        if not has_evals and node.eval() is not None:
            has_evals = 1

    return has_clocks, has_evals, num_plies


def open_pgn_text_stream(path):
    fh = open(path, "rb")
    dctx = zstd.ZstdDecompressor()
    stream = dctx.stream_reader(fh)
    text_stream = io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
    return fh, text_stream


def should_stop(games_read):
    return MAX_GAMES_READ is not None and games_read >= MAX_GAMES_READ


def ensure_dirs():
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)


def player_count_rows(sampled_counts):
    rows = []
    for player, count in sorted(sampled_counts.items(), key=lambda x: (-x[1], x[0].lower())):
        rows.append({"sampled_player": player, "eligible_games_collected": count})
    return rows

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ensure_dirs()
    random.seed(RANDOM_SEED)

    print("=" * 72)
    print("sample_games.py — robust sampled-player dataset builder")
    print("=" * 72)

    started = time.time()

    # ──────────────────────────────────────────────────────────────────
    # Pass 1: count eligible games per player
    # ──────────────────────────────────────────────────────────────────
    print("\n[Pass 1/2] Counting eligible games per player...")

    counts = Counter()
    games_read = 0
    eligible_games_seen = 0
    parse_errors = 0

    fh, text_stream = open_pgn_text_stream(PGN_ZST)
    try:
        while True:
            if should_stop(games_read):
                print(f"\nReached MAX_GAMES_READ={MAX_GAMES_READ:,} during pass 1.")
                break

            try:
                game = chess.pgn.read_game(text_stream)
            except Exception:
                parse_errors += 1
                continue

            if game is None:
                break

            games_read += 1
            if games_read % PROGRESS_EVERY == 0:
                qualified_so_far = sum(1 for c in counts.values() if c >= MIN_GAMES)
                print(
                    f"  Read {games_read:,} games | "
                    f"Eligible games: {eligible_games_seen:,} | "
                    f"Players with >= {MIN_GAMES}: {qualified_so_far:,} | "
                    f"Parse errors: {parse_errors:,}"
                )

            h = game.headers
            tc = h.get("TimeControl", "?")
            if not eligible_time_control(tc):
                continue

            white = h.get("White", "?").strip()
            black = h.get("Black", "?").strip()

            w_elo = safe_int(h.get("WhiteElo", 0), 0)
            b_elo = safe_int(h.get("BlackElo", 0), 0)
            if not eligible_elos(w_elo, b_elo):
                continue

            gid = normalize_game_id_from_site(h.get("Site", ""))
            if gid is None:
                continue

            eligible_games_seen += 1
            counts[white] += 1
            counts[black] += 1

    finally:
        text_stream.close()
        fh.close()

    qualified_players = sorted([p for p, c in counts.items() if c >= MIN_GAMES], key=str.lower)
    n_qualified = len(qualified_players)

    print("\nPass 1 complete.")
    print(f"  Games scanned:            {games_read:,}")
    print(f"  Eligible games seen:      {eligible_games_seen:,}")
    print(f"  Unique players counted:   {len(counts):,}")
    print(f"  Players >= {MIN_GAMES}:        {n_qualified:,}")
    print(f"  Parse errors:             {parse_errors:,}")

    if n_qualified == 0:
        raise RuntimeError(
            "No players met MIN_GAMES under the current filters. "
            "Relax filters or increase MAX_GAMES_READ."
        )

    if n_qualified <= TARGET_PLAYERS:
        sampled_players = qualified_players
        print(f"\nOnly {n_qualified} qualified players available; using all of them.")
    else:
        sampled_players = sorted(random.sample(qualified_players, TARGET_PLAYERS), key=str.lower)
        print(f"\nSampled {len(sampled_players)} players (seed={RANDOM_SEED}).")

    sampled_set = set(sampled_players)

    # ──────────────────────────────────────────────────────────────────
    # Pass 2: collect all eligible games for sampled players
    # ──────────────────────────────────────────────────────────────────
    print("\n[Pass 2/2] Collecting all eligible games for sampled players...")

    main_fields = [
        "game_id",
        "site_url",
        "sampled_player",
        "sampled_player_color",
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
        "num_moves",   # backward-compatible alias of num_plies
    ]

    unique_fields = [
        "game_id",
        "site_url",
        "white",
        "black",
        "date",
        "utc_date",
        "utc_time",
        "event",
        "time_control",
        "white_elo",
        "black_elo",
        "result",
        "opening",
        "eco",
        "termination",
        "variant",
        "rated",
        "berserk_white",
        "berserk_black",
        "has_clocks",
        "has_evals",
        "num_plies",
        "num_moves",
        "headers_json",
    ]

    sampled_counts = Counter()
    unique_games_written = 0
    perspective_rows_written = 0
    games_read_pass2 = 0
    eligible_games_pass2 = 0
    parse_errors_pass2 = 0

    fh, text_stream = open_pgn_text_stream(PGN_ZST)
    try:
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f_main, \
             open(UNIQUE_GAMES_CSV, "w", newline="", encoding="utf-8") as f_unique:

            main_writer = csv.DictWriter(f_main, fieldnames=main_fields)
            unique_writer = csv.DictWriter(f_unique, fieldnames=unique_fields)

            main_writer.writeheader()
            unique_writer.writeheader()

            while True:
                if should_stop(games_read_pass2):
                    print(f"\nReached MAX_GAMES_READ={MAX_GAMES_READ:,} during pass 2.")
                    break

                try:
                    game = chess.pgn.read_game(text_stream)
                except Exception:
                    parse_errors_pass2 += 1
                    continue

                if game is None:
                    break

                games_read_pass2 += 1
                if games_read_pass2 % PROGRESS_EVERY == 0:
                    print(
                        f"  Read {games_read_pass2:,} games | "
                        f"Eligible games: {eligible_games_pass2:,} | "
                        f"Unique sampled games: {unique_games_written:,} | "
                        f"Perspective rows: {perspective_rows_written:,} | "
                        f"Parse errors: {parse_errors_pass2:,}"
                    )

                h = game.headers
                tc = h.get("TimeControl", "?")
                if not eligible_time_control(tc):
                    continue

                white = h.get("White", "?").strip()
                black = h.get("Black", "?").strip()

                w_elo = safe_int(h.get("WhiteElo", 0), 0)
                b_elo = safe_int(h.get("BlackElo", 0), 0)
                if not eligible_elos(w_elo, b_elo):
                    continue

                gid = normalize_game_id_from_site(h.get("Site", ""))
                if gid is None:
                    continue

                white_sampled = white in sampled_set
                black_sampled = black in sampled_set
                if not white_sampled and not black_sampled:
                    continue

                eligible_games_pass2 += 1

                has_clocks, has_evals, num_plies = analyze_game_annotations(game)

                site_url = str(h.get("Site", "")).strip()
                result = h.get("Result", "?")
                opening = h.get("Opening", "?")
                eco = h.get("ECO", "?")
                event = h.get("Event", "?")
                date = h.get("Date", "?")
                utc_date = h.get("UTCDate", "?")
                utc_time = h.get("UTCTime", "?")
                termination = h.get("Termination", "?")
                variant = h.get("Variant", "Standard")
                rated = 1 if "rated" in event.lower() else 0

                berserk_white = parse_boolish(h.get("WhiteBerserk", "0"))
                berserk_black = parse_boolish(h.get("BlackBerserk", "0"))

                headers_json = json.dumps(dict(h), ensure_ascii=False, sort_keys=True) if WRITE_HEADERS_JSON else ""

                unique_writer.writerow({
                    "game_id": gid,
                    "site_url": site_url,
                    "white": white,
                    "black": black,
                    "date": date,
                    "utc_date": utc_date,
                    "utc_time": utc_time,
                    "event": event,
                    "time_control": tc,
                    "white_elo": w_elo,
                    "black_elo": b_elo,
                    "result": result,
                    "opening": opening,
                    "eco": eco,
                    "termination": termination,
                    "variant": variant,
                    "rated": rated,
                    "berserk_white": berserk_white,
                    "berserk_black": berserk_black,
                    "has_clocks": has_clocks,
                    "has_evals": has_evals,
                    "num_plies": num_plies,
                    "num_moves": num_plies,
                    "headers_json": headers_json,
                })
                unique_games_written += 1

                if white_sampled:
                    player_result = result_from_perspective(result, is_white=True)
                    main_writer.writerow({
                        "game_id": gid,
                        "site_url": site_url,
                        "sampled_player": white,
                        "sampled_player_color": "white",
                        "opponent": black,
                        "white": white,
                        "black": black,
                        "date": date,
                        "utc_date": utc_date,
                        "utc_time": utc_time,
                        "event": event,
                        "time_control": tc,
                        "white_elo": w_elo,
                        "black_elo": b_elo,
                        "player_elo": w_elo,
                        "opponent_elo": b_elo,
                        "result": result,
                        "player_result": player_result,
                        "player_result_score": result_score(player_result),
                        "opening": opening,
                        "eco": eco,
                        "termination": termination,
                        "variant": variant,
                        "rated": rated,
                        "berserk_white": berserk_white,
                        "berserk_black": berserk_black,
                        "sampled_player_berserk": berserk_white,
                        "opponent_berserk": berserk_black,
                        "has_clocks": has_clocks,
                        "has_evals": has_evals,
                        "num_plies": num_plies,
                        "num_moves": num_plies,
                    })
                    sampled_counts[white] += 1
                    perspective_rows_written += 1

                if black_sampled:
                    player_result = result_from_perspective(result, is_white=False)
                    main_writer.writerow({
                        "game_id": gid,
                        "site_url": site_url,
                        "sampled_player": black,
                        "sampled_player_color": "black",
                        "opponent": white,
                        "white": white,
                        "black": black,
                        "date": date,
                        "utc_date": utc_date,
                        "utc_time": utc_time,
                        "event": event,
                        "time_control": tc,
                        "white_elo": w_elo,
                        "black_elo": b_elo,
                        "player_elo": b_elo,
                        "opponent_elo": w_elo,
                        "result": result,
                        "player_result": player_result,
                        "player_result_score": result_score(player_result),
                        "opening": opening,
                        "eco": eco,
                        "termination": termination,
                        "variant": variant,
                        "rated": rated,
                        "berserk_white": berserk_white,
                        "berserk_black": berserk_black,
                        "sampled_player_berserk": berserk_black,
                        "opponent_berserk": berserk_white,
                        "has_clocks": has_clocks,
                        "has_evals": has_evals,
                        "num_plies": num_plies,
                        "num_moves": num_plies,
                    })
                    sampled_counts[black] += 1
                    perspective_rows_written += 1

    finally:
        text_stream.close()
        fh.close()

    # ──────────────────────────────────────────────────────────────────
    # Player summary
    # ──────────────────────────────────────────────────────────────────
    with open(PLAYERS_OUTPUT_CSV, "w", newline="", encoding="utf-8") as f_players:
        writer = csv.DictWriter(f_players, fieldnames=["sampled_player", "eligible_games_collected"])
        writer.writeheader()
        for row in player_count_rows(sampled_counts):
            writer.writerow(row)

    # ──────────────────────────────────────────────────────────────────
    # Manifest
    # ──────────────────────────────────────────────────────────────────
    manifest = {
        "source_pgn_zst": PGN_ZST,
        "output_csv": OUTPUT_CSV,
        "unique_games_csv": UNIQUE_GAMES_CSV,
        "players_output_csv": PLAYERS_OUTPUT_CSV,
        "random_seed": RANDOM_SEED,
        "filters": {
            "target_time_controls": sorted(TARGET_TC),
            "min_elo": MIN_ELO,
            "max_elo": MAX_ELO,
            "min_games_per_player": MIN_GAMES,
            "target_players": TARGET_PLAYERS,
            "max_games_read": MAX_GAMES_READ,
        },
        "pass1": {
            "games_scanned": games_read,
            "eligible_games_seen": eligible_games_seen,
            "unique_players_counted": len(counts),
            "players_meeting_min_games": n_qualified,
            "parse_errors": parse_errors,
        },
        "pass2": {
            "games_scanned": games_read_pass2,
            "eligible_games_seen": eligible_games_pass2,
            "unique_games_written": unique_games_written,
            "perspective_rows_written": perspective_rows_written,
            "sampled_players_written": len(sampled_counts),
            "parse_errors": parse_errors_pass2,
        },
        "sampled_players": sampled_players,
        "sampled_player_game_counts": dict(sorted(sampled_counts.items(), key=lambda x: (-x[1], x[0].lower()))),
        "created_unix_time": time.time(),
    }

    with open(MANIFEST_JSON, "w", encoding="utf-8") as f_manifest:
        json.dump(manifest, f_manifest, indent=2, ensure_ascii=False)

    # ──────────────────────────────────────────────────────────────────
    # Final summary
    # ──────────────────────────────────────────────────────────────────
    elapsed = time.time() - started

    print("\nDone.")
    print(f"  Main player-perspective CSV:  {OUTPUT_CSV}")
    print(f"  Unique game-level CSV:        {UNIQUE_GAMES_CSV}")
    print(f"  Sampled player summary CSV:   {PLAYERS_OUTPUT_CSV}")
    print(f"  Manifest JSON:                {MANIFEST_JSON}")
    print()
    print(f"  Sampled players:              {len(sampled_players):,}")
    print(f"  Unique sampled games:         {unique_games_written:,}")
    print(f"  Player-perspective rows:      {perspective_rows_written:,}")
    print(f"  Elapsed:                      {elapsed:.1f}s")


if __name__ == "__main__":
    main()