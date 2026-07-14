# Chess Playing-Style Indices — Forcing Rate, Space Pressure, Tightness

Analysis pipeline and figure code for the paper **"Engine-Free Indices of Chess Playing
Style: Forcing Rate, Space Pressure, and Tightness across Skill and Time Pressure."**

It computes three interpretable, engine-free measures of chess playing style directly from
raw Lichess game records, and reproduces every figure in the paper.

## The three style indices
- **Forcing Rate (F)** — the share of a player's middlegame moves that are checks, captures,
  or (rare) material sacrifices.
- **Space Pressure (S)** — the number of squares a player's pieces attack in the opponent's
  half of the board.
- **Tightness (T)** — how concentrated a player's opening repertoire is, measured as
  normalized Shannon entropy over ECO opening-family codes.

## Data
All data come from the **Lichess Open Database** (https://database.lichess.org), released
under a **CC0 1.0** public-domain license. This project uses the **February 2026**
standard-rated export (`lichess_db_standard_rated_2026-02.pgn.zst`).

The raw dump is tens of gigabytes and is **not** included in this repository. Download it
from the link above and place it in `data_raw/`.

Sampling is deterministic (`RANDOM_SEED = 42`): 200 players who each have at least 150
eligible games, where both sides are rated 1000-2200 Elo, in the time controls 180+0,
300+0, 600+0, 900+0, 900+10, and 1800+0.

## Requirements
- Python 3.9 or newer
- Packages in `requirements.txt`: python-chess, zstandard, numpy, pandas, scipy, matplotlib

Install them with:

    pip install -r requirements.txt

## Reproducing the analysis
Run the scripts from the repository root, in this order:

    python sample_games.py             # 1. sample 200 players, extract their games -> data_processed/games_v1.csv
    python compute_features.py         # 2. per-game Forcing Rate (F) + Space Pressure (S) -> features_v2.csv
    python compute_tightness.py        # 3. add Tightness (T) from ECO-code Shannon entropy
    python compute_player_profiles.py  # 4. aggregate to one row per player -> player_profiles.csv
    python make_figures.py             # 5. main figures + summary tables -> figs/
    python make_figures_v2.py          #    revised figures (Fig 1-4)
    python make_figures_v3_extras.py   #    within-player quartile Fig 3 + time-pressure Fig 5
    python quick_check.py              #    optional: sanity-check every output

## Configuration
By default every script reads and writes inside this repository folder, so no setup is
needed once `data_raw/` contains the PGN dump. To point the scripts at a different data
location, set an environment variable before running:

    export CHESS_BASE_DIR=/path/to/your/data     # macOS / Linux
    set CHESS_BASE_DIR=C:\path\to\your\data      # Windows

The main analysis parameters (Elo band, minimum games, number of players, eligible time
controls, random seed) are defined at the top of `sample_games.py`.

## Repository structure

    chess-style-indices/
    |-- sample_games.py               # Stage 1: deterministic player sampling from the PGN dump
    |-- compute_features.py           # Stage 2: Forcing Rate (F) + Space Pressure (S) per game
    |-- compute_tightness.py          # Stage 3: Tightness (T) via ECO-code Shannon entropy
    |-- compute_player_profiles.py    # Stage 4: aggregate features to player level
    |-- make_figures.py               # Figures + summary tables
    |-- make_figures_v2.py            # Revised figures (Fig 1-4)
    |-- make_figures_v3_extras.py     # Within-player quartile Fig 3 + time-pressure Fig 5
    |-- quick_check.py                # Sanity checks on all outputs
    |-- requirements.txt
    |-- README.md
    |-- LICENSE
    |-- data_raw/                     # place the Lichess .zst dump here (not tracked by git)
    |-- data_processed/               # generated CSVs
    |-- figs/                         # generated figures

## Outputs
- `data_processed/` — intermediate CSVs: sampled games, per-game features, player profiles.
- `figs/` — the figures used in the paper, plus supporting summary tables.

## License
- **Code:** MIT (see `LICENSE`).
- **Data:** CC0 1.0, from the Lichess Open Database.

## Citation
If you use this code or the indices, please cite the paper:

> [Author name]. Engine-Free Indices of Chess Playing Style: Forcing Rate, Space Pressure,
> and Tightness across Skill and Time Pressure. 2026. [add journal / DOI / URL when available]
