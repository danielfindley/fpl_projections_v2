"""Interactive 'Model Architecture' tab builder for distributions.html.

Renders two tightly coupled sections inside ``#tab-architecture``:
  1. A sub-tabbed neural architecture explorer (Goals, Assists, Minutes, DefCon,
     Team / Clean Sheet, Baseline BPS, Saves & Cards) featuring Analytics-Vidhya-style
     left-to-right layered SVG schematics (stacked input feature slabs, parallel
     Transformer/GRU + Cross-Attention encoders, concatenation/flatten bar,
     fully-connected node-graph MLP head, exposure/fixture offsets, and grouped
     static + sequence feature inventories).
  2. An interactive end-to-end system pipeline SVG below it showing how FotMob
     history, FPL API availability/positions, RotoWire predicted XIs, and Pinnacle
     live match odds flow through all 11 neural ensembles into causal penalty
     allocation, team G/A reconciliation, and the correlated 20,000-trial Monte
     Carlo bonus & points simulator.

Intentionally avoids importing ``torch`` at render time so HTML generation and
unit tests stay instantaneous; ``tests/test_viz_model_samples.py`` verifies the
spec constants stay synchronized with ``src.models.neural``.
"""
from __future__ import annotations

from html import escape

from .models.minutes import (
    GK_SIXTY_GIVEN_APPEAR,
    LISTED_GK_STARTER_APPEAR,
    LISTED_STARTER_APPEAR,
    POSITION_P60_GIVEN_START,
)
from .odds import (
    DEFAULT_ASSIST_PER_TEAM_GOAL,
    DEFAULT_ATGS_WEIGHT,
    DEFAULT_GOAL_PER_TEAM_GOAL,
    DEFAULT_MARKET_WEIGHT,
    DEFAULT_PENALTY_MODEL,
    DEFAULT_RECONCILE_GAMMA,
)

# ---------------------------------------------------------------------------
# Exact production neural architecture specifications (synced with neural.py)
# ---------------------------------------------------------------------------

MODEL_ARCH_SPECS: list[dict] = [
    {
        "id": "goals",
        "label": "Goals",
        "short": "Goals",
        "accent": "#f0883e",
        "accent_soft": "rgba(240,136,62,.14)",
        "tagline": f"3-Head Non-Penalty Neural Ensemble + 6-Param Penalty Softmax + {DEFAULT_ATGS_WEIGHT:.0%} UK ATGS Blend",
        "ensemble_formula": (
            f"goals = log-blend({1-DEFAULT_ATGS_WEIGHT:.0%} Neural [npG + Pen], {DEFAULT_ATGS_WEIGHT:.0%} Power-Devigged UK ATGS)"
            "   ·   npG/90 = 0.40 e_goals + 0.40 e_single + 0.20 e_goals_rec"
        ),
        "summary": (
            "Separates open-play scoring from penalties so penalty takers do not inflate open-play xG rates. "
            "Three diverse neural architectures blend long-term mean-pooled finishing (35 matches), "
            "multi-task shared representations (20 matches), and a fast 15-match recency GRU — each using a "
            "strictly causal per-position log(team_gf / 1.36) fixture exposure offset (β_FWD ≈ 0.70, β_MID ≈ 0.69, "
            f"β_DEF ≈ 0.48). After causal penalty allocation and team reconciliation, live UK Anytime Goalscorer "
            f"(ATGS) odds are power-devigged per club to 0.95·team_gf and log-blended at {DEFAULT_ATGS_WEIGHT:.0%} "
            "while preserving each player's penalty BPS share."
        ),
        "static_box": {
            "title": "Static Features",
            "count": "120 cols (goals/rec) · 375 (single)",
            "dim_badge": "NP_GOALS_STATIC (110) + 10 Matchup",
            "scaler": "Clip 99.9% · Median · NaN · PLE-8/16",
        },
        "seq_streams": [
            {"name": "Appearances", "shape": "35×22 / 15×22", "enc": "Mean-Pool Transf. / 1L GRU", "out": "128d"},
            {"name": "Calendar", "shape": "10×7", "enc": "2L 4H Transf. / 1L GRU", "out": "128d"},
            {"name": "Team Form", "shape": "10×14", "enc": "2L 4H Transf. / 1L GRU", "out": "128d"},
            {"name": "Opp Form", "shape": "10×14", "enc": "2L 4H Transf. / 1L GRU", "out": "128d"},
        ],
        "concat_dim": "576d",
        "mlp_layers": ["256", "128", "1 / 7"],
        "output_box": {
            "title": "Rate & Fixture Offset",
            "formula": ["λ = exp(z + log(m/90)", "+ β_pos · log(GF / 1.36))"],
            "loss": ["Train: 0.25 npG + 0.75 conv·npxG", "Val: real non-penalty goals"],
            "post": f"Pen softmax + {DEFAULT_ATGS_WEIGHT:.0%} UK ATGS blend",
        },
        "submodels": [
            {"name": "e_goals (0.40)", "arch": "2L 4H Transformer · Mean Pool", "seq": "35 app · 10 cal · 10 team/opp", "cfg": "5 seeds · PLE-8 · 99.9% clip · drop 0.30"},
            {"name": "e_single (0.40)", "arch": "2L 4H Multi-Task Transformer", "seq": "20 app · 10 cal · 10 team/opp", "cfg": "3 seeds · PLE-16 · 7 shared heads"},
            {"name": "e_goals_rec (0.20)", "arch": "1L GRU Recency Encoder", "seq": "15 app · 10 cal · 10 team/opp", "cfg": "5 seeds · PLE-8 · 99.9% clip · drop 0.30"},
            {"name": "Penalty Softmax", "arch": "Causal Team MLE + 6-Param Softmax", "seq": "On-pitch Bernoulli allocation", "cfg": f"a₀={DEFAULT_PENALTY_MODEL['a0']:.4f}, b₁={DEFAULT_PENALTY_MODEL['b1']:.2f}, is_def={DEFAULT_PENALTY_MODEL['w_taker'][4]:.2f}"},
            {"name": f"UK ATGS Odds ({DEFAULT_ATGS_WEIGHT:.2f})", "arch": "Power-Devigged Live Goalscorer Blend", "seq": "UK books · sums to 0.95·team_gf", "cfg": "Log-blended post-reconcile · preserves pen BPS share"},
        ],
        "hyperparams": [
            ("d_model", "64"), ("Hidden MLP", "256 → 128"), ("Seeds", "5 + 3 + 5"),
            ("LR / WD", "3e-4 / 1e-3"), ("Dropout", "0.30 (0.15 multi)"), ("Upper Clip", "99.9% (keeps Haaland)"),
            ("Fixture Offset", "β_pos · log(GF / 1.36)"), ("UK ATGS Blend", f"{DEFAULT_ATGS_WEIGHT:.0%} power-devigged"),
        ],
        "feature_groups": [
            ("Non-Penalty Threat (Penalty-Stripped)", "NP_GOALS_STATIC strips all pen-contaminated total xG/goals columns.", [
                "npxg_per90_roll1..30", "np_goals_per90_roll1..30", "adj_npxg_per90_roll3/5/10",
                "lifetime_npxg_per90", "lifetime_np_goals_per90", "player_sos_att_roll3",
            ]),
            ("Shot Volume, Box Presence & Minutes", "Volume and role context distinguishing #9s from wingers.", [
                "shots_per90_roll1..30", "shots_on_target_per90_roll5", "big_chances_missed_per90_roll5",
                "touches_in_opposition_box", "minutes_roll5/10", "lifetime_minutes", "fpl_is_def/mid/fwd",
            ]),
            ("Matchup Priors & Opponent Defense", "Pre-match Elo & 30/90-match priors plus manager style.", [
                "match_prior_gf / match_elo_gf", "match_elo_opp_def", "match_elo_recent5_opp_def",
                "team_xga_roll30", "opp_xga_roll30", "is_home", "manager_emb_0..7",
            ]),
            ("Sequence Stream Tokens (+2: log-days & same-club)", "Right-aligned chronological history strictly before forecast_time.", [
                "App (20+2): mins, G, A, xG, npxG, xA, shots, KP, penG, box_touches, rating, home, DC, sv, fls, YC, BPS, elo_opp, ease",
                "Cal (5+2): mins, appeared, started, full90, is_home",
                "Team/Opp (12+2): G, GA, xG, xGA, SoT, KP, touches, home, elo, xG_excess",
            ]),
        ],
    },
    {
        "id": "assists",
        "label": "Assists",
        "short": "Assists",
        "accent": "#58a6ff",
        "accent_soft": "rgba(88,166,255,.14)",
        "tagline": "2-Head Creative Ensemble with Causal Per-Position Fixture Offset",
        "ensemble_formula": "assists/90 = 0.50 · e_assists (25-app Mean-Pool) + 0.50 · e_multi (20-app Multi-Task)",
        "summary": (
            "Pairs a dedicated 5-seed creative Transformer focused on xA, key passes, big chances created, "
            "crosses, and corner-taking share (25-match mean pool, 99.9% upper clip) with the 3-seed multi-task "
            "EventNet. Both heads include the causal per-position log(team_gf / 1.36) fixture offset "
            "(β_DEF ≈ 0.90, β_MID ≈ 0.71, β_FWD ≈ 0.68) so creators in smash fixtures scale properly."
        ),
        "static_box": {
            "title": "Static Features",
            "count": "149 cols (assists) · 375 (multi)",
            "dim_badge": "ASSISTS_STATIC (139) + 10 Matchup",
            "scaler": "Clip 99.9% · Median · NaN · PLE-8/raw",
        },
        "seq_streams": [
            {"name": "Appearances", "shape": "25×22 / 20×22", "enc": "Mean-Pool / Last-Tok Transf.", "out": "128d"},
            {"name": "Calendar", "shape": "10×7", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Team Form", "shape": "10×14", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Opp Form", "shape": "10×14", "enc": "2L 4H Transformer", "out": "128d"},
        ],
        "concat_dim": "576d",
        "mlp_layers": ["256", "128", "1 / 7"],
        "output_box": {
            "title": "Rate & Fixture Offset",
            "formula": ["λ = exp(z + log(m/90)", "+ β_pos · log(GF / 1.36))"],
            "loss": "Poisson Deviance (real assists)",
            "post": f"Reconciled to {DEFAULT_ASSIST_PER_TEAM_GOAL:.2f} · team_gf (γ={DEFAULT_RECONCILE_GAMMA:.2f})",
        },
        "submodels": [
            {"name": "e_assists (0.50)", "arch": "2L 4H Transformer · Mean Pool", "seq": "25 app · 10 cal · 10 team/opp", "cfg": "5 seeds · PLE-8 · 99.9% clip · drop 0.30"},
            {"name": "e_multi (0.50)", "arch": "2L 4H Multi-Task Transformer", "seq": "20 app · 10 cal · 10 team/opp", "cfg": "3 seeds · raw scaled · 7 shared heads"},
        ],
        "hyperparams": [
            ("d_model", "64"), ("Hidden MLP", "256 → 128"), ("Seeds", "5 + 3"),
            ("LR / WD", "3e-4 / 1e-3"), ("Dropout", "0.30 / 0.15"), ("Upper Clip", "99.9%"),
            ("Fixture Offset", "β_pos · log(GF / 1.36)"), ("Reconcile Target", f"{DEFAULT_ASSIST_PER_TEAM_GOAL:.2f} × team_gf"),
        ],
        "feature_groups": [
            ("Playmaking & Chance Creation", "Schedule-adjusted and rolling xA / key-pass rates.", [
                "xa_per90_roll1..30", "assists_per90_roll1..30", "adj_xa_per90_roll3/5/10",
                "lifetime_xa_per90", "lifetime_assists_per90", "key_passes_per90_roll1..30",
                "big_chances_created_per90_roll5",
            ]),
            ("Set Pieces & Crossing Delivery", "Separates corner takers and overlapping fullbacks.", [
                "accurate_crosses_per90_roll5", "corners_per90_roll10/30", "corner_share_roll30",
                "passes_into_final_third_per90_roll5", "successful_dribbles_per90_roll5",
            ]),
            ("Team Attack & Opponent Context", "Pre-match Elo & rolling fixture strength.", [
                "match_prior_gf / match_elo_gf", "match_elo_opp_def", "player_sos_att_roll3",
                "team_xga_roll30", "opp_xga_roll30", "is_home", "fpl_is_def/mid/fwd",
            ]),
            ("Sequence Stream Tokens (+2: log-days & same-club)", "Same 4-stream chronological history as Goals.", [
                "App (20+2): mins, assists, xA, key_passes, shots, xG, box_touches, rating, elo_opp, ease...",
                "Cal (5+2): mins, appeared, started, full90, is_home",
                "Team/Opp (12+2): goals, xG, SoT, key_passes, touches, elo, xG_excess...",
            ]),
        ],
    },
    {
        "id": "minutes",
        "label": "Minutes",
        "short": "Minutes",
        "accent": "#3fb950",
        "accent_soft": "rgba(63,185,80,.14)",
        "tagline": "MinutesNet (Wide GRU) + GridMinutesNet (3-Class Calendar Transformer) + RotoWire",
        "ensemble_formula": "P(60+|app) = 0.50 · MinutesNet + 0.50 · GridMinutesNet   →   Blended with RotoWire (w=0.70) & FPL Availability",
        "summary": (
            "Two complementary architectures predict the full 3-state playing-time distribution {DNP, 1–59', 60+}. "
            "MinutesNet trains two 5-seed GRUs on all played matches (one BCE classifier for P(60+|appears), "
            "one dual Huber regressor for starter 60–90' and sub 1–59' minutes) using wide 53-stat match tokens "
            "and a 30-player same-club Squad Competition stream. GridMinutesNet trains on every eligible fixture "
            "(including unused bench/DNP rows) for calibrated P(appear) and P(60+)."
        ),
        "static_box": {
            "title": "Static + Rest + Matchup",
            "count": "379 cols (Minutes) · 33 (Grid)",
            "dim_badge": "PLAYER_STATIC (365) + 4 Rest + 10 Matchup",
            "scaler": "Clip 99.5% · Median · NaN · PLE-8",
        },
        "seq_streams": [
            {"name": "Wide Apps", "shape": "20×55", "enc": "1L GRU (Min) / 2L Transf.", "out": "128d"},
            {"name": "Calendar", "shape": "20×7", "enc": "1L GRU / 2L 4H Transf.", "out": "128d"},
            {"name": "Squad Comp.", "shape": "30×17", "enc": "1L GRU / 2L 4H Transf.", "out": "128d"},
        ],
        "concat_dim": "448d",
        "mlp_layers": ["256", "128", "3"],
        "output_box": {
            "title": "3-State Distribution",
            "formula": ["P(60+) = σ(z₀)", "start = 60+30σ(z₁) · sub = 1+58σ(z₂)"],
            "loss": ["BCE (p60) · Huber δ=10 (start/sub)", "3-Class CE (GridMinutesNet)"],
            "post": f"RotoWire w=0.70 · {LISTED_STARTER_APPEAR:.2f}/{LISTED_GK_STARTER_APPEAR:.2f} floor · Avail",
        },
        "submodels": [
            {"name": "MinutesNet — P(60+)", "arch": "1L GRU + Cross-Attn (BCE only)", "seq": "20 wide app · 20 cal · 30 squad", "cfg": "5 seeds · PLE-8 · drop 0.30 · wd 1e-3"},
            {"name": "MinutesNet — Reg", "arch": "1L GRU + Cross-Attn (Huber δ=10)", "seq": "20 wide app · 20 cal · 30 squad", "cfg": "5 seeds · separate start (60–90) & sub (1–59) heads"},
            {"name": "GridMinutesNet", "arch": "2L 4H Transformer · 3-Class Softmax", "seq": "20 app · 20 cal · 30 squad", "cfg": "3 seeds · trained on all eligible DNP + played fixtures"},
            {"name": "RotoWire + FPL Layer", "arch": "Post-hoc Feed Fusion & Nailed Guard", "seq": "220 predicted starters + injury flags", "cfg": f"w=0.70 · floor {LISTED_STARTER_APPEAR:.2f} ({LISTED_GK_STARTER_APPEAR:.2f} GK) · GK/DEF/FWD guard"},
        ],
        "hyperparams": [
            ("d_model", "64"), ("Hidden MLP", "256 → 128"), ("Seeds", "5 + 5 + 3"),
            ("Squad Stream", "Top 30 teammates"), ("Rest Features", "4 (team/player/excess)"),
            ("Lineup Weight", "0.70 (RotoWire)"), ("Starter Floor", f"{LISTED_STARTER_APPEAR:.2f} ({LISTED_GK_STARTER_APPEAR:.2f} GK)"),
            ("Pos P(60+|start)", f"GK {POSITION_P60_GIVEN_START['GK']} · DEF {POSITION_P60_GIVEN_START['DEF']} · M/F {POSITION_P60_GIVEN_START['FWD']}"),
        ],
        "feature_groups": [
            ("Calendar-Aware Playing Time", "Missed gameweeks count as 0 so injured players don't look nailed.", [
                "last_minutes", "minutes_roll1..10", "starter_rate_roll1..10", "full90_rate_roll1..10",
                "starter_score", "gw_gap_since_last_appearance", "current_season_mins_per_app", "lifetime_mins_per_app",
            ]),
            ("Rest, Return-from-Absence & Manager Rotation", "Distinguishes season openers from injury spells and manager rotation.", [
                "rest_team", "rest_player", "rest_excess", "season_opener",
                "manager_emb_0..7 (subs made, top-11 concentration, minutes entropy)",
            ]),
            ("Squad Competition Stream (30 Teammates)", "Sorted by recent minutes with same-position flag so rivals register directly.", [
                "is_gk/def/mid/fwd", "same_position_flag", "last_minutes", "last_was_starter",
                "gw_gap_since_last_appearance", "minutes_roll1/3/5/10", "starter_rate_roll3/5/10", "full90_rate_roll5",
            ]),
            ("Wide Appearance Tokens (53 + 2)", "Full FotMob match box score fed into MinutesNet's GRU.", [
                "Core 20: mins, G, A, xG, npxG, xA, shots, KP, box_touches, rating, DC, saves, fouls, YC, BPS...",
                "Wide +33: passes, crosses, dribbles, tackles, clearances, duels, fouls won, saves_in_box, red_cards...",
            ]),
        ],
    },
    {
        "id": "defcon",
        "label": "DefCon",
        "short": "DefCon",
        "accent": "#d2a8ff",
        "accent_soft": "rgba(210,168,255,.14)",
        "tagline": "2-Head Defensive Contribution Ensemble + Causal Regime Scale + Negative Binomial CDF",
        "ensemble_formula": "defcon/90 = 0.50 · (e_defcon + e_single) × regime_scale[pos]   →   NB(μ, r ≈ 21) for P(≥10 DEF / ≥12 MID)",
        "summary": (
            "Predicts FPL Defensive Contributions (CBIT = Clearances + Blocks + Interceptions + Tackles for DEF, "
            "threshold ≥10; CBIRT = CBIT + Recoveries for MID, threshold ≥12). Trained strictly from 2023/24+ "
            "to respect Opta counting drift, with a causal post-2025/26 scale factor and Negative Binomial dispersion "
            "r estimated from out-of-sample early-stopped validation residuals (60+ starters) to capture overdispersion."
        ),
        "static_box": {
            "title": "Static Features",
            "count": "375 cols (365 Static + 10 Matchup)",
            "dim_badge": "PLAYER_STATIC (365) + 10 Matchup",
            "scaler": "Clip 99.5% · Median · NaN · PLE-16",
        },
        "seq_streams": [
            {"name": "Appearances", "shape": "20×22", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Calendar", "shape": "10×7", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Team Form", "shape": "10×14", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Opp Form", "shape": "10×14", "enc": "2L 4H Transformer", "out": "128d"},
        ],
        "concat_dim": "576d",
        "mlp_layers": ["256", "128", "1 / 7"],
        "output_box": {
            "title": "Count Rate & NB Tail",
            "formula": "μ = exp(z + log(m/90)) · scale[pos]",
            "loss": "Poisson Deviance (2023/24+ DEF/MID)",
            "post": "NB(r ≈ 21) → +2 pts (DEF≥10, MID≥12)",
        },
        "submodels": [
            {"name": "e_defcon (0.50)", "arch": "2L 4H Dedicated Transformer", "seq": "20 app · 10 cal · 10 team/opp", "cfg": "3 seeds · PLE-16 · 2023/24+ DEF/MID only"},
            {"name": "e_single (0.50)", "arch": "2L 4H Multi-Task Transformer", "seq": "20 app · 10 cal · 10 team/opp", "cfg": "3 seeds · PLE-16 · shared defensive context"},
            {"name": "NB Dispersion & Scale", "arch": "OOS Validation Pearson MoM + Regime Scale", "seq": "60+ min early-stopped residuals", "cfg": "r ≈ 18–21 (var/mean ≈ 1.4×) · post-25/26 scale"},
        ],
        "hyperparams": [
            ("d_model", "64"), ("Hidden MLP", "256 → 128"), ("Seeds", "3 + 3"),
            ("PLE Bins", "16"), ("Train Cutoff", "2023/2024+"), ("Thresholds", "DEF ≥ 10 · MID ≥ 12"),
            ("Distribution", "Negative Binomial (r ≈ 21)"), ("FPL Parity", "97.6% exact vs Official FPL"),
        ],
        "feature_groups": [
            ("Defensive Action Rates & Threshold History", "Rolling total DefCon plus every individual Opta component.", [
                "defcon_per90_roll1..10", "defcon_roll1..10", "hit_threshold_roll1..10",
                "clearances_per90_roll1..10", "blocks_per90_roll1..10", "interceptions_per90_roll1..10",
                "tackles_per90_roll1..10", "recoveries_per90_roll1..10", "lifetime_defcon_per90",
            ]),
            ("Opponent Pressure & Matchup Volume", "Underdogs facing high-xG attacks accumulate far more clearances.", [
                "opp_xg_roll1..10", "opp_goals_roll1..10", "defcon_x_opp_xg",
                "match_prior_ga / match_elo_ga", "match_elo_opp_att", "match_elo_recent5_opp_att", "is_home",
            ]),
            ("Role & Manager System", "FPL-first position resolution with FotMob historical fallback.", [
                "defcon_is_def / defcon_is_mid", "fpl_is_def/mid/fwd", "defcon_trend",
                "manager_emb_0..7", "minutes_roll5/10", "lifetime_minutes",
            ]),
            ("Sequence Stream Tokens (+2: log-days & same-club)", "Captures recent defensive surges and team-level pressure.", [
                "App (20+2): defcon, minutes, elo_opp_att, is_home, bps_target...",
                "Team/Opp (12+2): xG, xGA, shots_on_target, key_passes, touches, team_xga_excess...",
            ]),
        ],
    },
    {
        "id": "team",
        "label": "Team / Clean Sheet",
        "short": "Team / CS",
        "accent": "#7fdbca",
        "accent_soft": "rgba(127,219,202,.14)",
        "tagline": "10-Seed TeamNet Transformer + 65% Live Pinnacle Market Odds Blend",
        "ensemble_formula": "λ_GA = 0.35 · TeamNet(10 seeds) + 0.65 · Pinnacle_Odds   →   P(CS) = exp(−λ_GA) & pred_team_goals = opp λ_GA",
        "summary": (
            "Team-side Poisson neural network predicting expected goals conceded (λ_GA) around a shift-safe "
            "30/90-match matchup prior offset. Reads 20-match own-team and opponent sequence histories plus 119 "
            "static Elo & rolling xG/xGA features. At inference, blends 65% with de-vigged Dixon-Coles Pinnacle "
            "match odds (and supplies pred_team_goals upstream to Goals, Assists, Penalty Allocation, and the Simulator)."
        ),
        "static_box": {
            "title": "Team Static & Elo",
            "count": "119 cols (TEAM_STATIC)",
            "dim_badge": "CleanSheet + Elo + Matchup Prior",
            "scaler": "Clip 99.5% · Median · NaN (no PLE)",
        },
        "seq_streams": [
            {"name": "Own Team", "shape": "20×14", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Opponent", "shape": "20×14", "enc": "2L 4H Transformer", "out": "128d"},
        ],
        "concat_dim": "320d",
        "mlp_layers": ["256", "128", "1"],
        "output_box": {
            "title": "Goals Conceded & Odds Blend",
            "formula": ["λ_GA = 0.35 · exp(z + log(prior_λ))", "+ 0.65 · λ_Pinnacle"],
            "loss": "Poisson Deviance (goals_conceded)",
            "post": "P(CS) = exp(−λ_GA) · GF = opp λ_GA",
        },
        "submodels": [
            {"name": "TeamNet (0.35)", "arch": "2L 4H Dual-Stream Transformer", "seq": "20 own team · 20 opponent matches", "cfg": "10 seeds · log(prior_λ) offset · lr 3e-4"},
            {"name": f"Pinnacle Odds ({DEFAULT_MARKET_WEIGHT:.2f})", "arch": "Dixon-Coles De-Vig Solver", "seq": "Live 1X2 + Over/Under 2.5 totals", "cfg": "The Odds API (Pinnacle) · football-data fallback"},
        ],
        "hyperparams": [
            ("d_model", "64"), ("Hidden MLP", "256 → 128"), ("Seeds", "10"),
            ("LR / WD", "3e-4 / 1e-4"), ("Dropout", "0.15"), ("Seq Length", "20 own + 20 opp"),
            ("Prior Offset", "30/90-match + Elo"), ("Market Weight", f"{DEFAULT_MARKET_WEIGHT:.0%} Pinnacle / {1-DEFAULT_MARKET_WEIGHT:.0%} Net"),
        ],
        "feature_groups": [
            ("30/90-Match Matchup Priors & Elo Ratings", "Multiplicative attack × defense baseline with league home advantage.", [
                "prior_lambda (base log-offset)", "elo_lambda", "elo_team_att / elo_team_def",
                "elo_opp_att / elo_opp_def", "elo_recent5_opp_att / elo_recent5_opp_def",
            ]),
            ("Defensive & Attacking Rolling Form", "Rolling team xGA, conceded, shots allowed, and opponent xG.", [
                "team_conceded_roll1..10", "team_xga_roll1..10", "team_cs_rate_roll5/10",
                "opp_xg_roll1..10", "opp_goals_roll1..10", "xga_x_opp_xg_roll1..10", "is_home",
            ]),
            ("Team Sequence Tokens (12 + 2)", "Last 20 matches for both defending club and attacking opponent.", [
                "goals, goals_conceded, xg, xga, shots_on_target, key_passes",
                "touches, is_home, elo_opp_def, elo_opp_att, team_xg_excess, team_xga_excess",
            ]),
        ],
    },
    {
        "id": "bps",
        "label": "Baseline BPS",
        "short": "BPS",
        "accent": "#e3b341",
        "accent_soft": "rgba(227,179,65,.14)",
        "tagline": "Dedicated 5-Seed Baseline-BPS Net (Official 2026/27 FPL Targets 5× Weighted)",
        "ensemble_formula": "baseline_bps/90 = e_bps (5 seeds, PLE-8)   →   + Simulated Event BPS inside each match trial → 3/2/1 Bonus",
        "summary": (
            "Isolates non-event baseline BPS (passing accuracy, dribbles, recoveries, clearances, tackles, "
            "cbi, fouls won, offsides — everything EXCEPT goals, assists, clean sheets, goals conceded, saves, "
            "and cards) from multi-task gradient interference. Trained with 5× sample weight on authoritative "
            "2026/27 official FPL BPS minus discrete events (using official FPL CS/GC rules) and 1× on historical proxy."
        ),
        "static_box": {
            "title": "Static Features",
            "count": "375 cols (365 Static + 10 Matchup)",
            "dim_badge": "PLAYER_STATIC (365) + 10 Matchup",
            "scaler": "Clip 99.5% · Median · NaN · PLE-8",
        },
        "seq_streams": [
            {"name": "Appearances", "shape": "20×22", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Calendar", "shape": "10×7", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Team Form", "shape": "10×14", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Opp Form", "shape": "10×14", "enc": "2L 4H Transformer", "out": "128d"},
        ],
        "concat_dim": "576d",
        "mlp_layers": ["256", "128", "1"],
        "output_box": {
            "title": "Baseline BPS / 90",
            "formula": "baseline_bps/90 = 10 · z",
            "loss": ["Weighted MSE (60+ mins)", "5× Official 26/27 FPL · 1× Proxy"],
            "post": "Ranked per match in 20k MC → 3/2/1",
        },
        "submodels": [
            {"name": "e_bps (1.00)", "arch": "2L 4H Dedicated Transformer", "seq": "20 app · 10 cal · 10 team/opp", "cfg": "5 seeds · PLE-8 · drop 0.30 · wd 1e-3 · refit"},
            {"name": "Match BPS Simulator", "arch": "Correlated Per-Match BPS Ranking", "seq": "20,000 draws per fixture", "cfg": "Adds open-play G (+24/18/12), pen (+12), A (+9), CS (+12), saves (+2/+3)"},
        ],
        "hyperparams": [
            ("d_model", "64"), ("Hidden MLP", "256 → 128"), ("Seeds", "5"),
            ("LR / WD", "3e-4 / 1e-3"), ("Dropout", "0.30"), ("PLE Bins", "8"),
            ("Target Weight", "5× Official FPL / 1× Proxy"), ("Simulation", "Exact match-level ties & ranks"),
        ],
        "feature_groups": [
            ("BPS Component Per-90 Rates", "Direct FotMob precursors to official Opta BPS scoring.", [
                "accurate_passes_per90_roll5", "passes_attempted_per90_roll5", "accurate_crosses_per90_roll5",
                "successful_dribbles_per90_roll5", "big_chances_created_per90_roll5", "big_chances_missed_per90_roll5",
                "was_fouled_per90_roll5", "offsides_per90_roll5", "clearance_off_the_line_per90_roll10",
            ]),
            ("Defensive & GK BPS Drivers", "Tackles (1×), interceptions, clearances, recoveries, and box saves.", [
                "tackles_per90_roll1..10", "clearances_per90_roll1..10", "interceptions_per90_roll1..10",
                "recoveries_per90_roll1..10", "saves_inside_box_per90_roll5", "error_led_to_goal_per90_roll10",
            ]),
            ("Match & Positional Context", "Baseline BPS differs sharply across CBs, deep mids, wingers, and #9s.", [
                "fpl_is_def/mid/fwd", "is_gk/def/mid/fwd", "match_prior_gf / match_prior_ga",
                "team_xga_roll30", "opp_xga_roll30", "is_home", "bps_target in App tokens",
            ]),
        ],
    },
    {
        "id": "saves_cards",
        "label": "Saves & Cards",
        "short": "Saves/Cards",
        "accent": "#f78166",
        "accent_soft": "rgba(247,129,102,.14)",
        "tagline": "GK-Only Saves Transformer (5 Seeds) + Multi-Task Fouls & Yellow Cards (3 Seeds)",
        "ensemble_formula": "saves/90 = e_saves (GK only)   ·   P(YC) = 1 − exp(−λ_yc·m/90)   ·   P(RC) = fouls/90 · (m/90) · RED_PER_FOUL",
        "summary": (
            "Goalkeeper saves use a dedicated 5-seed Transformer trained exclusively on GK appearances (with "
            "inside_box_save_share_roll5 splitting simulated saves into +3 inside-box vs +2 outside-box BPS). "
            "Fouls committed and yellow-card hazard come from the 3-seed multi-task EventNet, with yellow cards "
            "modeled as a Bernoulli survival probability over played minutes."
        ),
        "static_box": {
            "title": "Static Features",
            "count": "375 cols (365 Static + 10 Matchup)",
            "dim_badge": "PLAYER_STATIC (365) + 10 Matchup",
            "scaler": "Clip 99.5% · Median · NaN (raw)",
        },
        "seq_streams": [
            {"name": "Appearances", "shape": "20×22", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Calendar", "shape": "10×7", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Team Form", "shape": "10×14", "enc": "2L 4H Transformer", "out": "128d"},
            {"name": "Opp Form", "shape": "10×14", "enc": "2L 4H Transformer", "out": "128d"},
        ],
        "concat_dim": "576d",
        "mlp_layers": ["256", "128", "1 / 7"],
        "output_box": {
            "title": "Saves, Yellows & Reds",
            "formula": ["sv ~ Pois(λ_sv · m/90)", "P(YC) = 1 − exp(−λ_yc · m/90)"],
            "loss": ["Poisson Dev (saves, fouls)", "Survival BCE (yellow cards)"],
            "post": "+1 pt / 3 saves · −1 YC · −3 RC",
        },
        "submodels": [
            {"name": "e_saves (GK only)", "arch": "2L 4H Dedicated Transformer", "seq": "20 app · 10 cal · 10 team/opp", "cfg": "5 seeds · masked to is_gk==1 · Poisson deviance"},
            {"name": "e_multi (Fouls / YC)", "arch": "2L 4H Multi-Task Transformer", "seq": "20 app · 10 cal · 10 team/opp", "cfg": "3 seeds · survival BCE on carded seasons"},
        ],
        "hyperparams": [
            ("d_model", "64"), ("Hidden MLP", "256 → 128"), ("Seeds", "5 (saves) · 3 (cards)"),
            ("LR / WD", "3e-4 / 1e-4"), ("Dropout", "0.15"), ("Saves Mask", "is_gk == 1 only"),
            ("Save BPS Split", "inside_box_save_share_roll5"), ("Red Cards", "fouls/90 × RED_PER_FOUL"),
        ],
        "feature_groups": [
            ("Goalkeeper Shot-Stopping Profile", "Shot volume faced, xGOT, and rolling save rates.", [
                "saves_per90_roll1..10", "lifetime_saves_per90", "xgot_faced_per90_roll1..10",
                "saves_inside_box_per90_roll5", "inside_box_save_share_roll5", "saved_penalties_per90_roll10",
            ]),
            ("Discipline & Card Hazard", "Rolling fouls, yellow-card rates, and opponent pressure.", [
                "fouls_committed_per90_roll1..10", "lifetime_fouls_committed_per90",
                "lifetime_yellow_cards_per90", "tackles_per90_roll1..10", "dribbled_past_per90",
            ]),
            ("Fixture & Team Pressure Context", "Shots faced scale with opponent attack strength and venue.", [
                "match_prior_ga / match_elo_ga", "match_elo_opp_att", "opp_xg_roll1..10",
                "team_xga_roll30", "is_home", "is_gk / fpl_is_def/mid/fwd",
            ]),
        ],
    },
]


# ---------------------------------------------------------------------------
# SVG Builders — Analytics-Vidhya-style layered NN schematics + full pipeline
# ---------------------------------------------------------------------------

def _svg_lines(val) -> list[str]:
    return list(val) if isinstance(val, (list, tuple)) else [str(val)]


def _build_nn_svg(spec: dict) -> str:
    """Build a crisp left-to-right layered neural architecture SVG for one model tab."""
    accent = spec["accent"]
    streams = spec["seq_streams"]
    n_seq = len(streams)
    static = spec["static_box"]
    out = spec["output_box"]
    mlp = spec["mlp_layers"]
    gid = spec["id"]

    # Generous 1160x404 canvas so every static/encoder/formula label has clean padding
    W = 1160
    H = 404

    st_y, st_h = 44, 76
    st_cy = st_y + st_h / 2

    seq_top = 140
    seq_bot = 342
    gap = 10
    seq_h = min(46, (seq_bot - seq_top - gap * (n_seq - 1)) / max(n_seq, 1))
    total_seq_h = n_seq * seq_h + (n_seq - 1) * gap
    seq_start_y = seq_top + (seq_bot - seq_top - total_seq_h) / 2

    parts: list[str] = [
        f'<svg class="arch-svg" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(spec["label"])} neural architecture diagram">',
        "<defs>",
        f'  <marker id="arr-{gid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#6e7681"/></marker>',
        f'  <marker id="arr-acc-{gid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{accent}"/></marker>',
        f'  <linearGradient id="slab-{gid}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{accent}" stop-opacity="0.24"/>'
        f'<stop offset="100%" stop-color="{accent}" stop-opacity="0.06"/></linearGradient>',
        "</defs>",
        # Subtle stage background zones
        '<rect x="10" y="18" width="244" height="338" rx="10" fill="#161b22" stroke="#21262d" stroke-dasharray="4 3"/>',
        '<rect x="268" y="18" width="298" height="338" rx="10" fill="#161b22" stroke="#21262d" stroke-dasharray="4 3"/>',
        '<rect x="580" y="18" width="256" height="338" rx="10" fill="#161b22" stroke="#21262d" stroke-dasharray="4 3"/>',
        '<rect x="850" y="18" width="300" height="338" rx="10" fill="#161b22" stroke="#21262d" stroke-dasharray="4 3"/>',
        # Stage headers
        '<text x="132" y="34" text-anchor="middle" fill="#8b949e" font-size="10" font-weight="700" letter-spacing="0.9">1 · INPUT TENSORS</text>',
        '<text x="417" y="34" text-anchor="middle" fill="#8b949e" font-size="10" font-weight="700" letter-spacing="0.9">2 · DUAL-STREAM ENCODERS</text>',
        '<text x="708" y="34" text-anchor="middle" fill="#8b949e" font-size="10" font-weight="700" letter-spacing="0.9">3 · FUSION &amp; DENSE HEAD</text>',
        '<text x="1000" y="34" text-anchor="middle" fill="#8b949e" font-size="10" font-weight="700" letter-spacing="0.9">4 · OFFSET &amp; OUTPUT</text>',
    ]

    # --- Stage 1A: Stacked 3D-style Static Feature Slab ---
    sx, sw = 22, 214
    parts.append(f'<rect x="{sx+8}" y="{st_y+6}" width="{sw}" height="{st_h}" rx="7" fill="#0d1117" stroke="#30363d"/>')
    parts.append(f'<rect x="{sx+4}" y="{st_y+3}" width="{sw}" height="{st_h}" rx="7" fill="#131922" stroke="#30363d"/>')
    parts.append(f'<rect x="{sx}" y="{st_y}" width="{sw}" height="{st_h}" rx="7" fill="url(#slab-{gid})" stroke="{accent}" stroke-width="1.4"/>')
    parts.append(f'<text x="{sx+10}" y="{st_y+19}" fill="#e6edf3" font-size="11.2" font-weight="700">{escape(static["title"])}</text>')
    parts.append(f'<text x="{sx+10}" y="{st_y+36}" fill="{accent}" font-size="9.6" font-weight="600">{escape(static["count"])}</text>')
    parts.append(f'<text x="{sx+10}" y="{st_y+51}" fill="#8b949e" font-size="8.6">{escape(static["dim_badge"])}</text>')
    parts.append(f'<text x="{sx+10}" y="{st_y+66}" fill="#8b949e" font-size="8.5">{escape(static["scaler"])}</text>')

    # --- Stage 2A: Static MLP Encoder -> Query q (64d) ---
    ex1, ew1 = 282, 172
    parts.append(f'<line x1="{sx+sw+8}" y1="{st_cy}" x2="{ex1-3}" y2="{st_cy}" stroke="#6e7681" stroke-width="1.4" marker-end="url(#arr-{gid})"/>')
    parts.append(f'<rect x="{ex1}" y="{st_y+4}" width="{ew1}" height="{st_h-8}" rx="7" fill="#1c2330" stroke="{accent}" stroke-width="1.3"/>')
    parts.append(f'<text x="{ex1+ew1/2}" y="{st_y+23}" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">Static MLP</text>')
    parts.append(f'<text x="{ex1+ew1/2}" y="{st_y+40}" text-anchor="middle" fill="#c9d1d9" font-size="9.5">Linear(N→256) + GELU</text>')
    parts.append(f'<text x="{ex1+ew1/2}" y="{st_y+56}" text-anchor="middle" fill="#8b949e" font-size="9.1">Drop · Linear(256→64) · LN</text>')

    qx, qw = 478, 76
    parts.append(f'<line x1="{ex1+ew1}" y1="{st_cy}" x2="{qx-3}" y2="{st_cy}" stroke="{accent}" stroke-width="1.5" marker-end="url(#arr-acc-{gid})"/>')
    parts.append(f'<rect x="{qx}" y="{st_y+14}" width="{qw}" height="{st_h-28}" rx="18" fill="url(#slab-{gid})" stroke="{accent}" stroke-width="1.5"/>')
    parts.append(f'<text x="{qx+qw/2}" y="{st_cy-2}" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">Query q</text>')
    parts.append(f'<text x="{qx+qw/2}" y="{st_cy+12}" text-anchor="middle" fill="{accent}" font-size="9.5" font-weight="600">ℝ⁶⁴</text>')

    # Concatenation / Flatten vertical bar (Stage 3 left)
    fx, fw, fy, fh = 594, 36, 50, 290
    parts.append(f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="6" fill="url(#slab-{gid})" stroke="{accent}" stroke-width="1.5"/>')
    parts.append(f'<text x="{fx+fw/2}" y="{fy+fh/2}" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700" transform="rotate(-90 {fx+fw/2} {fy+fh/2})">CONCAT · {escape(spec["concat_dim"])}</text>')
    parts.append(f'<line x1="{qx+qw}" y1="{st_cy}" x2="{fx-3}" y2="{st_cy}" stroke="{accent}" stroke-width="1.5" marker-end="url(#arr-acc-{gid})"/>')

    # --- Stage 1B & 2B: Sequence Tensor Stacks -> SeqEncoders + Cross-Attention ---
    bus_x = qx + qw / 2
    last_seq_cy = seq_start_y + (n_seq - 1) * (seq_h + gap) + seq_h / 2
    parts.append(f'<line x1="{bus_x}" y1="{st_y+st_h-14}" x2="{bus_x}" y2="{last_seq_cy}" stroke="{accent}" stroke-width="1.1" stroke-dasharray="3 3" opacity="0.75"/>')
    parts.append(f'<text x="{bus_x-4}" y="{st_y+st_h+6}" text-anchor="end" fill="{accent}" font-size="8.4" font-weight="600">q cross-attn</text>')

    for idx, st in enumerate(streams):
        y = seq_start_y + idx * (seq_h + gap)
        cy = y + seq_h / 2
        parts.append(f'<rect x="{sx+6}" y="{y+4}" width="{sw}" height="{seq_h-4}" rx="5" fill="#0d1117" stroke="#30363d"/>')
        parts.append(f'<rect x="{sx+3}" y="{y+2}" width="{sw}" height="{seq_h-4}" rx="5" fill="#131922" stroke="#30363d"/>')
        parts.append(f'<rect x="{sx}" y="{y}" width="{sw}" height="{seq_h-4}" rx="5" fill="#1c2128" stroke="#388bfd" stroke-opacity="0.65" stroke-width="1.1"/>')
        parts.append(f'<text x="{sx+10}" y="{cy-2}" fill="#e6edf3" font-size="10.5" font-weight="700">{escape(st["name"])}</text>')
        parts.append(f'<text x="{sx+sw-10}" y="{cy-2}" text-anchor="end" fill="#79c0ff" font-size="9.5" font-weight="600">[{escape(st["shape"])}]</text>')
        parts.append(f'<text x="{sx+10}" y="{cy+11}" fill="#8b949e" font-size="8.5">TokenScaler · Linear(F→64)</text>')

        parts.append(f'<line x1="{sx+sw+6}" y1="{cy}" x2="{ex1-3}" y2="{cy}" stroke="#6e7681" stroke-width="1.3" marker-end="url(#arr-{gid})"/>')
        parts.append(f'<rect x="{ex1}" y="{y}" width="{ew1}" height="{seq_h-4}" rx="6" fill="#192231" stroke="#58a6ff" stroke-opacity="0.75" stroke-width="1.1"/>')
        parts.append(f'<text x="{ex1+ew1/2}" y="{cy-2}" text-anchor="middle" fill="#e6edf3" font-size="9.8" font-weight="700">{escape(st["enc"])}</text>')
        parts.append(f'<text x="{ex1+ew1/2}" y="{cy+11}" text-anchor="middle" fill="#8b949e" font-size="8.6">LN + MHA(q) ‖ Pool</text>')

        parts.append(f'<line x1="{ex1+ew1}" y1="{cy}" x2="{qx-3}" y2="{cy}" stroke="#6e7681" stroke-width="1.2" marker-end="url(#arr-{gid})"/>')
        parts.append(f'<rect x="{qx}" y="{y+4}" width="{qw}" height="{seq_h-12}" rx="5" fill="#161b22" stroke="#58a6ff" stroke-opacity="0.6"/>')
        parts.append(f'<text x="{qx+qw/2}" y="{cy+2}" text-anchor="middle" fill="#79c0ff" font-size="9.5" font-weight="700">Attn·{escape(st["out"])}</text>')
        parts.append(f'<line x1="{qx+qw}" y1="{cy}" x2="{fx-3}" y2="{cy}" stroke="#6e7681" stroke-width="1.3" marker-end="url(#arr-{gid})"/>')

    # --- Stage 3B: Classic Fully-Connected Neural Node Columns ---
    col_xs = [670, 734, 796]
    col_counts = [7, 5, 3]
    col_labels = [f"FC {mlp[0]}", f"FC {mlp[1]}", f"Out {mlp[2]}"]
    col_sub = ["GELU·Drop", "GELU", "Logits z"]
    node_pts: list[list[tuple[float, float]]] = []
    for cx, cnt in zip(col_xs, col_counts):
        span = 224 if cnt == 7 else (162 if cnt == 5 else 90)
        top_y = 192 - span / 2
        step = span / max(cnt - 1, 1)
        node_pts.append([(cx, top_y + j * step) for j in range(cnt)])

    for (_, ny) in node_pts[0]:
        parts.append(f'<line x1="{fx+fw}" y1="{ny}" x2="{col_xs[0]-10}" y2="{ny}" stroke="#30363d" stroke-width="1"/>')
    for c_idx in range(len(node_pts) - 1):
        for x1, y1 in node_pts[c_idx]:
            for x2, y2 in node_pts[c_idx + 1]:
                parts.append(f'<line x1="{x1+8}" y1="{y1}" x2="{x2-8}" y2="{y2}" stroke="{accent}" stroke-opacity="0.18" stroke-width="0.9"/>')
    for c_idx, pts in enumerate(node_pts):
        is_last = c_idx == len(node_pts) - 1
        for x, y in pts:
            fill = accent if is_last else "#1f2937"
            stroke = "#fff" if is_last else accent
            r = 7.5 if is_last else 6.5
            parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
        parts.append(f'<text x="{col_xs[c_idx]}" y="328" text-anchor="middle" fill="#e6edf3" font-size="9.5" font-weight="700">{escape(col_labels[c_idx])}</text>')
        parts.append(f'<text x="{col_xs[c_idx]}" y="342" text-anchor="middle" fill="#8b949e" font-size="8.4">{escape(col_sub[c_idx])}</text>')

    # --- Stage 4: Exposure Offset, Activation & Ensemble Output Box ---
    ox, ow, oy, oh = 864, 272, 56, 272
    parts.append(f'<line x1="{col_xs[-1]+10}" y1="192" x2="{ox-4}" y2="192" stroke="{accent}" stroke-width="1.8" marker-end="url(#arr-acc-{gid})"/>')
    parts.append(f'<rect x="{ox+6}" y="{oy+6}" width="{ow}" height="{oh}" rx="9" fill="#0d1117" stroke="#30363d"/>')
    parts.append(f'<rect x="{ox}" y="{oy}" width="{ow}" height="{oh}" rx="9" fill="url(#slab-{gid})" stroke="{accent}" stroke-width="1.6"/>')
    parts.append(f'<text x="{ox+ow/2}" y="{oy+24}" text-anchor="middle" fill="#e6edf3" font-size="12" font-weight="700">{escape(out["title"])}</text>')

    def _pill(py: float, ph: float, header: str, lines: list[str], color: str, fs: float, fw: str = "600", sub: str | None = None, border: str = "#30363d", border_op: str = "1"):
        parts.append(f'<rect x="{ox+10}" y="{py}" width="{ow-20}" height="{ph}" rx="6" fill="#0d1117" stroke="{border}" stroke-opacity="{border_op}"/>')
        parts.append(f'<text x="{ox+ow/2}" y="{py+16}" text-anchor="middle" fill="#8b949e" font-size="8.4" font-weight="600" letter-spacing="0.4">{escape(header)}</text>')
        if len(lines) == 1:
            ly = py + (36 if sub is None else 35)
            parts.append(f'<text x="{ox+ow/2}" y="{ly}" text-anchor="middle" fill="{color}" font-size="{fs}" font-weight="{fw}">{escape(lines[0])}</text>')
        else:
            parts.append(f'<text x="{ox+ow/2}" y="{py+32}" text-anchor="middle" fill="{color}" font-size="{fs}" font-weight="{fw}">{escape(lines[0])}</text>')
            parts.append(f'<text x="{ox+ow/2}" y="{py+46}" text-anchor="middle" fill="{color}" font-size="{fs}" font-weight="{fw}">{escape(lines[1])}</text>')
        if sub:
            parts.append(f'<text x="{ox+ow/2}" y="{py+ph-10}" text-anchor="middle" fill="#7fdbca" font-size="8.4">{escape(sub)}</text>')

    _pill(oy + 38, 60, "DECODE / OFFSET", _svg_lines(out["formula"]), accent, 9.4, "700")
    _pill(oy + 108, 60, "TRAINING OBJECTIVE", _svg_lines(out["loss"]), "#e6edf3", 9.0, "500")
    _pill(oy + 178, 76, "DOWNSTREAM HOOK", _svg_lines(out["post"]), "#c9d1d9", 9.2, "600",
          sub="Multi-seed ensemble · Early-stop + Refit", border=accent, border_op="0.45")

    # Bottom tutorial-style stage brackets
    for x1, x2, lbl in [
        (16, 248, "FEATURE EXTRACTION & SCALING"),
        (274, 560, "SEQUENCE + CROSS-ATTENTION"),
        (586, 830, "CONCAT & FULLY CONNECTED"),
        (856, 1144, "EXPOSURE & SIMULATION INPUT"),
    ]:
        ym = 374
        parts.append(f'<path d="M{x1} {ym-5} L{x1} {ym} L{x2} {ym} L{x2} {ym-5}" fill="none" stroke="#30363d" stroke-width="1.3"/>')
        parts.append(f'<text x="{(x1+x2)/2}" y="{ym+16}" text-anchor="middle" fill="#8b949e" font-size="9" font-weight="700" letter-spacing="0.5">{escape(lbl)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _build_pipeline_svg() -> str:
    """Build the full end-to-end system flowchart SVG (clickable nodes jump to sub-tabs)."""
    return f'''<svg class="arch-svg pipe-svg" viewBox="0 0 1160 564" role="img" aria-label="End-to-end FPL prediction, odds blending, reconciliation, and 20,000-trial Monte Carlo simulation pipeline">
<defs>
  <marker id="parr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#6e7681"/>
  </marker>
  <marker id="parr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#7fdbca"/>
  </marker>
  <marker id="parr-org" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#f0883e"/>
  </marker>
</defs>

<!-- Column stage containers -->
<rect x="8" y="14" width="184" height="450" rx="10" fill="#161b22" stroke="#21262d" stroke-dasharray="4 3"/>
<rect x="206" y="14" width="294" height="450" rx="10" fill="#161b22" stroke="#21262d" stroke-dasharray="4 3"/>
<rect x="514" y="14" width="254" height="450" rx="10" fill="#161b22" stroke="#21262d" stroke-dasharray="4 3"/>
<rect x="782" y="14" width="370" height="450" rx="10" fill="#161b22" stroke="#21262d" stroke-dasharray="4 3"/>

<text x="100" y="32" text-anchor="middle" fill="#8b949e" font-size="10" font-weight="700" letter-spacing="0.8">1 · DATA &amp; LIVE FEEDS</text>
<text x="353" y="32" text-anchor="middle" fill="#8b949e" font-size="10" font-weight="700" letter-spacing="0.8">2 · NEURAL ENSEMBLES (CLICK)</text>
<text x="641" y="32" text-anchor="middle" fill="#8b949e" font-size="10" font-weight="700" letter-spacing="0.8">3 · ODDS, LINEUPS &amp; RECONCILE</text>
<text x="967" y="32" text-anchor="middle" fill="#8b949e" font-size="10" font-weight="700" letter-spacing="0.8">4 · 20,000-TRIAL MATCH SIM</text>

<!-- COL 1: DATA SOURCES -->
<g>
  <rect x="20" y="48" width="160" height="84" rx="7" fill="#1c2128" stroke="#30363d"/>
  <text x="100" y="68" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">FotMob Match Data</text>
  <text x="100" y="84" text-anchor="middle" fill="#8b949e" font-size="9.2">71k+ apps · 2020–2027</text>
  <text x="100" y="99" text-anchor="middle" fill="#8b949e" font-size="9.0">387 deadline-safe features</text>
  <text x="100" y="114" text-anchor="middle" fill="#79c0ff" font-size="8.6">result_time &lt; forecast_time</text>
</g>
<g>
  <rect x="20" y="148" width="160" height="84" rx="7" fill="#1c2128" stroke="#30363d"/>
  <text x="100" y="168" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">Official FPL API</text>
  <text x="100" y="184" text-anchor="middle" fill="#8b949e" font-size="9.2">Positions, prices &amp; fixtures</text>
  <text x="100" y="199" text-anchor="middle" fill="#8b949e" font-size="9.0">Injuries &amp; availability %</text>
  <text x="100" y="214" text-anchor="middle" fill="#e3b341" font-size="8.6">Authoritative 26/27 BPS/cards</text>
</g>
<g>
  <rect x="20" y="248" width="160" height="92" rx="7" fill="#1c2128" stroke="#3fb950" stroke-opacity="0.6"/>
  <text x="100" y="268" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">RotoWire Lineups</text>
  <text x="100" y="284" text-anchor="middle" fill="#3fb950" font-size="9.2" font-weight="600">220 predicted starters</text>
  <text x="100" y="300" text-anchor="middle" fill="#8b949e" font-size="9.0">Inference-only · w = 0.70</text>
  <text x="100" y="315" text-anchor="middle" fill="#8b949e" font-size="8.8">{LISTED_STARTER_APPEAR:.2f} / {LISTED_GK_STARTER_APPEAR:.2f} GK floor</text>
</g>
<g>
  <rect x="20" y="356" width="160" height="92" rx="7" fill="#1c2128" stroke="#7fdbca" stroke-opacity="0.65"/>
  <text x="100" y="376" text-anchor="middle" fill="#e6edf3" font-size="10.6" font-weight="700">Pinnacle &amp; ATGS Odds</text>
  <text x="100" y="392" text-anchor="middle" fill="#7fdbca" font-size="9.0" font-weight="600">Match 1X2/O2.5 + UK ATGS</text>
  <text x="100" y="408" text-anchor="middle" fill="#8b949e" font-size="8.9">Dixon-Coles λ_H/A ({DEFAULT_MARKET_WEIGHT:.0%})</text>
  <text x="100" y="423" text-anchor="middle" fill="#f0883e" font-size="8.8">Power-devig ATGS ({DEFAULT_ATGS_WEIGHT:.0%})</text>
</g>

<!-- COL 2: CLICKABLE NEURAL ENSEMBLES -->
<g class="pipe-node" data-jump="team">
  <rect x="220" y="48" width="266" height="54" rx="7" fill="#17242a" stroke="#7fdbca" stroke-width="1.3"/>
  <text x="232" y="68" fill="#7fdbca" font-size="10.8" font-weight="700">TeamNet (10 seeds)</text>
  <text x="476" y="68" text-anchor="end" fill="#8b949e" font-size="8.8">20 own + 20 opp</text>
  <text x="232" y="85" fill="#c9d1d9" font-size="9.2">Stats λ_GA around 30/90-match prior</text>
</g>
<g class="pipe-node" data-jump="minutes">
  <rect x="220" y="114" width="266" height="56" rx="7" fill="#15261c" stroke="#3fb950" stroke-width="1.3"/>
  <text x="232" y="134" fill="#3fb950" font-size="10.6" font-weight="700">MinutesNet + GridMinutes</text>
  <text x="476" y="134" text-anchor="end" fill="#8b949e" font-size="8.8">5+5 GRU · 3 Grid</text>
  <text x="232" y="151" fill="#c9d1d9" font-size="9.2">P(appear), P(60+|app), start &amp; sub mins</text>
</g>
<g class="pipe-node" data-jump="goals">
  <rect x="220" y="180" width="266" height="56" rx="7" fill="#2a1e16" stroke="#f0883e" stroke-width="1.3"/>
  <text x="232" y="200" fill="#f0883e" font-size="10.6" font-weight="700">Non-Penalty Goals (3 Heads)</text>
  <text x="476" y="200" text-anchor="end" fill="#8b949e" font-size="8.8">0.40+0.40+0.20</text>
  <text x="232" y="217" fill="#c9d1d9" font-size="9.2">e_goals + e_single + e_goals_rec (β_pos GF)</text>
</g>
<g class="pipe-node" data-jump="assists">
  <rect x="220" y="246" width="266" height="50" rx="7" fill="#162233" stroke="#58a6ff" stroke-width="1.3"/>
  <text x="232" y="266" fill="#58a6ff" font-size="10.6" font-weight="700">Assists (2 Heads)</text>
  <text x="476" y="266" text-anchor="end" fill="#8b949e" font-size="8.8">0.50 + 0.50</text>
  <text x="232" y="282" fill="#c9d1d9" font-size="9.2">e_assists (25-app) + e_multi (β_pos GF)</text>
</g>
<g class="pipe-node" data-jump="defcon">
  <rect x="220" y="304" width="266" height="46" rx="7" fill="#221930" stroke="#d2a8ff" stroke-width="1.3"/>
  <text x="232" y="323" fill="#d2a8ff" font-size="10.6" font-weight="700">DefCon (2 Heads)</text>
  <text x="476" y="323" text-anchor="end" fill="#8b949e" font-size="8.8">0.50 + 0.50</text>
  <text x="232" y="339" fill="#c9d1d9" font-size="9.1">e_defcon + e_single · regime scale · NB r</text>
</g>
<g class="pipe-node" data-jump="bps">
  <rect x="220" y="358" width="266" height="42" rx="7" fill="#262115" stroke="#e3b341" stroke-width="1.3"/>
  <text x="232" y="376" fill="#e3b341" font-size="10.6" font-weight="700">Baseline BPS (e_bps · 5 seeds)</text>
  <text x="232" y="391" fill="#c9d1d9" font-size="9.0">Non-event BPS/90 (5× official FPL target)</text>
</g>
<g class="pipe-node" data-jump="saves_cards">
  <rect x="220" y="408" width="266" height="42" rx="7" fill="#291919" stroke="#f78166" stroke-width="1.3"/>
  <text x="232" y="426" fill="#f78166" font-size="10.6" font-weight="700">Saves (GK) &amp; Cards (e_multi)</text>
  <text x="232" y="441" fill="#c9d1d9" font-size="9.0">saves/90 (+ in-box share) · fouls · yellow/90</text>
</g>

<!-- COL 3: MARKET BLEND, MINUTES FUSION, PENALTIES & RECONCILIATION -->
<g>
  <rect x="527" y="48" width="228" height="84" rx="7" fill="#17242a" stroke="#7fdbca" stroke-width="1.4"/>
  <text x="641" y="68" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">Market Team-Goals Blend</text>
  <text x="641" y="85" text-anchor="middle" fill="#7fdbca" font-size="9.5" font-weight="600">0.35 TeamNet + 0.65 Pinnacle</text>
  <text x="641" y="102" text-anchor="middle" fill="#c9d1d9" font-size="9.0">→ pred_goals_against &amp; P(CS)</text>
  <text x="641" y="117" text-anchor="middle" fill="#f0883e" font-size="9.0" font-weight="600">→ pred_team_goals (feeds G/A!)</text>
</g>
<g>
  <rect x="527" y="148" width="228" height="84" rx="7" fill="#15261c" stroke="#3fb950" stroke-width="1.4"/>
  <text x="641" y="168" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">3-State Minutes Mixture</text>
  <text x="641" y="185" text-anchor="middle" fill="#3fb950" font-size="9.3" font-weight="600">RotoWire (0.70) + Guard + Avail</text>
  <text x="641" y="201" text-anchor="middle" fill="#c9d1d9" font-size="9.0">P = [DNP, 1–59', 60+] per player</text>
  <text x="641" y="216" text-anchor="middle" fill="#8b949e" font-size="8.8">State mins = [0, sub_m, start_m]</text>
</g>
<g>
  <rect x="527" y="248" width="228" height="96" rx="7" fill="#2a1e16" stroke="#f0883e" stroke-width="1.4"/>
  <text x="641" y="268" text-anchor="middle" fill="#e6edf3" font-size="11" font-weight="700">Causal Penalty Allocation</text>
  <text x="641" y="285" text-anchor="middle" fill="#f0883e" font-size="9.3" font-weight="600">Team pens = a₀ · team_gf^b₁</text>
  <text x="641" y="301" text-anchor="middle" fill="#c9d1d9" font-size="8.9">6-param on-pitch Bernoulli softmax:</text>
  <text x="641" y="316" text-anchor="middle" fill="#8b949e" font-size="8.6">pen_share30, life/r10 pen_xG, np_thr</text>
  <text x="641" y="331" text-anchor="middle" fill="#8b949e" font-size="8.6">is_def (−2.85), is_fwd (+0.14)</text>
</g>
<g>
  <rect x="527" y="360" width="228" height="88" rx="7" fill="#1c2330" stroke="#58a6ff" stroke-width="1.4"/>
  <text x="641" y="380" text-anchor="middle" fill="#e6edf3" font-size="10.8" font-weight="700">Team G/A Reconciliation &amp; ATGS</text>
  <text x="641" y="397" text-anchor="middle" fill="#58a6ff" font-size="9.0" font-weight="600">γ={DEFAULT_RECONCILE_GAMMA:.2f} · UK ATGS {DEFAULT_ATGS_WEIGHT:.0%} log-blend</text>
  <text x="641" y="413" text-anchor="middle" fill="#c9d1d9" font-size="8.8">Open-play G → {DEFAULT_GOAL_PER_TEAM_GOAL:.2f}·(GF − pen_G)</text>
  <text x="641" y="429" text-anchor="middle" fill="#c9d1d9" font-size="8.8">Assists → {DEFAULT_ASSIST_PER_TEAM_GOAL:.2f}·GF · preserves pen BPS</text>
</g>

<!-- COL 4: CORRELATED 20,000-TRIAL MONTE CARLO SIMULATOR -->
<g>
  <rect x="796" y="48" width="342" height="402" rx="10" fill="#121822" stroke="#f0883e" stroke-width="1.6"/>
  <text x="967" y="72" text-anchor="middle" fill="#e6edf3" font-size="12.5" font-weight="700">BonusModel.simulate()</text>
  <text x="967" y="88" text-anchor="middle" fill="#f0883e" font-size="9.5" font-weight="600">20,000 Correlated Match Trials / Fixture</text>

  <rect x="810" y="102" width="314" height="54" rx="6" fill="#1c2128" stroke="#30363d"/>
  <text x="822" y="120" fill="#3fb950" font-size="10" font-weight="700">1. Draw Minutes &amp; Shared Match Score</text>
  <text x="822" y="135" fill="#c9d1d9" font-size="8.9">Draw {{0, sub, 60+}} · Home_G ~ Pois(λ_H), Away_G ~ Pois(λ_A)</text>
  <text x="822" y="148" fill="#8b949e" font-size="8.6">Teammates share exact clean sheet &amp; goals conceded</text>

  <rect x="810" y="166" width="314" height="56" rx="6" fill="#1c2128" stroke="#30363d"/>
  <text x="822" y="184" fill="#f0883e" font-size="10" font-weight="700">2. Conserve Team Goals &amp; Assists</text>
  <text x="822" y="199" fill="#c9d1d9" font-size="8.9">Multinomial scorer/assister draw over on-pitch rates</text>
  <text x="822" y="212" fill="#8b949e" font-size="8.6">Splits open-play (+24/18/12) vs penalty (+12 BPS)</text>

  <rect x="810" y="232" width="314" height="56" rx="6" fill="#1c2128" stroke="#30363d"/>
  <text x="822" y="250" fill="#d2a8ff" font-size="10" font-weight="700">3. Sample DefCon, Saves &amp; Cards</text>
  <text x="822" y="265" fill="#c9d1d9" font-size="8.9">DefCon ~ NB(μ, r≈21) → +2 pts (DEF≥10, MID≥12)</text>
  <text x="822" y="278" fill="#8b949e" font-size="8.6">Saves ~ Pois (in/out box BPS) · Yellow &amp; Red draws</text>

  <rect x="810" y="298" width="314" height="58" rx="6" fill="#1c2128" stroke="#e3b341" stroke-opacity="0.7"/>
  <text x="822" y="316" fill="#e3b341" font-size="10" font-weight="700">4. Compute Match BPS &amp; Rank Bonus</text>
  <text x="822" y="331" fill="#c9d1d9" font-size="8.9">Total BPS = baseline_bps + simulated event BPS</text>
  <text x="822" y="344" fill="#8b949e" font-size="8.6">Rank all 22+ match players → 3 / 2 / 1 Bonus (ties!)</text>

  <rect x="810" y="368" width="314" height="68" rx="6" fill="#1f2937" stroke="#58a6ff" stroke-opacity="0.75"/>
  <text x="967" y="388" text-anchor="middle" fill="#e6edf3" font-size="10.5" font-weight="700">5. Aggregate 20,000 Trial Totals</text>
  <text x="967" y="405" text-anchor="middle" fill="#79c0ff" font-size="9.1">Unconditional E[pts], Median, P(≥5/10/15)</text>
  <text x="967" y="420" text-anchor="middle" fill="#8b949e" font-size="8.7">Full KDE density curves &amp; component means</text>
</g>

<!-- CONNECTING ARROWS BETWEEN COLUMNS -->
<!-- Col 1 -> Col 2 -->
<line x1="180" y1="90" x2="216" y2="90" stroke="#6e7681" stroke-width="1.3" marker-end="url(#parr)"/>
<line x1="180" y1="190" x2="216" y2="190" stroke="#6e7681" stroke-width="1.3" marker-end="url(#parr)"/>
<!-- RotoWire -> Col 3 Minutes Fusion -->
<path d="M180 294 L200 294 L200 108 L504 108 L504 190 L523 190" fill="none" stroke="#3fb950" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.7" marker-end="url(#parr)"/>
<!-- Pinnacle Odds -> Col 3 Market Blend -->
<path d="M180 402 L196 402 L196 457 L508 457 L508 96 L523 96" fill="none" stroke="#7fdbca" stroke-width="1.3" stroke-dasharray="4 3" opacity="0.8" marker-end="url(#parr-teal)"/>

<!-- Col 2 -> Col 3 -->
<line x1="486" y1="75" x2="523" y2="75" stroke="#7fdbca" stroke-width="1.4" marker-end="url(#parr-teal)"/>
<line x1="486" y1="142" x2="523" y2="176" stroke="#3fb950" stroke-width="1.4" marker-end="url(#parr)"/>
<line x1="486" y1="208" x2="523" y2="288" stroke="#f0883e" stroke-width="1.4" marker-end="url(#parr-org)"/>
<line x1="486" y1="271" x2="523" y2="392" stroke="#58a6ff" stroke-width="1.4" marker-end="url(#parr)"/>
<!-- Col 3 Market Blend -> Penalties & Reconcile (pred_team_goals!) -->
<path d="M755 112 L769 112 L769 272 L759 272" fill="none" stroke="#f0883e" stroke-width="1.3" marker-end="url(#parr-org)"/>
<line x1="641" y1="344" x2="641" y2="356" stroke="#f0883e" stroke-width="1.3" marker-end="url(#parr-org)"/>

<!-- Col 3 -> Col 4 Simulator -->
<line x1="755" y1="88" x2="792" y2="128" stroke="#7fdbca" stroke-width="1.5" marker-end="url(#parr-teal)"/>
<line x1="755" y1="190" x2="792" y2="144" stroke="#3fb950" stroke-width="1.5" marker-end="url(#parr)"/>
<line x1="755" y1="404" x2="792" y2="196" stroke="#f0883e" stroke-width="1.5" marker-end="url(#parr-org)"/>
<!-- DefCon / BPS / Saves directly into Simulator -->
<path d="M486 327 L502 327 L502 466 L773 466 L773 256 L792 256" fill="none" stroke="#d2a8ff" stroke-width="1.2" opacity="0.78" marker-end="url(#parr)"/>
<path d="M486 379 L498 379 L498 472 L777 472 L777 326 L792 326" fill="none" stroke="#e3b341" stroke-width="1.2" opacity="0.78" marker-end="url(#parr)"/>
<path d="M486 429 L494 429 L494 478 L781 478 L781 268 L792 268" fill="none" stroke="#f78166" stroke-width="1.2" opacity="0.78" marker-end="url(#parr)"/>

<!-- BOTTOM OUTPUT RIBBON -->
<g transform="translate(0, 492)">
  <rect x="8" y="4" width="274" height="58" rx="8" fill="#161b22" stroke="#58a6ff" stroke-opacity="0.6"/>
  <text x="145" y="25" text-anchor="middle" fill="#58a6ff" font-size="11" font-weight="700">Player Projections Tab</text>
  <text x="145" y="41" text-anchor="middle" fill="#8b949e" font-size="9.2">KDE ridge curves, E[pts], ceiling probs</text>
  <text x="145" y="54" text-anchor="middle" fill="#8b949e" font-size="8.6">Desktop D3 ridge + Mobile card layout</text>

  <rect x="298" y="4" width="274" height="58" rx="8" fill="#161b22" stroke="#7fdbca" stroke-opacity="0.6"/>
  <text x="435" y="25" text-anchor="middle" fill="#7fdbca" font-size="11" font-weight="700">Teams Tab</text>
  <text x="435" y="41" text-anchor="middle" fill="#8b949e" font-size="9.2">Expected scorelines &amp; clean-sheet %</text>
  <text x="435" y="54" text-anchor="middle" fill="#8b949e" font-size="8.6">TeamNet + Pinnacle market blend</text>

  <rect x="588" y="4" width="274" height="58" rx="8" fill="#161b22" stroke="#3fb950" stroke-opacity="0.6"/>
  <text x="725" y="25" text-anchor="middle" fill="#3fb950" font-size="11" font-weight="700">FH Squad Tab (MILP)</text>
  <text x="725" y="41" text-anchor="middle" fill="#8b949e" font-size="9.2">Exact £100m 15-man Free Hit solver</text>
  <text x="725" y="54" text-anchor="middle" fill="#8b949e" font-size="8.6">Max 3/club · Captain/Vice · Ordered bench</text>

  <rect x="878" y="4" width="274" height="58" rx="8" fill="#161b22" stroke="#f0883e" stroke-opacity="0.6"/>
  <text x="1015" y="25" text-anchor="middle" fill="#f0883e" font-size="11" font-weight="700">Model Performance Tab</text>
  <text x="1015" y="41" text-anchor="middle" fill="#8b949e" font-size="9.2">10-GW chronological causal holdout</text>
  <text x="1015" y="54" text-anchor="middle" fill="#8b949e" font-size="8.6">Points calibration + Prev GW Top 10 review</text>
</g>
</svg>'''


# ---------------------------------------------------------------------------
# HTML + CSS + Scoped JS Builder
# ---------------------------------------------------------------------------

def _build_subtab_panel(spec: dict, active: bool) -> str:
    hidden = "" if active else " hidden"
    accent = spec["accent"]

    # Ensemble component badges
    sub_cards = "".join(
        f'<div class="arch-subcard">'
        f'<div class="arch-subcard-top"><span class="arch-subcard-name" style="color:{accent}">{escape(m["name"])}</span>'
        f'<span class="arch-subcard-arch">{escape(m["arch"])}</span></div>'
        f'<div class="arch-subcard-meta">{escape(m["seq"])} &middot; {escape(m["cfg"])}</div>'
        f'</div>'
        for m in spec["submodels"]
    )

    # Hyperparameter spec strip
    hp_pills = "".join(
        f'<div class="arch-hp"><span>{escape(k)}</span><strong>{escape(v)}</strong></div>'
        for k, v in spec["hyperparams"]
    )

    # Feature group cards
    fg_cards = []
    for title, note, items in spec["feature_groups"]:
        chips = "".join(f'<code>{escape(it)}</code>' for it in items)
        fg_cards.append(
            f'<div class="arch-fgroup">'
            f'<div class="arch-fgroup-title">{escape(title)}</div>'
            f'<div class="arch-fgroup-note">{escape(note)}</div>'
            f'<div class="arch-chips">{chips}</div>'
            f'</div>'
        )

    return (
        f'<div class="arch-subpanel" id="arch-sub-{spec["id"]}" data-arch-panel="{spec["id"]}"{hidden}>'
        f'  <div class="arch-model-hdr">'
        f'    <div>'
        f'      <div class="arch-model-title" style="color:{accent}">{escape(spec["label"])} &mdash; {escape(spec["tagline"])}</div>'
        f'      <div class="arch-formula">{escape(spec["ensemble_formula"])}</div>'
        f'    </div>'
        f'  </div>'
        f'  <p class="arch-summary">{escape(spec["summary"])}</p>'
        f'  <div class="arch-scroll-hint">Swipe horizontally to pan diagram &rarr;</div>'
        f'  <div class="arch-svg-wrap">{_build_nn_svg(spec)}</div>'
        f'  <div class="arch-hp-strip">{hp_pills}</div>'
        f'  <div class="arch-subgrid">{sub_cards}</div>'
        f'  <details class="arch-feats-details" open>'
        f'    <summary>Input Features &amp; Sequence Tokens ({escape(spec["label"])})</summary>'
        f'    <div class="arch-fgrid">{"".join(fg_cards)}</div>'
        f'  </details>'
        f'</div>'
    )


def build_architecture_html(n_sims_label: str = "20,000") -> str:
    """Return the complete HTML fragment for the Model Architecture tab."""
    subtab_btns = []
    subtab_panels = []
    for i, spec in enumerate(MODEL_ARCH_SPECS):
        active = i == 0
        cls = "arch-subtab active" if active else "arch-subtab"
        subtab_btns.append(
            f'<button class="{cls}" type="button" data-arch-tab="{spec["id"]}" '
            f'style="--tab-acc:{spec["accent"]}">'
            f'<i class="arch-dot" style="background:{spec["accent"]}"></i>'
            f'<span class="long">{escape(spec["label"])}</span>'
            f'<span class="short">{escape(spec["short"])}</span>'
            f'</button>'
        )
        subtab_panels.append(_build_subtab_panel(spec, active=active))

    pipeline_svg = _build_pipeline_svg().replace("20,000", escape(str(n_sims_label)))

    return f'''<div class="arch-wrap">
  <header class="arch-hero">
    <h2>Model Architecture</h2>
    <p>11 PyTorch sequence-tabular neural networks &middot; Multi-stream Transformer &amp; GRU encoders with cross-attention &middot; Strictly deadline-safe features blended with live Pinnacle odds, RotoWire lineups, and {escape(str(n_sims_label))} correlated Monte Carlo match trials</p>
  </header>

  <section class="arch-section">
    <div class="arch-sec-head">
      <h3>1. Neural Sub-Models &mdash; Features &amp; Layer Schematics</h3>
      <span class="arch-hint">Switch tabs to inspect each model&rsquo;s exact tensors, encoders, offsets, and feature groups</span>
    </div>
    <div class="arch-subtabs" role="tablist">
      {"".join(subtab_btns)}
    </div>
    {"".join(subtab_panels)}
  </section>

  <section class="arch-section arch-pipeline-sec">
    <div class="arch-sec-head">
      <h3>2. End-to-End Pipeline &mdash; Odds, Lineups, Reconciliation &amp; Simulation</h3>
      <span class="arch-hint">Click any neural model block to jump to its layer schematic above</span>
    </div>
    <div class="arch-scroll-hint">Swipe horizontally to pan pipeline &rarr;</div>
    <div class="arch-svg-wrap">{pipeline_svg}</div>

    <div class="arch-mech-grid">
      <div class="arch-mech-card">
        <div class="arch-mech-title" style="color:#7fdbca">Market Odds &amp; Fixture Elasticity</div>
        <p><strong>TeamNet (35%)</strong> blends with de-vigged Dixon-Coles <strong>Pinnacle odds (65%)</strong> to produce team goals conceded and expected goals scored (<code>pred_team_goals</code>). Both the Goals and Assists neural nets incorporate a causal per-position multiplicative fixture offset <code>&beta;[pos]&middot;log(GF / 1.36)</code> so attackers in juicy fixtures scale honestly instead of shrinking toward league average.</p>
      </div>
      <div class="arch-mech-card">
        <div class="arch-mech-title" style="color:#f0883e">Penalties, Reconciliation &amp; UK ATGS</div>
        <p>Expected team penalties (<code>a₀&middot;GF^b₁</code>) are allocated across outfielders by a 6-parameter on-pitch Bernoulli softmax (suppressing defenders). Open-play goals and assists reconcile toward <code>{DEFAULT_GOAL_PER_TEAM_GOAL:.2f}&middot;(GF &minus; pen_G)</code> and <code>{DEFAULT_ASSIST_PER_TEAM_GOAL:.2f}&middot;GF</code> at <code>&gamma; = {DEFAULT_RECONCILE_GAMMA:.2f}</code> before adding penalties back. Live UK Anytime Goalscorer odds are then power-devigged per club to <code>{DEFAULT_GOAL_PER_TEAM_GOAL:.2f}&middot;GF</code> and log-blended at <code>{DEFAULT_ATGS_WEIGHT:.0%}</code>, preserving each player&rsquo;s penalty BPS share.</p>
      </div>
      <div class="arch-mech-card">
        <div class="arch-mech-title" style="color:#3fb950">RotoWire Lineups &amp; Minutes States</div>
        <p><strong>MinutesNet</strong> (wide 53-stat GRU + 30-player squad competition stream) and <strong>GridMinutesNet</strong> (3-class calendar Transformer) form a 3-state playing-time distribution <code>{{DNP, 1&ndash;59&prime;, 60+}}</code>, blended <code>70%</code> with pre-deadline RotoWire predicted XIs (<code>{LISTED_STARTER_APPEAR:.2f}</code> outfield / <code>{LISTED_GK_STARTER_APPEAR:.2f}</code> GK starter floor, nailed GK/DEF/FWD guard) and discounted by FPL injury availability.</p>
      </div>
      <div class="arch-mech-card">
        <div class="arch-mech-title" style="color:#e3b341">Correlated {escape(str(n_sims_label))}-Trial Match Simulator</div>
        <p>Every simulated trial samples one shared scoreline per fixture, allocates exact scorers &amp; assisters to on-pitch players (preserving open-play vs penalty BPS), shares clean-sheet and conceded penalties across teammates, draws Negative-Binomial DefCon (<code>r &approx; 21</code>), saves, and cards, then ranks full simulated <strong>Match BPS</strong> across all players to award <strong>3/2/1 Bonus Points</strong>.</p>
      </div>
    </div>
  </section>
</div>'''


ARCHITECTURE_CSS = r"""
/* Model Architecture tab */
.arch-wrap{max-width:1120px;margin:0 auto;padding:22px 14px 48px}
.arch-hero{text-align:center;margin-bottom:22px}
.arch-hero h2{font-size:22px;font-weight:700;color:#e6edf3;margin-bottom:6px}
.arch-hero p{font-size:13px;color:#8b949e;max-width:780px;margin:0 auto;line-height:1.55}
.arch-section{background:#11161f;border:1px solid #262c36;border-radius:12px;padding:18px 18px 20px;margin-bottom:22px}
.arch-sec-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:14px}
.arch-sec-head h3{font-size:15px;font-weight:700;color:#e6edf3}
.arch-hint{font-size:11.5px;color:#8b949e}
.arch-subtabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}
.arch-subtab{display:inline-flex;align-items:center;gap:7px;background:#161b22;color:#c9d1d9;
  border:1px solid #30363d;border-radius:8px;padding:7px 13px;font:inherit;font-size:12.5px;
  font-weight:600;cursor:pointer;transition:all .15s}
.arch-subtab:hover{border-color:var(--tab-acc,#58a6ff);color:#e6edf3}
.arch-subtab.active{background:#1c2330;border-color:var(--tab-acc,#58a6ff);color:#fff;
  box-shadow:0 0 0 1px var(--tab-acc,#58a6ff) inset}
.arch-subtab .short{display:none}
.arch-dot{width:8px;height:8px;border-radius:50%;display:inline-block;flex-shrink:0}
.arch-subpanel[hidden]{display:none}
.arch-model-hdr{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:8px}
.arch-model-title{font-size:15px;font-weight:700;margin-bottom:4px}
.arch-formula{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11.5px;
  color:#e6edf3;background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:6px 10px;
  display:inline-block;max-width:100%;overflow-x:auto}
.arch-summary{font-size:12.5px;line-height:1.6;color:#9da7b3;margin:8px 0 14px}
.arch-svg-wrap{background:#0d1117;border:1px solid #262c36;border-radius:10px;padding:10px 8px;
  overflow-x:auto;-webkit-overflow-scrolling:touch}
.arch-scroll-hint{display:none;font-size:11px;color:#8b949e;text-align:right;margin:0 2px 5px}
.arch-svg{display:block;width:100%;min-width:780px;height:auto;margin:0 auto}
.pipe-svg .pipe-node{cursor:pointer;transition:opacity .15s}
.pipe-svg .pipe-node:hover{opacity:.86}
.arch-hp-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:8px;margin-top:12px}
.arch-hp{background:#161b22;border:1px solid #262c36;border-radius:7px;padding:7px 10px}
.arch-hp span{display:block;font-size:10px;text-transform:uppercase;letter-spacing:.05em;color:#8b949e;margin-bottom:2px}
.arch-hp strong{font-size:12px;color:#e6edf3;font-weight:600}
.arch-subgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(235px,1fr));gap:10px;margin-top:12px}
.arch-subcard{background:#161b22;border:1px solid #262c36;border-radius:8px;padding:10px 12px}
.arch-subcard-top{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:4px;flex-wrap:wrap}
.arch-subcard-name{font-size:12.5px;font-weight:700}
.arch-subcard-arch{font-size:11px;color:#c9d1d9}
.arch-subcard-meta{font-size:11px;color:#8b949e;line-height:1.45}
.arch-feats-details{margin-top:14px;background:#0d1117;border:1px solid #262c36;border-radius:8px;overflow:hidden}
.arch-feats-details summary{padding:10px 14px;font-size:12.5px;font-weight:600;color:#58a6ff;cursor:pointer;list-style:none}
.arch-feats-details summary::-webkit-details-marker{display:none}
.arch-feats-details summary::before{content:'▸ ';font-size:11px}
.arch-feats-details[open] summary::before{content:'▾ '}
.arch-fgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;padding:0 12px 12px}
.arch-fgroup{background:#161b22;border:1px solid #262c36;border-radius:7px;padding:10px 12px}
.arch-fgroup-title{font-size:12px;font-weight:700;color:#e6edf3;margin-bottom:3px}
.arch-fgroup-note{font-size:11px;color:#8b949e;margin-bottom:8px;line-height:1.4}
.arch-chips{display:flex;flex-wrap:wrap;gap:5px}
.arch-chips code{background:#0d1117;border:1px solid #30363d;border-radius:4px;padding:2px 6px;
  font-size:10.5px;color:#c9d1d9;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.arch-mech-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:14px}
.arch-mech-card{background:#161b22;border:1px solid #262c36;border-radius:8px;padding:12px 14px}
.arch-mech-title{font-size:13px;font-weight:700;margin-bottom:6px}
.arch-mech-card p{font-size:12px;line-height:1.6;color:#9da7b3}
.arch-mech-card strong{color:#e6edf3}
.arch-mech-card code{background:#0d1117;border:1px solid #30363d;border-radius:4px;padding:1px 5px;
  font-size:11px;color:#e6edf3;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (max-width:768px){
  .arch-wrap{padding:14px 8px 36px}
  .arch-section{padding:12px 10px 14px}
  .arch-subtab{padding:6px 10px;font-size:12px}
  .arch-subtab .long{display:none}.arch-subtab .short{display:inline}
  .arch-scroll-hint{display:block}
  .arch-hero h2{font-size:19px}
}
"""

ARCHITECTURE_JS = r"""
// Model Architecture sub-tabs + clickable pipeline jumps
function showArchSubtab(id) {
  const target = document.getElementById('arch-sub-' + id);
  if (!target) return;
  document.querySelectorAll('.arch-subtab').forEach(b => b.classList.toggle('active', b.dataset.archTab === id));
  document.querySelectorAll('.arch-subpanel').forEach(p => { p.hidden = p.dataset.archPanel !== id; });
}
document.querySelectorAll('.arch-subtab').forEach(btn => {
  btn.addEventListener('click', () => showArchSubtab(btn.dataset.archTab));
});
document.querySelectorAll('.pipe-node[data-jump]').forEach(node => {
  node.addEventListener('click', () => {
    showArchSubtab(node.dataset.jump);
    const top = document.querySelector('#tab-architecture .arch-section');
    if (top) top.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
});
"""
