"""Unit tests for match betting odds ingestion/blending and offline Free Hit scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.odds import (
    DEFAULT_ASSIST_PER_TEAM_GOAL,
    DEFAULT_ATTACK_ALPHA,
    DEFAULT_DC_RHO,
    DEFAULT_GOAL_PER_TEAM_GOAL,
    DEFAULT_MARKET_WEIGHT,
    DEFAULT_RECONCILE_GAMMA,
    attach_market_odds,
    blend_with_market,
    devig_power,
    invert_dixon_coles,
    normalize_odds_team,
    reconcile_team_attack_rates,
    scale_attackers_for_market,
    solve_odds_frame,
)
from src.optimizer import score_free_hit, solve_free_hit


def test_devig_power_removes_overround_and_favors_favorite():
    # Typical 1X2 book with ~6% overround
    odds = [1.45, 4.60, 7.50]
    p = devig_power(odds)
    assert np.isclose(p.sum(), 1.0, atol=1e-8)
    assert np.all((p > 0) & (p < 1))
    # Power devigging trims longshot overround more than proportional normalization
    q = 1.0 / np.asarray(odds)
    p_prop = q / q.sum()
    assert p[0] > p_prop[0]
    assert p[2] < p_prop[2]

    # Invalid odds -> NaNs rather than raising
    bad = devig_power([0.9, 3.0, 4.0])
    assert np.all(np.isnan(bad))


def test_invert_dixon_coles_round_trips_1x2_and_ou25():
    # Generate exact bivariate Poisson targets for (lam_h=2.1, lam_a=0.85)
    from scipy.stats import poisson

    lh_true, la_true = 2.10, 0.85
    g = np.arange(15)
    mat = np.outer(poisson.pmf(g, lh_true), poisson.pmf(g, la_true))
    i, j = np.meshgrid(g, g, indexing="ij")
    p_h = float(mat[i > j].sum())
    p_d = float(mat[i == j].sum())
    p_a = float(mat[i < j].sum())
    p_o25 = float(mat[(i + j) >= 3].sum())

    lh, la, cs_h, cs_a = invert_dixon_coles(p_h, p_d, p_a, p_o25, rho=0.0)
    assert abs(lh - lh_true) < 0.02
    assert abs(la - la_true) < 0.02
    assert np.isclose(cs_h, np.exp(-la), atol=1e-3)
    assert np.isclose(cs_a, np.exp(-lh), atol=1e-3)

    # Also works cleanly when O/U 2.5 is absent
    lh2, la2, cs_h2, cs_a2 = invert_dixon_coles(p_h, p_d, p_a, None, rho=DEFAULT_DC_RHO)
    assert np.isfinite(lh2) and np.isfinite(la2) and lh2 > la2
    assert 0.0 < cs_h2 < 1.0 and 0.0 < cs_a2 < 1.0


def test_solve_odds_frame_strictly_ignores_closing_odds_by_default():
    raw = pd.DataFrame([{
        "season": "2026/2027",
        "Date": "05/12/2026",
        "HomeTeam": "Man City",
        "AwayTeam": "Spurs",
        # Opening odds favor Man City heavily
        "BFEH": 1.40, "BFED": 5.20, "BFEA": 8.00,
        "BFE>2.5": 1.55, "BFE<2.5": 2.65,
        # Closing odds flipped completely — must NEVER be used when use_closing=False
        "BFECH": 6.00, "BFECD": 4.20, "BFECA": 1.55,
        "BFEC>2.5": 2.40, "BFEC<2.5": 1.65,
    }])
    open_df = solve_odds_frame(raw, use_closing=False)
    close_df = solve_odds_frame(raw, use_closing=True)

    assert open_df.loc[0, "home_norm"] == "manchester city"
    assert open_df.loc[0, "away_norm"] == "tottenham hotspur"
    assert open_df.loc[0, "mkt_lam_home"] > open_df.loc[0, "mkt_lam_away"] + 1.0
    assert close_df.loc[0, "mkt_lam_away"] > close_df.loc[0, "mkt_lam_home"] + 0.5


def test_attach_market_odds_and_blending_orientation_and_fallback():
    odds = pd.DataFrame([{
        "season": "2026/2027",
        "home_norm": "arsenal",
        "away_norm": "hull city",
        "mkt_lam_home": 2.40,
        "mkt_lam_away": 0.65,
        "mkt_cs_home": float(np.exp(-0.65)),
        "mkt_cs_away": float(np.exp(-2.40)),
    }])
    teams = pd.DataFrame([
        {"season": "2026/2027", "team": "Arsenal", "opponent": "Hull", "is_home": 1},
        {"season": "2026/2027", "team": "Hull City", "opponent": "Arsenal", "is_home": 0},
        {"season": "2026/2027", "team": "Unmatched FC", "opponent": "Other FC", "is_home": 1},
    ])
    out = attach_market_odds(teams, odds)
    # Home Arsenal concedes away goals (0.65), scores home goals (2.40)
    assert np.isclose(out.loc[0, "mkt_goals_against"], 0.65)
    assert np.isclose(out.loc[0, "mkt_team_goals"], 2.40)
    # Away Hull concedes home goals (2.40), scores away goals (0.65)
    assert np.isclose(out.loc[1, "mkt_goals_against"], 2.40)
    assert np.isclose(out.loc[1, "mkt_team_goals"], 0.65)
    # Unmatched row stays NaN
    assert np.isnan(out.loc[2, "mkt_goals_against"])

    model_ga = np.array([1.00, 1.80, 1.30])
    blended = blend_with_market(model_ga, out["mkt_goals_against"].to_numpy(), weight=0.65)
    assert np.isclose(blended[0], np.exp(0.65 * np.log(0.65) + 0.35 * np.log(1.00)))
    assert np.isclose(blended[1], np.exp(0.65 * np.log(2.40) + 0.35 * np.log(1.80)))
    # Unmatched row must retain exact pure-stats prediction
    assert np.isclose(blended[2], 1.30)

    # Attacker market-ratio scaling
    g = np.array([0.40, 0.20, 0.30])
    a = np.array([0.25, 0.10, 0.15])
    btg = np.array([2.40, 0.80, 1.30])
    stg = np.array([1.60, 1.20, 1.30])
    g2, a2, mult = scale_attackers_for_market(g, a, btg, stg, alpha=DEFAULT_ATTACK_ALPHA)
    assert np.isclose(mult[0], (2.40 / 1.60) ** DEFAULT_ATTACK_ALPHA)
    assert np.isclose(mult[1], (0.80 / 1.20) ** DEFAULT_ATTACK_ALPHA)
    assert np.isclose(mult[2], 1.0)
    assert np.allclose(g2, g * mult) and np.allclose(a2, a * mult)


def test_solve_and_score_free_hit_autosub_and_vice_captain():
    # Build a synthetic 15-player minimum valid pool across 6 clubs (max 3 per club)
    rows = []
    fid = 1
    clubs = ["ClubA", "ClubB", "ClubC", "ClubD", "ClubE", "ClubF"]
    # 3 GKs, 7 DEFs, 7 MIDs, 5 FWDs
    spec = [("GK", 3, 4.5), ("DEF", 7, 5.0), ("MID", 7, 6.5), ("FWD", 5, 7.5)]
    for pos, count, base_price in spec:
        for k in range(count):
            rows.append({
                "fpl_id": fid,
                "web_name": f"{pos}_{k}",
                "team": clubs[(fid - 1) % len(clubs)],
                "position": pos,
                "price": base_price + 0.5 * (k == 0),
                "expected_points": 6.0 - 0.4 * k + (1.5 if pos == "MID" and k == 0 else 0.0),
            })
            fid += 1
    pool = pd.DataFrame(rows)
    squad = solve_free_hit(pool, budget=100.0)
    assert len(squad) == 15
    assert int(squad["start"].sum()) == 11
    assert int(squad["captain"].sum()) == 1
    assert int(squad["vice"].sum()) == 1
    assert squad["price"].sum() <= 100.0 + 1e-9
    assert squad.groupby("team").size().max() <= 3
    assert squad["position"].value_counts().to_dict() == {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}

    # Test formation-preserving autosub & vice-captain fallback directly on a crafted squad:
    # Start 3-5-2; 1 starting DEF blanks (0 mins) and Captain blanks (0 mins).
    # Bench order: B1=MID (played, 10 pts), B2=DEF (played, 6 pts), B3=FWD (played, 8 pts).
    # Because XI only has 2 playing DEFs, B1 (MID) MUST be skipped and B2 (DEF) MUST come on!
    crafted = pd.DataFrame([
        # Starting XI: 1 GK, 3 DEF, 5 MID, 2 FWD
        {"fpl_id": 1, "web_name": "GK1", "position": "GK", "price": 5.0, "expected_points": 4.0, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 90, "actual_points": 6, "actual_xpts": 4.5},
        {"fpl_id": 2, "web_name": "D1", "position": "DEF", "price": 5.0, "expected_points": 4.5, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 0, "actual_points": 0, "actual_xpts": 0.0},
        {"fpl_id": 3, "web_name": "D2", "position": "DEF", "price": 5.0, "expected_points": 4.4, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 90, "actual_points": 6, "actual_xpts": 4.0},
        {"fpl_id": 4, "web_name": "D3", "position": "DEF", "price": 5.0, "expected_points": 4.3, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 90, "actual_points": 2, "actual_xpts": 3.0},
        {"fpl_id": 5, "web_name": "M1_C", "position": "MID", "price": 10.0, "expected_points": 7.5, "start": 1, "captain": 1, "vice": 0, "bench": -1, "actual_minutes": 0, "actual_points": 0, "actual_xpts": 0.0},
        {"fpl_id": 6, "web_name": "M2_V", "position": "MID", "price": 8.0, "expected_points": 6.5, "start": 1, "captain": 0, "vice": 1, "bench": -1, "actual_minutes": 90, "actual_points": 12, "actual_xpts": 7.0},
        {"fpl_id": 7, "web_name": "M3", "position": "MID", "price": 6.0, "expected_points": 5.0, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 90, "actual_points": 2, "actual_xpts": 2.5},
        {"fpl_id": 8, "web_name": "M4", "position": "MID", "price": 6.0, "expected_points": 4.9, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 90, "actual_points": 2, "actual_xpts": 2.5},
        {"fpl_id": 9, "web_name": "M5", "position": "MID", "price": 6.0, "expected_points": 4.8, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 90, "actual_points": 2, "actual_xpts": 2.5},
        {"fpl_id": 10, "web_name": "F1", "position": "FWD", "price": 9.0, "expected_points": 6.0, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 90, "actual_points": 5, "actual_xpts": 4.0},
        {"fpl_id": 11, "web_name": "F2", "position": "FWD", "price": 7.0, "expected_points": 5.5, "start": 1, "captain": 0, "vice": 0, "bench": -1, "actual_minutes": 90, "actual_points": 2, "actual_xpts": 3.0},
        # Bench: GK=0, B1=MID(10), B2=DEF(6), B3=FWD(8)
        {"fpl_id": 12, "web_name": "GK2", "position": "GK", "price": 4.0, "expected_points": 2.0, "start": 0, "captain": 0, "vice": 0, "bench": 0, "actual_minutes": 90, "actual_points": 9, "actual_xpts": 5.0},
        {"fpl_id": 13, "web_name": "B1_M", "position": "MID", "price": 5.0, "expected_points": 3.5, "start": 0, "captain": 0, "vice": 0, "bench": 1, "actual_minutes": 90, "actual_points": 10, "actual_xpts": 6.0},
        {"fpl_id": 14, "web_name": "B2_D", "position": "DEF", "price": 4.5, "expected_points": 3.0, "start": 0, "captain": 0, "vice": 0, "bench": 2, "actual_minutes": 90, "actual_points": 6, "actual_xpts": 4.0},
        {"fpl_id": 15, "web_name": "B3_F", "position": "FWD", "price": 5.0, "expected_points": 2.5, "start": 0, "captain": 0, "vice": 0, "bench": 3, "actual_minutes": 90, "actual_points": 8, "actual_xpts": 5.0},
    ])
    # Here 2 starters blanked (1 DEF, 1 MID -> 2 open slots).
    # B1 (MID) enters first (leaves 1 open slot and 1 needed DEF -> valid!), then B2 (DEF) enters (3 DEF, 5 MID, 2 FWD -> valid!).
    res = score_free_hit(crafted, xpts_col="actual_xpts")
    assert res["captain_used"] == "V"
    assert res["captain_bonus"] == 12.0
    assert res["autosubs"] == 2
    assert res["playing_xi"] == 11
    # XI: 6 + 6 + 2 + 12 + 2 + 2 + 2 + 5 + 2 + B1(10) + B2(6) = 55; + Vice(12) = 67
    assert res["total_points"] == 67.0

    # Now make M1_C play (only 1 open slot, DEF=2): B1 (MID) MUST be skipped and B2 (DEF) MUST come on!
    crafted.loc[crafted["fpl_id"] == 5, ["actual_minutes", "actual_points"]] = [90, 8]
    res2 = score_free_hit(crafted, xpts_col="actual_xpts")
    assert res2["captain_used"] == "C"
    assert res2["captain_bonus"] == 8.0
    assert res2["autosubs"] == 1
    # XI: 6 + 6 + 2 + 8 + 12 + 2 + 2 + 2 + 5 + 2 + B2(6) = 53; + Cap(8) = 61
    assert res2["total_points"] == 61.0


def test_poisson_mle_schedule_adjusted_features_are_causal_and_penalize_soft_schedules():
    from src.features import compute_rolling_features
    from src.models.clean_sheet import CleanSheetModel

    # 3 clubs: Fortress (concedes 0.2 xG), Leaky (concedes 3.0 xG), MidA, MidB.
    # GW1-6 establish Fortress's elite defense and Leaky's weak defense.
    # GW7-9: Player_Easy (MidA) plays Leaky 3x at home and scores 0.5 xG/game;
    #        Player_Hard (MidB) plays Fortress 3x away and also scores 0.5 xG/game.
    rows = []
    mid = 1000
    base_date = pd.Timestamp("2024-08-17T14:00:00Z")

    def add_match(gw, home, away, h_pid, a_pid, h_xg, a_xg, h_g, a_g):
        nonlocal mid
        mid += 1
        dt = base_date + pd.Timedelta(days=7 * (gw - 1))
        for team, opp, ih, pid, xg, g in [
            (home, away, 1, h_pid, h_xg, h_g),
            (away, home, 0, a_pid, a_xg, a_g),
        ]:
            rows.append({
                "match_id": mid,
                "season": "2024/2025",
                "gameweek": gw,
                "match_date": dt,
                "player_id": pid,
                "player_name": f"P{pid}",
                "team": team,
                "opponent": opp,
                "is_home": ih,
                "position": 3,
                "minutes": 90,
                "goals": g,
                "assists": 0,
                "xg": xg,
                "npxg": xg,
                "xa": 0.2,
                "shots": 3,
                "key_passes": 1,
                "own_goal": 0,
                "yellow_cards": 0,
                "red_cards": 0,
                "saves": 0,
                "tackles": 1,
                "interceptions": 1,
                "clearances": 1,
                "blocks": 0,
                "recoveries": 2,
                "fouls_committed": 1,
                "touches": 40,
                "accurate_passes": 25,
                "passes_attempted": 30,
                "shots_on_target": 1,
            })

    # GW1-6: Fortress beats Leaky 3-0 every week; MidA vs MidB 1-1
    for gw in range(1, 7):
        add_match(gw, "Fortress", "Leaky", 1, 2, 3.0, 0.2, 3, 0)
        add_match(gw, "MidA", "MidB", 3, 4, 1.2, 1.2, 1, 1)

    # GW7-9: MidA (pid=3) gets 0.5 xG/game at home vs Leaky; MidB (pid=4) gets 0.5 xG/game away vs Fortress
    for gw in range(7, 10):
        add_match(gw, "MidA", "Leaky", 3, 2, 0.5, 0.5, 1, 0)
        add_match(gw, "Fortress", "MidB", 1, 4, 2.0, 0.5, 2, 1)

    # GW10: MidA plays MidB (evaluation row reading GW7-9 history!)
    add_match(10, "MidA", "MidB", 3, 4, 1.0, 1.0, 1, 1)

    df_raw = pd.DataFrame(rows)
    feat = compute_rolling_features(df_raw.copy(), verbose=False)

    # Strict causality check: mutate GW10 outcomes heavily and verify GW1-9 adjusted features are bit-identical
    df_mut = df_raw.copy()
    df_mut.loc[df_mut["gameweek"] == 10, ["goals", "xg", "npxg"]] = 9.0
    feat_mut = compute_rolling_features(df_mut, verbose=False)
    check_cols = [
        "adj_xg_per90_roll3", "adj_npxg_per90_roll3", "adj_xa_per90_roll3",
        "player_sos_att_roll3", "adj_team_xg_roll5", "adj_team_xga_roll5",
        "adj_opp_xga_roll5", "adj_xg_trend",
    ]
    pre = feat["gameweek"] <= 9
    for col in check_cols:
        assert np.allclose(
            feat.loc[pre, col].to_numpy(float),
            feat_mut.loc[pre, col].to_numpy(float),
            equal_nan=True,
        ), f"Leakage detected in {col}"

    # At GW10, both pid=3 and pid=4 had IDENTICAL raw 0.50 xG/90 over GW7-9,
    # but pid=3 faced Leaky at home (easy!) while pid=4 faced Fortress away (hard!).
    r_easy = feat[(feat["gameweek"] == 10) & (feat["player_id"] == 3)].iloc[0]
    r_hard = feat[(feat["gameweek"] == 10) & (feat["player_id"] == 4)].iloc[0]
    assert np.isclose(r_easy["xg_per90_roll3"], r_hard["xg_per90_roll3"], atol=1e-6)
    assert r_easy["player_sos_att_roll3"] > 1.15
    assert r_hard["player_sos_att_roll3"] < 0.85
    assert r_hard["adj_xg_per90_roll3"] > r_easy["adj_xg_per90_roll3"] * 1.4

    # CleanSheetModel team features also populate schedule-adjusted rolls and excess tokens
    teams = CleanSheetModel().prepare_team_features(df_raw)
    for col in ("adj_team_xga_roll5", "adj_opp_xg_roll5", "team_xg_excess", "team_xga_excess"):
        assert col in teams.columns
        assert teams[col].notna().any()


def test_reconcile_team_attack_rates_calibration_cov_cap_dgw_and_guard():
    # Build 3 fixture sides:
    #  1) FavClub (match 1): 11 starters * 90 = 990 mins, raw sum_g = 1.60, sum_a = 1.20, pred_tg = 2.00
    #  2) OverMinClub (match 1): 12 players * 90 = 1080 mins (>990!), raw sum_g = 1.20, sum_a = 1.00, pred_tg = 1.00
    #     Because cov is capped at 1.0, OverMinClub MUST be scaled DOWN (never boosted by 1080/990).
    #  3) FavClub DGW fixture 2 (match 2): same club, different match_id, pred_tg = 1.20 -> independent group.
    #  4) SparseClub (match 3): only 2 players * 90 = 180 mins (<450 guard) -> exact 1.0 multiplier.
    rows = []
    for i in range(11):
        rows.append({"match_id": 1, "team": "FavClub", "pred_team_goals": 2.00,
                     "g": 1.60 / 11, "a": 1.20 / 11, "p_app": 1.0, "mins": 90.0})
    for i in range(12):
        rows.append({"match_id": 1, "team": "OverMinClub", "pred_team_goals": 1.00,
                     "g": 1.20 / 12, "a": 1.00 / 12, "p_app": 1.0, "mins": 90.0})
    for i in range(11):
        rows.append({"match_id": 2, "team": "FavClub", "pred_team_goals": 1.20,
                     "g": 1.60 / 11, "a": 1.20 / 11, "p_app": 1.0, "mins": 90.0})
    for i in range(2):
        rows.append({"match_id": 3, "team": "SparseClub", "pred_team_goals": 2.00,
                     "g": 0.20, "a": 0.15, "p_app": 1.0, "mins": 90.0})
    df = pd.DataFrame(rows)

    g_rec, a_rec, mg, ma = reconcile_team_attack_rates(
        df, df["g"].to_numpy(), df["a"].to_numpy(), df["p_app"].to_numpy(), df["mins"].to_numpy(),
        gamma=DEFAULT_RECONCILE_GAMMA,
    )
    # 1) FavClub match 1 lifted toward 0.95*2.00=1.90 goals and 0.85*2.00=1.70 assists with gamma=0.75
    m1 = (df["match_id"] == 1) & (df["team"] == "FavClub")
    assert np.allclose(mg[m1], (DEFAULT_GOAL_PER_TEAM_GOAL * 2.00 / 1.60) ** DEFAULT_RECONCILE_GAMMA)
    assert np.allclose(ma[m1], (DEFAULT_ASSIST_PER_TEAM_GOAL * 2.00 / 1.20) ** DEFAULT_RECONCILE_GAMMA)

    # 2) OverMinClub (1080 mins > 990) MUST have cov=1.0 (not 1080/990), so scaled strictly down
    m2 = (df["match_id"] == 1) & (df["team"] == "OverMinClub")
    assert np.allclose(mg[m2], (DEFAULT_GOAL_PER_TEAM_GOAL * 1.00 / 1.20) ** DEFAULT_RECONCILE_GAMMA)
    assert np.all(mg[m2] < 1.0) and np.all(ma[m2] < 1.0)

    # 3) FavClub DGW match 2 reconciled independently downward (pred_tg=1.20 < raw 1.60)
    m3 = (df["match_id"] == 2) & (df["team"] == "FavClub")
    assert np.allclose(mg[m3], (DEFAULT_GOAL_PER_TEAM_GOAL * 1.20 / 1.60) ** DEFAULT_RECONCILE_GAMMA)
    assert np.all(mg[m3] < 1.0)

    # 4) SparseClub (<450 mins) left untouched at exact 1.0
    m4 = df["team"] == "SparseClub"
    assert np.allclose(mg[m4], 1.0) and np.allclose(ma[m4], 1.0)
    assert np.allclose(g_rec[m4], df.loc[m4, "g"].to_numpy())

    # 5) Full gamma=1.0 hits exact 0.95*ptg and 0.85*ptg team sums on FavClub match 1
    g1, a1, _, _ = reconcile_team_attack_rates(
        df, df["g"].to_numpy(), df["a"].to_numpy(), df["p_app"].to_numpy(), df["mins"].to_numpy(),
        gamma=1.0,
    )
    assert np.isclose(g1[m1].sum(), DEFAULT_GOAL_PER_TEAM_GOAL * 2.00)
    assert np.isclose(a1[m1].sum(), DEFAULT_ASSIST_PER_TEAM_GOAL * 2.00)

    # 6) gamma=0.0 is an exact no-op
    g0, a0, mg0, ma0 = reconcile_team_attack_rates(
        df, df["g"].to_numpy(), df["a"].to_numpy(), df["p_app"].to_numpy(), df["mins"].to_numpy(),
        gamma=0.0,
    )
    assert np.allclose(mg0, 1.0) and np.allclose(ma0, 1.0)
    assert np.allclose(g0, df["g"].to_numpy()) and np.allclose(a0, df["a"].to_numpy())


def test_minutes_position_p60_and_gk_floor_preserve_valid_simplex():
    from types import SimpleNamespace
    from src.models.minutes import (
        LISTED_GK_STARTER_APPEAR,
        LISTED_STARTER_APPEAR,
        POSITION_P60_GIVEN_START,
        MinutesModel,
    )

    model = MinutesModel()
    model.is_fitted = True
    model.classifier = SimpleNamespace(predict_proba=lambda frame: np.full(len(frame), 0.5))
    model.starter_model = SimpleNamespace(predict=lambda frame: np.full(len(frame), 88.0))
    model.sub_model = SimpleNamespace(predict=lambda frame: np.full(len(frame), 20.0))

    frame = pd.DataFrame({
        "fpl_position": ["GK", "DEF", "MID", "FWD"],
        "is_gk": [1, 0, 0, 0],
        "is_def": [0, 1, 0, 0],
    })
    # Full lineup weight (1.0): exact position p60_given_start & GK 0.99 appear floor
    prob_full, _ = model.predict_distribution(
        frame, appear_prob=np.full(4, 0.2), lineup_p_start=np.ones(4),
        lineup_weight=1.0, cap_keepers=True,
    )
    assert np.all(prob_full >= -1e-12)
    np.testing.assert_allclose(prob_full.sum(axis=1), 1.0)
    np.testing.assert_allclose(
        prob_full[:, 2],
        [POSITION_P60_GIVEN_START["GK"], POSITION_P60_GIVEN_START["DEF"],
         POSITION_P60_GIVEN_START["MID"], POSITION_P60_GIVEN_START["FWD"]],
    )
    np.testing.assert_allclose(
        1.0 - prob_full[:, 0],
        [LISTED_GK_STARTER_APPEAR, LISTED_STARTER_APPEAR,
         LISTED_STARTER_APPEAR, LISTED_STARTER_APPEAR],
    )

    # Standard 0.7 lineup weight with keeper cap: still valid non-negative simplex
    prob_std, _ = model.predict_distribution(
        frame, appear_prob=np.array([0.95, 0.90, 0.90, 0.90]),
        lineup_p_start=np.ones(4), lineup_weight=0.7, cap_keepers=True,
    )
    assert np.all(prob_std >= 0.0)
    np.testing.assert_allclose(prob_std.sum(axis=1), 1.0)
    # DEF 60+ strictly exceeds MID/FWD 60+ under identical history
    assert prob_std[1, 2] > prob_std[2, 2]
    assert np.isclose(prob_std[2, 2], prob_std[3, 2])

    # Nailed GK/DEF ironman (e.g. Gabriel: appear=0.976, p60_cond=0.984 -> p60=0.960)
    # must NOT be pulled down to 0.94 when RotoWire confirms them as a starter.
    iron_model = MinutesModel()
    iron_model.is_fitted = True
    iron_model.classifier = SimpleNamespace(predict_proba=lambda f: np.full(len(f), 0.984))
    iron_model.starter_model = SimpleNamespace(predict=lambda f: np.full(len(f), 89.5))
    iron_model.sub_model = SimpleNamespace(predict=lambda f: np.full(len(f), 20.0))
    prob_iron, _ = iron_model.predict_distribution(
        frame, appear_prob=np.full(4, 0.976), lineup_p_start=np.ones(4),
        lineup_weight=0.7, cap_keepers=True,
    )
    assert np.all(prob_iron >= 0.0)
    np.testing.assert_allclose(prob_iron.sum(axis=1), 1.0)
    # DEF preserves full 0.976 * 0.984 = 0.9604 instead of shrinking toward 0.94
    np.testing.assert_allclose(prob_iron[1, 2], 0.976 * 0.984, atol=1e-6)
    # GK blends raw 0.9604 with its 0.985 starter p60 floor (never dragged down)
    np.testing.assert_allclose(prob_iron[0, 2], 0.3 * (0.976 * 0.984) + 0.7 * 0.985, atol=1e-6)


def test_defcon_points_awarded_for_sub_60_appearances_but_not_dnp():
    from src.models.bonus import score_simulations
    from src.pipeline import FPL_POINTS

    # 4 players: DEF(50', dc=10 -> 2), MID(50', dc=12 -> 2), DEF(0', dc=10 -> 0), FWD(50', dc=12 -> 0)
    frame = pd.DataFrame({
        "fpl_position": ["DEF", "MID", "DEF", "FWD"],
        "defcon_position": ["DEF", "MID", "DEF", "FWD"],
    })
    sims = {
        "minutes": np.array([[50.0, 50.0, 0.0, 50.0]]),
        "goals": np.zeros((1, 4)),
        "assists": np.zeros((1, 4)),
        "cs": np.zeros((1, 4)),
        "goals_against": np.zeros((1, 4)),
        "saves": np.zeros((1, 4)),
        "defcon": np.array([[10.0, 12.0, 10.0, 12.0]]),
        "bonus": np.zeros((1, 4)),
        "yellows": np.zeros((1, 4)),
        "reds": np.zeros((1, 4)),
    }
    scored = score_simulations(frame, sims, FPL_POINTS)
    np.testing.assert_allclose(scored["exp_defcon_pts"].mean(axis=0), [2.0, 2.0, 0.0, 0.0])


def test_compute_defcon_regime_scale_is_causal_and_position_specific():
    from src.models.neural import compute_defcon_regime_scale

    # 1) Pre-2025/26 training window returns exact 1.0 no-op
    pre = pd.DataFrame({
        "season": ["2024/2025"] * 500,
        "defcon_position": ["DEF"] * 250 + ["MID"] * 250,
        "minutes": [90.0] * 500,
        "defcon": [6.5] * 250 + [9.0] * 250,
    })
    assert compute_defcon_regime_scale(pre) == {"DEF": 1.0, "MID": 1.0}

    # 2) Mixed 2023/24-2025/26 window with shift: DEF +10% in 25/26, MID -4% in 25/26.
    #    Include ineligible GK/FWD rows and <60' cameos that must be ignored.
    rows = []
    # 2024/2025: 200 DEF at 7.0/90, 200 MID at 9.0/90
    for _ in range(200):
        rows.append({"season": "2024/2025", "defcon_position": "DEF", "minutes": 90.0, "defcon": 7.0})
        rows.append({"season": "2024/2025", "defcon_position": "MID", "minutes": 90.0, "defcon": 9.0})
    # 2025/2026: 250 DEF at 7.7/90, 250 MID at 8.64/90
    for _ in range(250):
        rows.append({"season": "2025/2026", "defcon_position": "DEF", "minutes": 90.0, "defcon": 7.7})
        rows.append({"season": "2025/2026", "defcon_position": "MID", "minutes": 90.0, "defcon": 8.64})
    # Noise rows that MUST be excluded (<60' cameo, FWD, pre-2023/24 season)
    for _ in range(100):
        rows.append({"season": "2025/2026", "defcon_position": "DEF", "minutes": 30.0, "defcon": 20.0})
        rows.append({"season": "2025/2026", "defcon_position": "FWD", "minutes": 90.0, "defcon": 20.0})
        rows.append({"season": "2022/2023", "defcon_position": "DEF", "minutes": 90.0, "defcon": 1.0})

    train = pd.DataFrame(rows)
    scales = compute_defcon_regime_scale(train)
    expected_def = 7.7 / ((200 * 7.0 + 250 * 7.7) / 450)
    expected_mid = 8.64 / ((200 * 9.0 + 250 * 8.64) / 450)
    assert np.isclose(scales["DEF"], expected_def, atol=1e-6)
    assert np.isclose(scales["MID"], expected_mid, atol=1e-6)
    assert scales["DEF"] > 1.0 and scales["MID"] < 1.0

    # 3) Below min_total_rows threshold returns exact 1.0 no-op
    tiny_post = compute_defcon_regime_scale(train, min_total_rows=1000)
    assert tiny_post == {"DEF": 1.0, "MID": 1.0}


def test_atgs_parse_match_and_power_devig_blend():
    from src.odds import (
        DEFAULT_ATGS_WEIGHT,
        attach_atgs_odds,
        blend_atgs_goals,
        parse_atgs_event_payload,
    )

    # 1) Parse one realistic Odds API payload (3 UK books including betfair_ex_uk + 1-book outlier)
    payload = {
        "home_team": "Coventry City",
        "away_team": "Aston Villa",
        "commence_time": "2026-12-13T16:30:00Z",
        "bookmakers": [
            {
                "key": "betfair_ex_uk",
                "markets": [{
                    "key": "player_goal_scorer_anytime",
                    "outcomes": [
                        {"name": "Yes", "description": "Nicolas Jackson", "price": 2.14},
                        {"name": "Yes", "description": "Emiliano Buendia Stati", "price": 3.00},
                        {"name": "Yes", "description": "Alysson Edward", "price": 3.40},
                        {"name": "Yes", "description": "Johan Manzambi", "price": 3.40},
                        {"name": "Yes", "description": "Joao Victor Gomes da Silva", "price": 7.00},
                        {"name": "Yes", "description": "Matty Cash", "price": 10.00},
                        {"name": "Yes", "description": "Pau Torres", "price": 12.00},
                        {"name": "Yes", "description": "Brian Madjo", "price": 2.15},
                    ],
                }],
            },
            {
                "key": "williamhill",
                "markets": [{
                    "key": "player_goal_scorer_anytime",
                    "outcomes": [
                        {"name": "Yes", "description": "Nicolas Jackson", "price": 2.05},
                        {"name": "Yes", "description": "Emiliano Buendia Stati", "price": 2.95},
                        {"name": "Yes", "description": "Alysson Edward", "price": 2.80},
                        {"name": "Yes", "description": "Johan Manzambi", "price": 3.25},
                        {"name": "Yes", "description": "Joao Victor Gomes da Silva", "price": 5.50},
                        {"name": "Yes", "description": "Matty Cash", "price": 11.00},
                        {"name": "Yes", "description": "Pau Torres", "price": 11.50},
                        {"name": "Yes", "description": "Brian Madjo", "price": 2.15},
                        {"name": "Yes", "description": "Thin Outlier", "price": 1.50},
                    ],
                }],
            },
        ],
    }
    atgs = parse_atgs_event_payload(payload, season="2026/2027")
    assert not atgs.empty
    assert set(atgs["home_norm"]) == {"coventry city"}
    assert set(atgs["away_norm"]) == {"aston villa"}
    nj = atgs[atgs["raw_player_name"] == "Nicolas Jackson"].iloc[0]
    assert nj["n_books"] == 2 and np.isclose(nj["bf_back_odds"], 2.14)
    assert np.isclose(nj["med_odds"], 2.095)

    # 2) Attach onto Villa frame: full legal names must match cleanly, 1-book non-Betfair outlier filtered
    villa = pd.DataFrame([
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "GK",  "player_name": "Zion Suzuki",      "pred_appear_prob": 0.99, "pred_minutes": 89.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.001},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "FWD", "player_name": "Nicolas Jackson",  "pred_appear_prob": 0.95, "pred_minutes": 78.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.36},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Emiliano Buendía", "pred_appear_prob": 0.95, "pred_minutes": 76.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.18},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Alysson Edward",   "pred_appear_prob": 0.95, "pred_minutes": 74.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.20},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Johan Manzambi",   "pred_appear_prob": 0.95, "pred_minutes": 72.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.20},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "João Gomes",       "pred_appear_prob": 0.95, "pred_minutes": 75.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.05},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "DEF", "player_name": "Matty Cash",       "pred_appear_prob": 0.95, "pred_minutes": 82.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.04},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "DEF", "player_name": "Pau Torres",       "pred_appear_prob": 0.95, "pred_minutes": 88.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.04},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "DEF", "player_name": "Ian Maatsen",      "pred_appear_prob": 0.95, "pred_minutes": 85.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.05},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "DEF", "player_name": "Victor Lindelöf",  "pred_appear_prob": 0.95, "pred_minutes": 88.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.03},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Boubacar Kamara",  "pred_appear_prob": 0.95, "pred_minutes": 74.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.04},
        # Benched striker (25' cameo) with starter-priced ATGS line (2.15)
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "FWD", "player_name": "Brian Madjo",      "pred_appear_prob": 0.80, "pred_minutes": 25.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.12},
        # Single-book non-Betfair outlier must NOT match
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Thin Outlier",     "pred_appear_prob": 0.50, "pred_minutes": 20.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.05},
    ])
    attached = attach_atgs_odds(villa, atgs, min_books=2, verbose=False)
    # Full legal names matched: Buendía, João Gomes, Jackson, Madjo
    for nm in ("Nicolas Jackson", "Emiliano Buendía", "João Gomes", "Brian Madjo"):
        assert pd.notna(attached.loc[attached["player_name"] == nm, "mkt_atgs_odds"].iloc[0]), f"Failed to match {nm}"
    assert pd.isna(attached.loc[attached["player_name"] == "Thin Outlier", "mkt_atgs_odds"].iloc[0])

    # 3) Power-devigged blend lifts Jackson (0.36 -> >0.42), keeps GK untouched, scales benched Madjo by minutes!
    g_raw = attached["pred_exp_goals"].to_numpy(float)
    g_new, n_blended, n_sides = blend_atgs_goals(
        attached, g_raw,
        attached["pred_appear_prob"].to_numpy(float),
        attached["pred_minutes"].to_numpy(float),
        weight=DEFAULT_ATGS_WEIGHT,
    )
    assert n_sides == 1 and n_blended == 8
    idx_gk = attached.index[attached["player_name"] == "Zion Suzuki"][0]
    idx_nj = attached.index[attached["player_name"] == "Nicolas Jackson"][0]
    idx_eb = attached.index[attached["player_name"] == "Emiliano Buendía"][0]
    idx_bm = attached.index[attached["player_name"] == "Brian Madjo"][0]
    assert np.isclose(g_new[idx_gk], g_raw[idx_gk])          # GK untouched
    assert g_new[idx_nj] > g_raw[idx_nj] + 0.03              # Jackson lifted significantly
    assert g_new[idx_eb] > g_raw[idx_eb] + 0.02              # Buendía lifted
    assert g_new[idx_bm] < g_new[idx_nj] * 0.45              # Benched 25' Madjo scaled cleanly by minutes!

    # 4) weight=0 is exact no-op
    g_noop, nb0, ns0 = blend_atgs_goals(
        attached, g_raw, attached["pred_appear_prob"].to_numpy(float),
        attached["pred_minutes"].to_numpy(float), weight=0.0,
    )
    assert nb0 == 0 and ns0 == 0
    np.testing.assert_allclose(g_noop, g_raw)
