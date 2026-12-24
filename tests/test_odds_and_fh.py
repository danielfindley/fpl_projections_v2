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
        gamma=DEFAULT_RECONCILE_GAMMA, goal_share_tau=1.0,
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
    #    (even with default goal_share_tau=1.10!)
    g1, a1, _, _ = reconcile_team_attack_rates(
        df, df["g"].to_numpy(), df["a"].to_numpy(), df["p_app"].to_numpy(), df["mins"].to_numpy(),
        gamma=1.0,
    )
    assert np.isclose(g1[m1].sum(), DEFAULT_GOAL_PER_TEAM_GOAL * 2.00)
    assert np.isclose(a1[m1].sum(), DEFAULT_ASSIST_PER_TEAM_GOAL * 2.00)

    # 6) gamma=0.0 is an exact no-op (even with goal_share_tau=1.10)
    g0, a0, mg0, ma0 = reconcile_team_attack_rates(
        df, df["g"].to_numpy(), df["a"].to_numpy(), df["p_app"].to_numpy(), df["mins"].to_numpy(),
        gamma=0.0,
    )
    assert np.allclose(mg0, 1.0) and np.allclose(ma0, 1.0)
    assert np.allclose(g0, df["g"].to_numpy()) and np.allclose(a0, df["a"].to_numpy())

    # 7) Default goal_share_tau is 1.0 (no-op); explicit tau > 1.0 still sharpens #9 share
    from src.odds import DEFAULT_GOAL_SHARE_TAU
    assert DEFAULT_GOAL_SHARE_TAU == 1.0
    star_df = pd.DataFrame([
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.65, "a": 0.15, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.25, "a": 0.25, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.25, "a": 0.25, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.20, "a": 0.20, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.15, "a": 0.20, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.10, "a": 0.10, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.05, "a": 0.10, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.05, "a": 0.05, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.05, "a": 0.05, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.05, "a": 0.05, "p_app": 1.0, "mins": 90.0},
        {"match_id": 9, "team": "City", "pred_team_goals": 2.0, "g": 0.001, "a": 0.0, "p_app": 1.0, "mins": 90.0},
    ])
    g_flat, _, _, _ = reconcile_team_attack_rates(
        star_df, star_df["g"].to_numpy(), star_df["a"].to_numpy(),
        star_df["p_app"].to_numpy(), star_df["mins"].to_numpy(),
        gamma=DEFAULT_RECONCILE_GAMMA, goal_share_tau=1.0,
    )
    g_sharp, _, _, _ = reconcile_team_attack_rates(
        star_df, star_df["g"].to_numpy(), star_df["a"].to_numpy(),
        star_df["p_app"].to_numpy(), star_df["mins"].to_numpy(),
        gamma=DEFAULT_RECONCILE_GAMMA, goal_share_tau=1.10,
    )
    assert (g_sharp[0] / g_sharp.sum()) > (g_flat[0] / g_flat.sum()) + 0.02
    assert g_sharp[6] < g_flat[6]  # low-rate defender trimmed relative to striker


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
    # DEF and FWD preserve full 0.976 * 0.984 = 0.9604 instead of shrinking toward 0.94 / 0.90
    np.testing.assert_allclose(prob_iron[1, 2], 0.976 * 0.984, atol=1e-6)
    np.testing.assert_allclose(prob_iron[3, 2], 0.976 * 0.984, atol=1e-6)
    # MID is NOT guarded and blends toward its 0.90 starter p60 floor
    np.testing.assert_allclose(prob_iron[2, 2], 0.3 * (0.976 * 0.984) + 0.7 * 0.90, atol=1e-6)
    # GK blends raw 0.9604 with its 0.985 starter p60 floor (never dragged down)
    np.testing.assert_allclose(prob_iron[0, 2], 0.3 * (0.976 * 0.984) + 0.7 * 0.985, atol=1e-6)
    # FWD fallback via is_fwd when fpl_position is absent also activates the guard
    fwd_only = pd.DataFrame({"is_gk": [0], "is_def": [0], "is_fwd": [1]})
    prob_fwd_fb, _ = iron_model.predict_distribution(
        fwd_only, appear_prob=np.array([0.976]), lineup_p_start=np.array([1.0]),
        lineup_weight=0.7, cap_keepers=True,
    )
    np.testing.assert_allclose(prob_fwd_fb[0, 2], 0.976 * 0.984, atol=1e-6)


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


def test_neural_goals_mean_pool_and_hybrid_xg_target():
    import torch
    from src.models.neural import (
        EventNet,
        GOALS_STATIC,
        GOALS_XG_ALPHA,
        SeqEncoder,
        compute_goal_xg_conversion,
    )

    # 1) GOALS_STATIC focuses on attacking features and excludes keeper/defcon noise
    assert len(GOALS_STATIC) < 220
    assert "xg_per90_roll10" in GOALS_STATIC and "lifetime_xg_per90" in GOALS_STATIC
    assert "saves_per90_roll5" not in GOALS_STATIC and "clearances_per90_roll5" not in GOALS_STATIC

    # 2) SeqEncoder(pool='mean') preserves (B, 2*d) shape and ignores padded slots
    torch.manual_seed(0)
    enc = SeqEncoder(n_in=4, d=8, length=5, kind="transformer", heads=2, layers=1, dropout=0.0, pool="mean")
    enc.eval()
    tok = torch.randn(2, 5, 4)
    mask = torch.tensor([[True, True, False, False, False], [True, True, True, True, True]])
    q = torch.randn(2, 8)
    with torch.no_grad():
        out = enc(tok, mask, q)
    assert out.shape == (2, 16)
    assert torch.isfinite(out).all()

    # 3) Strictly in-train positional goal/xG conversion ratios + GK sparse fallback
    rows = []
    for _ in range(60):
        rows.append({"fpl_position": "DEF", "goals": 0.08, "xg": 0.10})   # 0.80 conversion
        rows.append({"fpl_position": "MID", "goals": 0.25, "xg": 0.25})   # 1.00 conversion
        rows.append({"fpl_position": "FWD", "goals": 0.45, "xg": 0.50})   # 0.90 conversion
        rows.append({"fpl_position": "GK",  "goals": 0.01, "xg": 0.005})  # total xG=0.3 < 5.0 -> fallback 1.0
    tr = pd.DataFrame(rows)
    conv = compute_goal_xg_conversion(tr)
    assert np.isclose(conv["DEF"], 0.80, atol=1e-5)
    assert np.isclose(conv["MID"], 1.00, atol=1e-5)
    assert np.isclose(conv["FWD"], 0.90, atol=1e-5)
    assert np.isclose(conv["GK"], 1.00, atol=1e-5)

    # 4) EventNet._targets keeps pure actual goals in col 1 (for validation) and
    #    conversion-calibrated hybrid target in col 12 (with NaN xG falling back to goals)
    sample = pd.DataFrame([
        {"match_id": 1, "player_id": 1, "team": "Arsenal", "opponent": "Chelsea", "season": "2025/2026", "minutes": 90,
         "goals": 0.0, "xg": 0.80, "assists": 0, "defcon": 0, "defcon_position": "FWD",
         "fpl_position": "FWD", "saves": 0, "is_gk": 0, "fouls_committed": 0, "yellow_cards": 0},
        {"match_id": 1, "player_id": 2, "team": "Arsenal", "opponent": "Chelsea", "season": "2025/2026", "minutes": 90,
         "goals": 1.0, "xg": 0.20, "assists": 0, "defcon": 8, "defcon_position": "DEF",
         "fpl_position": "DEF", "saves": 0, "is_gk": 0, "fouls_committed": 1, "yellow_cards": 0},
        {"match_id": 1, "player_id": 3, "team": "Arsenal", "opponent": "Chelsea", "season": "2025/2026", "minutes": 90,
         "goals": 2.0, "xg": np.nan, "assists": 0, "defcon": 0, "defcon_position": "FWD",
         "fpl_position": "FWD", "saves": 0, "is_gk": 0, "fouls_committed": 0, "yellow_cards": 0},
    ])
    T = EventNet._targets(sample, goals_xg_alpha=GOALS_XG_ALPHA, goal_xg_conv=conv)
    np.testing.assert_allclose(T[:, 1], [0.0, 1.0, 2.0])  # pure actual goals
    expected_tr = [
        0.25 * 0.0 + 0.75 * (0.80 * 0.90),
        0.25 * 1.0 + 0.75 * (0.20 * 0.80),
        2.0,  # NaN xG falls back cleanly to raw goals
    ]
    np.testing.assert_allclose(T[:, 12], expected_tr, atol=1e-5)

    # 5) Verify hi_pct=99.9 on EVENT_GOALS_SPEC preserves extreme elite outliers that 99.5 clips
    from src.models.neural import EVENT_GOALS_SPEC, StaticScaler
    assert EVENT_GOALS_SPEC["hi_pct"] == 99.9
    vals = np.concatenate([np.linspace(0.0, 0.50, 998), [0.85, 0.90]])
    s_df = pd.DataFrame({"lifetime_xg_per90": vals})
    sc_995 = StaticScaler(["lifetime_xg_per90"], hi_pct=99.5).fit(s_df)
    sc_999 = StaticScaler(["lifetime_xg_per90"], hi_pct=99.9).fit(s_df)
    assert sc_999.hi[0] > sc_995.hi[0] + 0.25


def test_baseline_bps_tackles_official_fpl_def_and_pen_share_override():
    from src.models.bonus import BaselineBPSModel, BonusModel

    # 1) Proxy _estimate_baseline_bps uses 1 * tackles (not 2 * tackles)
    est_df = pd.DataFrame({
        "minutes": [90, 90],
        "tackles": [0, 4],
    })
    est = BaselineBPSModel()._estimate_baseline_bps(est_df)
    np.testing.assert_allclose(est.to_numpy(), [6.0, 10.0])

    # 2) Official fpl_clean_sheets / fpl_goals_conceded override full-match _bps_goals_against
    #    Row 0: DEF off at 70' at 0-0 before an 85' conceded goal -> FPL CS=1 (+12), GC=0 -> baseline = 20 - 12 = 8
    #    Row 1: DEF on at 75' (<60') concedes 1 goal -> FPL CS=0, GC=1 (-4) -> baseline = 6 - (-4) = 10
    auth_df = pd.DataFrame({
        "fpl_position": ["DEF", "DEF"],
        "minutes": [70, 15],
        "goals": [0, 0],
        "assists": [0, 0],
        "_bps_goals_against": [1, 1],
        "fpl_clean_sheets": [1.0, 0.0],
        "fpl_goals_conceded": [0.0, 1.0],
        "yellow_cards": [0, 0],
        "red_cards": [0, 0],
        "bps": [20.0, 6.0],
    })
    np.testing.assert_allclose(BaselineBPSModel()._compute_baseline_bps(auth_df), [8.0, 10.0])

    # 3) BonusModel.simulate prefers pred_pen_goal_share over penalty_goal_share_roll10
    sim_df = pd.DataFrame({
        "player_id": [1, 2],
        "player_name": ["Taker", "Fallback"],
        "team": ["Alpha", "Alpha"],
        "opponent": ["Beta", "Beta"],
        "match_id": [1, 1],
        "season": ["2026/2027", "2026/2027"],
        "gameweek": [15, 15],
        "is_home": [1, 1],
        "fpl_position": ["FWD", "FWD"],
        "pred_minutes": [90.0, 90.0],
        "pred_appear_prob": [1.0, 1.0],
        "pred_team_goals": [2.0, 2.0],
        "pred_goals_against": [1.0, 1.0],
        "pred_cs_prob": [0.35, 0.35],
        "pred_exp_goals": [1.0, 1.0],
        "pred_exp_assists": [0.2, 0.2],
        "pred_exp_defcon": [0.0, 0.0],
        "pred_yellow_prob": [0.0, 0.0],
        "pred_red_prob": [0.0, 0.0],
        "pred_exp_saves": [0.0, 0.0],
        "penalty_goal_share_roll10": [0.0, 1.0],
        "pred_pen_goal_share": [1.0, np.nan],
    })
    bm = BonusModel(n_simulations=300)

    class _StubBase:
        def predict(self, f):
            return np.full(len(f), 12.0)

    bm.baseline_model = _StubBase()
    bm.is_fitted = True
    draws = bm.simulate(sim_df, np.tile([0.0, 0.0, 1.0], (2, 1)), np.tile([0.0, 20.0, 90.0], (2, 1)), seed=7)
    # Player 0 uses pred_pen_goal_share=1.0 (all goals are penalties); Player 1 falls back to roll10=1.0
    np.testing.assert_array_equal(draws["penalty_goals"][:, 0], draws["goals"][:, 0])
    np.testing.assert_array_equal(draws["penalty_goals"][:, 1], draws["goals"][:, 1])
    assert draws["goals"][:, 0].sum() > 0 and draws["goals"][:, 1].sum() > 0


def test_causal_penalty_model_allocation_and_np_reconciliation():
    from src.odds import (
        DEFAULT_PENALTY_MODEL,
        allocate_team_penalty_goals,
        fit_causal_penalty_model,
        reconcile_np_and_add_penalties,
    )

    # 1) Tiny frame falls back cleanly to 7-season defaults
    tiny_df = pd.DataFrame({"match_id": [1], "team": ["A"], "minutes": [90], "penalty_goals": [0]})
    tiny_tm = pd.DataFrame({"match_id": [1], "team": ["A"], "opponent": ["B"], "elo_lambda": [1.3]})
    fb = fit_causal_penalty_model(tiny_df, tiny_tm)
    assert np.isclose(fb["a0"], DEFAULT_PENALTY_MODEL["a0"])
    assert np.isclose(fb["b1"], DEFAULT_PENALTY_MODEL["b1"])
    np.testing.assert_allclose(fb["w_taker"], DEFAULT_PENALTY_MODEL["w_taker"])

    # 2) Allocation conserves club penalty goals, zeroes GK, respects taker hierarchy & absence
    squad = pd.DataFrame([
        {"match_id": 10, "team": "City", "pred_team_goals": 2.4, "is_gk": 0,
         "pen_share_roll30": 0.90, "lifetime_pen_xg_per90": 0.14, "pen_xg_per90_roll10": 0.12},
        {"match_id": 10, "team": "City", "pred_team_goals": 2.4, "is_gk": 0,
         "pen_share_roll30": 0.10, "lifetime_pen_xg_per90": 0.03, "pen_xg_per90_roll10": 0.00},
        {"match_id": 10, "team": "City", "pred_team_goals": 2.4, "is_gk": 0,
         "pen_share_roll30": 0.00, "lifetime_pen_xg_per90": 0.00, "pen_xg_per90_roll10": 0.00},
        {"match_id": 10, "team": "City", "pred_team_goals": 2.4, "is_gk": 1,
         "pen_share_roll30": 0.99, "lifetime_pen_xg_per90": 0.50, "pen_xg_per90_roll10": 0.50},
    ])
    np_g90 = np.array([0.75, 0.30, 0.05, 0.01])
    p_app = np.array([0.95, 0.90, 0.90, 0.99])
    cond_m = np.array([86.0, 80.0, 88.0, 90.0])

    uncond_pg, team_pg = allocate_team_penalty_goals(squad, np_g90, p_app, cond_m, DEFAULT_PENALTY_MODEL)
    expected_tpg = DEFAULT_PENALTY_MODEL["a0"] * (2.4 ** DEFAULT_PENALTY_MODEL["b1"])
    assert uncond_pg[3] == 0.0  # GK never takes penalties
    assert np.isclose(uncond_pg.sum(), expected_tpg, atol=1e-6)
    assert uncond_pg[0] > uncond_pg[1] > uncond_pg[2]
    assert uncond_pg[0] <= expected_tpg * (p_app[0] * cond_m[0] / 90.0) + 0.02

    # When primary taker is ruled out (p_app=0), backup inherits the penalty share
    p_app_out = np.array([0.0, 0.95, 0.90, 0.99])
    uncond_pg_out, _ = allocate_team_penalty_goals(squad, np_g90, p_app_out, cond_m, DEFAULT_PENALTY_MODEL)
    assert uncond_pg_out[0] == 0.0
    assert uncond_pg_out[1] > uncond_pg[1] * 2.0
    assert np.isclose(uncond_pg_out.sum(), expected_tpg, atol=1e-6)

    # 3) Full 11-man squad open-play reconciliation + penalty addition
    full_rows = [
        {"match_id": 10, "team": "City", "pred_team_goals": 2.5, "is_gk": 0,
         "pen_share_roll30": 0.90, "lifetime_pen_xg_per90": 0.14, "pen_xg_per90_roll10": 0.12,
         "np_g": 0.55, "a": 0.12, "p_app": 0.95, "m": 88.0},
    ] + [
        {"match_id": 10, "team": "City", "pred_team_goals": 2.5, "is_gk": 0,
         "pen_share_roll30": 0.0, "lifetime_pen_xg_per90": 0.0, "pen_xg_per90_roll10": 0.0,
         "np_g": 0.12, "a": 0.14, "p_app": 0.95, "m": 86.0}
        for _ in range(9)
    ] + [
        {"match_id": 10, "team": "City", "pred_team_goals": 2.5, "is_gk": 1,
         "pen_share_roll30": 0.0, "lifetime_pen_xg_per90": 0.0, "pen_xg_per90_roll10": 0.0,
         "np_g": 0.001, "a": 0.01, "p_app": 0.99, "m": 90.0},
    ]
    fdf = pd.DataFrame(full_rows)
    np_g_raw = fdf["np_g"].to_numpy()
    a_raw = fdf["a"].to_numpy()
    p_a = fdf["p_app"].to_numpy()
    c_m = fdf["m"].to_numpy()
    np_r90 = np_g_raw / (c_m / 90.0)
    tot_g, a_rec, pen_share, cond_pg, mult_g, mult_a = reconcile_np_and_add_penalties(
        fdf, np_g_raw, a_raw, np_r90, p_a, c_m, DEFAULT_PENALTY_MODEL, gamma=0.75,
    )
    assert np.all((pen_share >= 0.0) & (pen_share <= 1.0))
    assert pen_share[0] > 0.15 and pen_share[-1] == 0.0
    assert tot_g[0] > np_g_raw[0] + cond_pg[0]  # both open-play lift & penalty added
    # Even at gamma=0, penalty goals are still added on top of raw open-play goals
    tot_g0, a_rec0, _, cond_pg0, mg0, ma0 = reconcile_np_and_add_penalties(
        fdf, np_g_raw, a_raw, np_r90, p_a, c_m, DEFAULT_PENALTY_MODEL, gamma=0.0,
    )
    np.testing.assert_allclose(mg0, 1.0)
    np.testing.assert_allclose(ma0, 1.0)
    np.testing.assert_allclose(tot_g0, np_g_raw + cond_pg0)
    np.testing.assert_allclose(a_rec0, a_raw)


def test_non_penalty_event_net_targets_and_pipeline_reconcile_wiring():
    from types import SimpleNamespace
    from src.models.neural import (
        BPS_NET_CFG,
        BPS_NET_SPEC,
        EventNet,
        GOALS_XG_ALPHA,
        NP_GOALS_STATIC,
        compute_np_goal_xg_conversion,
    )
    from src.odds import DEFAULT_PENALTY_MODEL
    from src.pipeline import FPLPipeline

    # 1) NP_GOALS_STATIC strips penalty-contaminated columns but keeps npxg / np_goals
    assert len(NP_GOALS_STATIC) > 50
    for col in ("lifetime_xg_per90", "lifetime_goals_per90", "xg_per90_roll10",
                "pen_share_roll30", "lifetime_pen_xg_per90"):
        assert col not in NP_GOALS_STATIC
    assert any(c.startswith("npxg") or c.startswith("adj_npxg") for c in NP_GOALS_STATIC)
    assert BPS_NET_CFG["seeds"] == 5 and BPS_NET_SPEC["ple"] == 8

    # 2) compute_np_goal_xg_conversion computes positional np_goals / npxg ratios
    tr = pd.DataFrame([
        {"fpl_position": "FWD", "np_goals": 0.45, "npxg": 0.50} for _ in range(220)
    ] + [
        {"fpl_position": "DEF", "np_goals": 0.08, "npxg": 0.10} for _ in range(220)
    ])
    conv = compute_np_goal_xg_conversion(tr)
    assert np.isclose(conv["FWD"], 0.90, atol=1e-5)
    assert np.isclose(conv["DEF"], 0.80, atol=1e-5)

    # 3) EventNet._targets(non_penalty_goals=True) uses np_goals/npxg without altering BPS target
    sample = pd.DataFrame([
        {"match_id": 1, "player_id": 1, "team": "Arsenal", "opponent": "Chelsea",
         "season": "2026/2027", "minutes": 90,
         "goals": 2.0, "penalty_goals": 1.0, "np_goals": 1.0, "xg": 1.40, "npxg": 0.60,
         "assists": 0, "defcon": 0, "defcon_position": "FWD", "fpl_position": "FWD",
         "saves": 0, "is_gk": 0, "fouls_committed": 0, "yellow_cards": 0,
         "fpl_clean_sheets": 0.0, "fpl_goals_conceded": 1.0, "bps": 46.0},
    ])
    T_tot = EventNet._targets(sample, goals_xg_alpha=GOALS_XG_ALPHA, goal_xg_conv={"FWD": 1.0}, non_penalty_goals=False)
    T_np = EventNet._targets(sample, goals_xg_alpha=GOALS_XG_ALPHA, goal_xg_conv={"FWD": 0.90}, non_penalty_goals=True)
    assert np.isclose(T_tot[0, 1], 2.0)
    assert np.isclose(T_np[0, 1], 1.0)
    assert np.isclose(T_np[0, 12], 0.25 * 1.0 + 0.75 * (0.60 * 0.90), atol=1e-5)
    # Exact same BPS target (real goals = 1 open-play FWD +24 & 1 pen +12 -> baseline = 46 - 36 = 10)
    np.testing.assert_allclose(T_np[0, 10], T_tot[0, 10])
    assert np.isclose(T_np[0, 10], 10.0)

    # 4) FPLPipeline._reconcile_attack_rates handles non-penalty neural goals end-to-end
    pipe = FPLPipeline()
    stub_goals = SimpleNamespace(
        is_non_penalty_goals=True,
        penalty_model=DEFAULT_PENALTY_MODEL,
        predict_per90=lambda df: df["pred_exp_goals"].to_numpy(float) / np.maximum(df["pred_minutes"].to_numpy(float) / 90.0, 1e-4),
    )
    frame = pd.DataFrame({
        "match_id": [1, 1],
        "team": ["City", "City"],
        "pred_team_goals": [2.2, 2.2],
        "is_gk": [0, 0],
        "pen_share_roll30": [0.95, 0.0],
        "lifetime_pen_xg_per90": [0.15, 0.0],
        "pen_xg_per90_roll10": [0.10, 0.0],
        "pred_appear_prob": [0.95, 0.95],
        "pred_minutes": [88.0, 88.0],
        "pred_exp_goals": [0.55, 0.20],
        "pred_exp_assists": [0.15, 0.25],
    })
    out = pipe._reconcile_attack_rates(frame, {"goals": stub_goals}, verbose=False)
    assert {"pred_pen_goal_share", "pred_pen_goals", "pred_np_goals"} <= set(out.columns)
    assert out.loc[0, "pred_pen_goals"] > out.loc[1, "pred_pen_goals"] * 5.0
    assert np.allclose(out["pred_exp_goals"], out["pred_np_goals"] + out["pred_pen_goals"])


def test_six_param_penalty_softmax_suppresses_defenders_and_keeps_legacy_compat():
    from src.odds import DEFAULT_PENALTY_MODEL, allocate_team_penalty_goals

    assert len(DEFAULT_PENALTY_MODEL["w_taker"]) == 6
    assert DEFAULT_PENALTY_MODEL["w_taker"][4] < -1.5  # strong negative weight on is_def

    # Equal non-penalty rates and zero prior pen history: DEF must get far less than MID/FWD
    df = pd.DataFrame({
        "match_id": [1, 1, 1],
        "team": ["Arsenal", "Arsenal", "Arsenal"],
        "pred_team_goals": [2.0, 2.0, 2.0],
        "fpl_position": ["FWD", "MID", "DEF"],
        "is_gk": [0, 0, 0],
        "pen_share_roll30": [0.0, 0.0, 0.0],
        "lifetime_pen_xg_per90": [0.0, 0.0, 0.0],
        "pen_xg_per90_roll10": [0.0, 0.0, 0.0],
    })
    np_g90 = np.array([0.25, 0.25, 0.25])
    p_app = np.array([0.95, 0.95, 0.95])
    cond_m = np.array([90.0, 90.0, 90.0])

    pg6, team_pg6 = allocate_team_penalty_goals(df, np_g90, p_app, cond_m, DEFAULT_PENALTY_MODEL)
    assert pg6[0] > pg6[1] > pg6[2] * 5.0
    assert pg6[2] < 0.01
    assert np.isclose(pg6.sum(), team_pg6[0], rtol=1e-6)

    # FotMob fallback when fpl_position is missing
    df_fm = df.drop(columns=["fpl_position"]).assign(is_def=[0, 0, 1], is_fwd=[1, 0, 0])
    pg_fm, team_pg_fm = allocate_team_penalty_goals(df_fm, np_g90, p_app, cond_m, DEFAULT_PENALTY_MODEL)
    np.testing.assert_allclose(pg_fm, pg6)
    np.testing.assert_allclose(team_pg_fm, team_pg6)

    # Legacy 4-param w_taker remains backwards-compatible
    legacy_model = {
        "a0": DEFAULT_PENALTY_MODEL["a0"],
        "b1": DEFAULT_PENALTY_MODEL["b1"],
        "w_taker": DEFAULT_PENALTY_MODEL["w_taker"][:4].copy(),
    }
    pg4, team_pg4 = allocate_team_penalty_goals(df, np_g90, p_app, cond_m, legacy_model)
    assert np.all(np.isfinite(pg4))
    assert np.isclose(pg4.sum(), team_pg4[0], rtol=1e-6)
    assert np.max(pg4) - np.min(pg4) < 0.02  # symmetric up to MC draw noise


def test_position_fallback_fixture_elasticity_and_new_neural_specs():
    from src.models.neural import (
        ASSISTS_STATIC,
        EVENT_ASSISTS_CFG,
        EVENT_ASSISTS_SPEC,
        EVENT_GOALS_REC_CFG,
        EVENT_GOALS_REC_SPEC,
        Data,
        EventNet,
        _fill_fpl_position_flags,
        _resolve_positions,
        compute_np_goal_xg_conversion,
        fit_causal_position_elasticity,
    )

    # 1) New neural head specs are configured as validated
    assert EVENT_GOALS_REC_CFG["seeds"] == 5 and EVENT_GOALS_REC_CFG["kind"] == "gru"
    assert EVENT_GOALS_REC_SPEC["app"] == 15 and EVENT_GOALS_REC_SPEC["hi_pct"] == 99.9
    assert EVENT_ASSISTS_CFG["seeds"] == 5 and EVENT_ASSISTS_CFG["pool"] == "mean"
    assert EVENT_ASSISTS_SPEC["app"] == 25 and EVENT_ASSISTS_SPEC["hi_pct"] == 99.9
    assert "xa_per90_roll10" in ASSISTS_STATIC and "key_passes_per90_roll10" in ASSISTS_STATIC

    # 2) _resolve_positions & _fill_fpl_position_flags rescue historical missing fpl_position rows
    hist = pd.DataFrame({
        "fpl_position": [np.nan, "MID", None, "GK"],
        "is_gk": [0, 0, 0, 1],
        "is_def": [1, 0, 0, 0],
        "is_mid": [0, 1, 0, 0],
        "is_fwd": [0, 0, 1, 0],
        "fpl_is_def": [0.0, 0.0, 0.0, 0.0],
        "fpl_is_mid": [0.0, 1.0, 0.0, 0.0],
        "fpl_is_fwd": [0.0, 0.0, 0.0, 0.0],
    })
    assert list(_resolve_positions(hist)) == ["DEF", "MID", "FWD", "GK"]
    filled = _fill_fpl_position_flags(hist)
    assert list(filled["fpl_is_def"]) == [1.0, 0.0, 0.0, 0.0]
    assert list(filled["fpl_is_mid"]) == [0.0, 1.0, 0.0, 0.0]
    assert list(filled["fpl_is_fwd"]) == [0.0, 0.0, 1.0, 0.0]

    # Conversion ratios also resolve FotMob positions when fpl_position is absent
    tr_conv = pd.DataFrame([
        {"is_def": 1, "is_fwd": 0, "np_goals": 0.08, "npxg": 0.10} for _ in range(220)
    ] + [
        {"is_def": 0, "is_fwd": 1, "np_goals": 0.45, "npxg": 0.50} for _ in range(220)
    ])
    conv = compute_np_goal_xg_conversion(tr_conv)
    assert np.isclose(conv["DEF"], 0.80, atol=1e-5)
    assert np.isclose(conv["FWD"], 0.90, atol=1e-5)

    # 3) fit_causal_position_elasticity falls back cleanly on tiny frames and recovers
    #    higher elasticity for elastic FWDs vs flat DEFs on a synthetic panel
    tiny = pd.DataFrame({"player_id": [1, 2], "fpl_position": ["FWD", "DEF"],
                         "minutes": [90, 90], "np_goals": [1.0, 0.0]})
    fb = fit_causal_position_elasticity(tiny, np.array([1.5, 1.5]), "np_goals")
    assert 0.4 <= fb["DEF"] < fb["FWD"] <= 0.8

    rng = np.random.default_rng(7)
    rows = []
    gf_list = []
    for p_idx in range(30):
        for g_idx in range(12):
            gf = float(rng.choice([0.75, 1.35, 2.40]))
            # FWD rate scales ~ gf^0.85; DEF rate scales ~ gf^0.30
            rows.append({"player_id": p_idx, "fpl_position": "FWD", "minutes": 90.0,
                         "np_goals": float(rng.poisson(0.45 * (gf / 1.36) ** 0.85))})
            gf_list.append(gf)
            rows.append({"player_id": 100 + p_idx, "fpl_position": "DEF", "minutes": 90.0,
                         "np_goals": float(rng.poisson(0.20 * (gf / 1.36) ** 0.30))})
            gf_list.append(gf)
    panel = pd.DataFrame(rows)
    betas = fit_causal_position_elasticity(panel, np.array(gf_list), "np_goals")
    assert betas["FWD"] > betas["DEF"] + 0.20
    assert 0.55 <= betas["FWD"] <= 1.15
    assert 0.20 <= betas["DEF"] <= 0.60

    # 4) EventNet._fixture_offset & Data.causal_team_gf behave monotonically and respect live pred_team_goals
    beta_map = {"GK": 0.0, "DEF": 0.45, "MID": 0.70, "FWD": 0.75}
    sample = pd.DataFrame({"fpl_position": ["DEF", "FWD", "FWD"]})
    off = EventNet._fixture_offset(sample, beta_map, np.array([2.20, 2.20, 0.75]))
    assert off[1] > off[0] > 0.0  # smash fixture lifts FWD more than DEF
    assert off[2] < 0.0           # tough fixture penalizes FWD

    d_stub = Data.__new__(Data)
    d_stub._matchup_lookup = {
        (10, "liverpool"): {"prior_lambda": 0.80, "elo_lambda": 0.90, "mkt_goals_against": 0.70},
        (11, "wolves"): {"prior_lambda": 2.00, "elo_lambda": 2.20, "mkt_goals_against": 2.40},
    }
    q = pd.DataFrame({
        "match_id": [10, 11],
        "team": ["Leeds", "Brentford"],
        "opponent": ["Liverpool", "Wolves"],
    })
    gf_prior = d_stub.causal_team_gf(q)
    expected0 = 0.65 * np.sqrt(0.80 * 0.90) + 0.35 * 0.70
    expected1 = 0.65 * np.sqrt(2.00 * 2.20) + 0.35 * 2.40
    np.testing.assert_allclose(gf_prior, [expected0, expected1], rtol=1e-5)

    # Live pred_team_goals overrides matchup prior (including partial-NaN fallback)
    q_live = q.assign(pred_team_goals=[0.78, np.nan])
    gf_live = d_stub.causal_team_gf(q_live)
    np.testing.assert_allclose(gf_live, [0.78, expected1], rtol=1e-5)


def test_atgs_parse_attach_power_devig_and_pen_bps_preservation():
    from src.odds import (
        DEFAULT_ATGS_WEIGHT,
        attach_atgs_odds,
        blend_atgs_goals,
        parse_atgs_event_payload,
    )

    assert np.isclose(DEFAULT_ATGS_WEIGHT, 0.25)

    payload = {
        "home_team": "Coventry City",
        "away_team": "Aston Villa",
        "commence_time": "2026-12-26T15:00:00Z",
        "bookmakers": [
            {
                "key": "betfair_ex_uk",
                "markets": [{
                    "key": "player_goal_scorer_anytime",
                    "outcomes": [
                        {"description": "Nicolas Jackson", "price": 2.05},
                        {"description": "Emiliano Buendia", "price": 3.20},
                        {"description": "Alysson Edward", "price": 3.40},
                        {"description": "Johan Manzambi", "price": 4.00},
                        {"description": "Joao Gomes", "price": 9.00},
                        {"description": "Matty Cash", "price": 12.0},
                        {"description": "Pau Torres", "price": 16.0},
                        {"description": "Brian Madjo", "price": 2.15},
                    ],
                }],
            },
            {
                "key": "williamhill",
                "markets": [{
                    "key": "player_goal_scorer_anytime",
                    "outcomes": [
                        {"description": "Nicolas Jackson", "price": 1.95},
                        {"description": "Emiliano Buendia", "price": 3.10},
                        {"description": "Alysson Edward", "price": 3.30},
                        {"description": "Johan Manzambi", "price": 3.80},
                        {"description": "Joao Gomes", "price": 8.50},
                        {"description": "Matty Cash", "price": 11.0},
                        {"description": "Pau Torres", "price": 15.0},
                        {"description": "Brian Madjo", "price": 2.15},
                        {"description": "Thin Outlier", "price": 1.50},
                    ],
                }],
            },
        ],
    }
    atgs = parse_atgs_event_payload(payload, season="2026/2027")
    assert len(atgs) == 9
    assert np.isclose(atgs.loc[atgs["raw_player_name"] == "Nicolas Jackson", "med_odds"].iloc[0], 2.00)

    villa = pd.DataFrame([
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "GK",  "player_name": "Zion Suzuki",      "pred_appear_prob": 0.99, "pred_minutes": 90.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.001, "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "FWD", "player_name": "Nicolas Jackson",  "pred_appear_prob": 0.95, "pred_minutes": 78.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.36,  "pred_pen_goals": 0.09},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Emiliano Buendía", "pred_appear_prob": 0.95, "pred_minutes": 76.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.18,  "pred_pen_goals": 0.01},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Alysson Edward",   "pred_appear_prob": 0.95, "pred_minutes": 74.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.20,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Johan Manzambi",   "pred_appear_prob": 0.95, "pred_minutes": 72.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.20,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "João Gomes",       "pred_appear_prob": 0.95, "pred_minutes": 75.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.05,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "DEF", "player_name": "Matty Cash",       "pred_appear_prob": 0.95, "pred_minutes": 82.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.04,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "DEF", "player_name": "Pau Torres",       "pred_appear_prob": 0.95, "pred_minutes": 88.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.04,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "DEF", "player_name": "Ian Maatsen",      "pred_appear_prob": 0.95, "pred_minutes": 85.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.05,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "DEF", "player_name": "Victor Lindelöf",  "pred_appear_prob": 0.95, "pred_minutes": 88.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.03,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Boubacar Kamara",  "pred_appear_prob": 0.95, "pred_minutes": 74.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.04,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "FWD", "player_name": "Brian Madjo",      "pred_appear_prob": 0.80, "pred_minutes": 25.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.12,  "pred_pen_goals": 0.0},
        {"match_id": 1, "team": "Aston Villa", "opponent": "Coventry", "is_home": 0, "fpl_position": "MID", "player_name": "Thin Outlier",     "pred_appear_prob": 0.50, "pred_minutes": 20.0, "pred_team_goals": 1.80, "pred_exp_goals": 0.05,  "pred_pen_goals": 0.0},
    ])
    attached = attach_atgs_odds(villa, atgs, min_books=2, verbose=False)
    for nm in ("Nicolas Jackson", "Emiliano Buendía", "João Gomes", "Brian Madjo"):
        assert pd.notna(attached.loc[attached["player_name"] == nm, "mkt_atgs_odds"].iloc[0]), f"Failed to match {nm}"
    assert pd.isna(attached.loc[attached["player_name"] == "Thin Outlier", "mkt_atgs_odds"].iloc[0])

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
    assert np.isclose(g_new[idx_gk], g_raw[idx_gk])
    assert g_new[idx_nj] > g_raw[idx_nj] + 0.03
    assert g_new[idx_eb] > g_raw[idx_eb] + 0.02
    assert g_new[idx_bm] < g_new[idx_nj] * 0.45

    # Penalty share stays valid in [0, 1] and preserves expected penalty goals
    cond_pg = np.minimum(attached["pred_pen_goals"].to_numpy(float), g_new)
    pen_share = np.divide(cond_pg, g_new, out=np.zeros_like(g_new), where=g_new > 1e-6)
    assert np.isclose(g_new[idx_nj] * pen_share[idx_nj], 0.09)
    assert np.all((pen_share >= 0.0) & (pen_share <= 1.0))

    g_noop, nb0, ns0 = blend_atgs_goals(
        attached, g_raw, attached["pred_appear_prob"].to_numpy(float),
        attached["pred_minutes"].to_numpy(float), weight=0.0,
    )
    assert nb0 == 0 and ns0 == 0
    np.testing.assert_allclose(g_noop, g_raw)
