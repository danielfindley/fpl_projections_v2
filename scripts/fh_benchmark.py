"""Walk-forward Free Hit, FH-xPts, Captaincy, and fplbench-RMSE benchmark harness.

Evaluates the model strictly causally across historical seasons with exact
weekly FPL prices and official points:
  * 2023/2024 (38 GWs via data/fpl_history/2023-24_merged_gw.csv)
  * 2024/2025 (38 GWs via data/fpl_history/2024-25_merged_gw.csv)
  * 2026/2027 (completed GWs via data/fpl_prices.csv + fpl_actual_points.csv +
    fpl_ownership.csv)

For each refit chunk (e.g. every 10 GWs), models are fit strictly on matches
completed before the chunk's earliest deadline. Candidate pools for each GW
include ALL club-eligible players from the causal appearance grid (both
appearers and non-appearers — never peeking at who played), scored
unconditionally through BonusModel Monte Carlo simulation and passed into the
exact fplbench Free Hit MILP (``src.optimizer.solve_free_hit``) and graded with
exact FPL autosub + captain/vice rules (``src.optimizer.score_free_hit``).

Supports comparing multiple market-odds configurations (team blend weight ``w``
and attacker market-ratio scaling ``alpha``) on the exact same fitted chunks so
paired GW-by-GW deltas are fast and noise-free.

Examples:
    # Fast multi-season odds ablation on XGBoost (2024/25 + 2026/27 = 52 GWs)
    python scripts/fh_benchmark.py --seasons 2024/2025 2026/2027 --backend xgboost

    # Full 90-GW benchmark (2023/24 + 2024/25 + 2026/27)
    python scripts/fh_benchmark.py --seasons 2023/2024 2024/2025 2026/2027 --backend xgboost

    # Production neural backend on GPU (e.g. 2026/27 GW1-14)
    python scripts/fh_benchmark.py --seasons 2026/2027 --backend neural --refit-every 14
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson as _poisson

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import build_appearance_grid, chronological_frame, deadline_splits, resolve_defcon_positions
from src.models import BonusModel, CardsModel, CleanSheetModel, MinutesModel
from src.odds import (
    DEFAULT_ATTACK_ALPHA,
    DEFAULT_MARKET_WEIGHT,
    attach_market_odds,
    blend_with_market,
    load_historical_odds,
    normalize_odds_team,
    scale_attackers_for_market,
)
from src.optimizer import POS_TO_TYPE, score_free_hit, solve_free_hit
from src.pipeline import FPL_POINTS, FPLPipeline, normalize_team_name


_SEASON_TO_HIST_FILE = {
    "2020/2021": "2020-21_merged_gw.csv",
    "2021/2022": "2021-22_merged_gw.csv",
    "2022/2023": "2022-23_merged_gw.csv",
    "2023/2024": "2023-24_merged_gw.csv",
    "2024/2025": "2024-25_merged_gw.csv",
}

_HISTORICAL_CLUB_FIX = {
    "luton": "luton town",
    "sheffield utd": "sheffield united",
    "ipswich": "ipswich town",
    "coventry": "coventry city",
    "hull": "hull city",
}


def _canon_club(name) -> str:
    base = normalize_team_name(name)
    return _HISTORICAL_CLUB_FIX.get(base, normalize_odds_team(base))


def _expected_gc_penalty(xga: np.ndarray) -> np.ndarray:
    """Expected FPL goals-conceded penalty E[floor(K / 2)] for K ~ Poisson(xga)."""
    lam = np.clip(np.asarray(xga, dtype=float), 0.0, 12.0)
    pen = np.zeros_like(lam)
    for k in range(2, 11):
        pen += _poisson.pmf(k, lam) * (k // 2)
    pen += (1.0 - _poisson.cdf(10, lam)) * 5.0
    return pen


def _realized_xpts_rows(
    pos: np.ndarray,
    mins: np.ndarray,
    xg: np.ndarray,
    xa: np.ndarray,
    xga: np.ndarray,
    saves: np.ndarray,
    yc: np.ndarray,
    rc: np.ndarray,
    defcon_hit: np.ndarray | None = None,
) -> np.ndarray:
    """Low-variance realized underlying FPL points (excluding noisy bonus)."""
    pos = np.asarray(pos, dtype=object)
    mins = np.asarray(mins, dtype=float)
    xg = np.nan_to_num(np.asarray(xg, dtype=float))
    xa = np.nan_to_num(np.asarray(xa, dtype=float))
    xga = np.clip(np.nan_to_num(np.asarray(xga, dtype=float), nan=1.35), 0.0, 10.0)
    saves = np.nan_to_num(np.asarray(saves, dtype=float))
    yc = np.nan_to_num(np.asarray(yc, dtype=float))
    rc = np.nan_to_num(np.asarray(rc, dtype=float))

    sixty = mins >= 60
    played = mins >= 1
    app = np.where(sixty, 2.0, np.where(played, 1.0, 0.0))
    goal_mult = np.array([FPL_POINTS["goal"].get(p, 5) for p in pos], dtype=float)
    cs_mult = np.array([FPL_POINTS["clean_sheet"].get(p, 0) for p in pos], dtype=float)
    is_gk_def = np.isin(pos, ["GK", "DEF"])

    pts = app + xg * goal_mult + xa * 3.0
    pts += np.where(sixty, np.exp(-xga) * cs_mult, 0.0)
    pts -= np.where(sixty & is_gk_def, _expected_gc_penalty(xga), 0.0)
    pts += np.where(pos == "GK", np.floor(saves / 3.0), 0.0)
    pts += yc * FPL_POINTS["yellow_card"] + rc * FPL_POINTS["red_card"]
    if defcon_hit is not None:
        pts += np.where(sixty & np.isin(pos, ["DEF", "MID"]), np.nan_to_num(defcon_hit) * 2.0, 0.0)
    return np.where(played, pts, 0.0)


def load_season_fpl_truth(
    season: str,
    data_dir: Path,
    pipeline_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load per-(fpl_id, gameweek) official FPL points, prices, ownership, and realized xPts.

    Returns columns:
      season, gameweek, fpl_id, player_name, web_name, team, team_canon,
      position, price, selected, total_managers, owned_1pct,
      actual_points, actual_minutes, actual_xpts, actual_goals, actual_assists,
      actual_bonus, has_defcon_rule
    """
    if season in _SEASON_TO_HIST_FILE:
        path = data_dir / "fpl_history" / _SEASON_TO_HIST_FILE[season]
        raw = pd.read_csv(path, low_memory=False)
        raw["position"] = raw["position"].astype(str).str.upper().str.strip()
        raw = raw[raw["position"].isin(["GK", "DEF", "MID", "FWD"])].copy()
        raw["gameweek"] = pd.to_numeric(raw["GW"], errors="coerce").astype(int)
        raw["fpl_id"] = pd.to_numeric(raw["element"], errors="coerce").astype(int)
        raw["price"] = pd.to_numeric(raw["value"], errors="coerce") / 10.0
        raw["selected"] = pd.to_numeric(raw["selected"], errors="coerce").fillna(0.0)
        raw["xpts_row"] = _realized_xpts_rows(
            raw["position"].to_numpy(),
            raw["minutes"].to_numpy(),
            raw.get("expected_goals", pd.Series(0.0, index=raw.index)).to_numpy(),
            raw.get("expected_assists", pd.Series(0.0, index=raw.index)).to_numpy(),
            raw.get("expected_goals_conceded", pd.Series(1.35, index=raw.index)).to_numpy(),
            raw.get("saves", pd.Series(0.0, index=raw.index)).to_numpy(),
            raw.get("yellow_cards", pd.Series(0.0, index=raw.index)).to_numpy(),
            raw.get("red_cards", pd.Series(0.0, index=raw.index)).to_numpy(),
            defcon_hit=None,
        )

        # Aggregate DGWs per (gameweek, fpl_id).
        agg = raw.groupby(["gameweek", "fpl_id"], as_index=False).agg(
            player_name=("name", "first"),
            team=("team", "first"),
            position=("position", "first"),
            price=("price", "first"),
            selected=("selected", "max"),
            actual_points=("total_points", "sum"),
            actual_minutes=("minutes", "sum"),
            actual_xpts=("xpts_row", "sum"),
            actual_goals=("goals_scored", "sum"),
            actual_assists=("assists", "sum"),
            actual_bonus=("bonus", "sum"),
        )
        agg["web_name"] = ""
        agg["season"] = season
        agg["team_canon"] = agg["team"].map(_canon_club)
        # Every FPL manager holds 15 players -> sum(selected)/15 is exact active managers.
        mgrs = agg.groupby("gameweek")["selected"].transform("sum") / 15.0
        agg["total_managers"] = mgrs.clip(lower=1.0)
        agg["owned_1pct"] = agg["selected"] >= 0.01 * agg["total_managers"]
        agg["has_defcon_rule"] = False
        return agg

    # Modern seasons (2026/2027) from fpl_actual_points + fpl_prices + fpl_ownership.
    act = pd.read_csv(data_dir / "fpl_actual_points.csv", low_memory=False)
    act = act[act["season"].astype(str).eq(season)].copy()
    act["gameweek"] = pd.to_numeric(act["gameweek"], errors="coerce").astype(int)
    act["fpl_id"] = pd.to_numeric(act["fpl_id"], errors="coerce").astype(int)
    act["position"] = act["fpl_position"].astype(str).str.upper().str.strip()
    act = act[act["position"].isin(["GK", "DEF", "MID", "FWD"])].copy()

    prices = pd.read_csv(data_dir / "fpl_prices.csv", low_memory=False)
    prices = prices[prices["season"].astype(str).eq(season)].copy()
    prices["gameweek"] = pd.to_numeric(prices["gameweek"], errors="coerce").astype(int)
    prices["fpl_id"] = pd.to_numeric(prices["fpl_id"], errors="coerce").astype(int)
    price_tbl = prices.pivot_table(index="fpl_id", columns="gameweek", values="price", aggfunc="last")
    all_gws = sorted(set(act["gameweek"].unique()) | set(price_tbl.columns))
    price_tbl = price_tbl.reindex(columns=all_gws).ffill(axis=1).bfill(axis=1)
    price_long = price_tbl.stack().rename("price").reset_index()

    own = pd.read_csv(data_dir / "fpl_ownership.csv", low_memory=False)
    own = own[own["season"].astype(str).eq(season)].copy()
    own["gameweek"] = pd.to_numeric(own["gameweek"], errors="coerce").astype(int)
    own["fpl_id"] = pd.to_numeric(own["fpl_id"], errors="coerce").astype(int)

    merged = act.merge(price_long, on=["fpl_id", "gameweek"], how="left")
    merged = merged.merge(own[["fpl_id", "gameweek", "selected"]], on=["fpl_id", "gameweek"], how="left")
    merged["selected"] = merged["selected"].fillna(0.0)
    merged["team_canon"] = merged["team"].map(_canon_club)

    # Reconstruct realized xPts for 2026/27 from FotMob xg/xa/team_xga/hit_threshold.
    merged["actual_xpts"] = np.nan
    if pipeline_df is not None and not pipeline_df.empty:
        fm_s = pipeline_df[pipeline_df["season"].astype(str).eq(season)].copy()
        if not fm_s.empty:
            # Match-level xGA = opponent's summed FotMob xG in that match.
            fm_s["_team_c"] = fm_s["team"].map(_canon_club)
            fm_s["_opp_c"] = fm_s["opponent"].map(_canon_club)
            team_xg = fm_s.groupby(["match_id", "_team_c"])["xg"].sum()
            opp_idx = pd.MultiIndex.from_arrays([fm_s["match_id"], fm_s["_opp_c"]])
            fm_s["_match_xga"] = team_xg.reindex(opp_idx).fillna(1.35).to_numpy()

            for gw, gw_idx in merged.groupby("gameweek").groups.items():
                fm_gw = fm_s[pd.to_numeric(fm_s["gameweek"], errors="coerce").eq(gw)]
                sub = merged.loc[gw_idx].reset_index()
                if fm_gw.empty:
                    continue
                act_match = sub.assign(team=sub["team_canon"])
                hits = FPLPipeline._match_fpl_actuals(
                    fm_gw["player_name"], act_match, fm_gw["_team_c"]
                )
                xg_map = np.zeros(len(sub))
                xa_map = np.zeros(len(sub))
                xga_map = np.full(len(sub), 1.35)
                dc_map = np.zeros(len(sub))
                for fm_pos, h in enumerate(hits):
                    if h is None:
                        continue
                    r = fm_gw.iloc[fm_pos]
                    xg_map[h] += float(r.get("xg", 0.0) or 0.0)
                    xa_map[h] += float(r.get("xa", 0.0) or 0.0)
                    xga_map[h] = float(r.get("_match_xga", 1.35) or 1.35)
                    dc_map[h] += float(r.get("hit_threshold", 0.0) or 0.0)
                xpts_vals = _realized_xpts_rows(
                    sub["position"].to_numpy(),
                    sub["minutes"].to_numpy(),
                    xg_map,
                    xa_map,
                    xga_map,
                    sub.get("saves", pd.Series(0.0, index=sub.index)).to_numpy(),
                    sub.get("yellow_cards", pd.Series(0.0, index=sub.index)).to_numpy(),
                    sub.get("red_cards", pd.Series(0.0, index=sub.index)).to_numpy(),
                    defcon_hit=dc_map,
                )
                merged.loc[sub["index"].to_numpy(), "actual_xpts"] = xpts_vals

    agg = merged.groupby(["gameweek", "fpl_id"], as_index=False).agg(
        player_name=("player_name", "first"),
        web_name=("web_name", "first"),
        team=("team", "first"),
        team_canon=("team_canon", "first"),
        position=("position", "first"),
        price=("price", "first"),
        selected=("selected", "max"),
        actual_points=("actual_total_points", "sum"),
        actual_minutes=("minutes", "sum"),
        actual_xpts=("actual_xpts", "sum"),
        actual_goals=("goals_scored", "sum"),
        actual_assists=("assists", "sum"),
        actual_bonus=("bonus", "sum"),
    )
    agg["season"] = season
    mgrs = agg.groupby("gameweek")["selected"].transform("sum") / 15.0
    agg["total_managers"] = mgrs.clip(lower=1.0)
    agg["owned_1pct"] = agg["selected"] >= 0.01 * agg["total_managers"]
    agg["has_defcon_rule"] = True
    return agg


def _build_gw_candidate_frame(
    pipeline: FPLPipeline,
    df_all: pd.DataFrame,
    cal_all: pd.DataFrame,
    season: str,
    gw: int,
    truth_gw: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal pre-deadline candidate pool for (season, gw).

    Combines:
      1. Actual appearing players' pre-computed shift(1) rows from ``df_all``
      2. Eligible non-appearing squad players from ``cal_all`` (``appeared == 0``),
         hydrated strictly from their latest ``df_all`` row with
         ``result_time < gw_cutoff``, updated with their exact causal
         ``cal_all`` calendar/minutes features and the GW's shift(1) team/opp
         matchup features.

    No post-deadline stats or appearance flags ever enter any model feature.
    """
    gw_played = df_all[
        df_all["season"].astype(str).eq(season)
        & pd.to_numeric(df_all["gameweek"], errors="coerce").eq(gw)
    ].copy()
    if gw_played.empty:
        return pd.DataFrame()

    gw_match_ids = gw_played["match_id"].unique()
    gw_cutoff = pd.to_datetime(gw_played["forecast_time"], utc=True).min()

    # Exact pre-match team/opponent feature templates per (match_id, team).
    team_opp_cols = [
        c for c in gw_played.columns
        if c.startswith(("team_", "opp_", "adj_team_", "adj_opp_", "manager_raw_", "manager_emb_"))
        or c in ("manager_prior_games", "match_ease_att")
    ]
    team_templates = (
        gw_played.drop_duplicates(["match_id", "team"])
        .set_index(["match_id", "team"])[team_opp_cols]
    )

    # All eligible non-appearing squad rows for these matches from appearance_grid.
    cal_gw = cal_all[
        cal_all["match_id"].isin(gw_match_ids) & cal_all["appeared"].eq(0)
    ].copy()

    parts = [gw_played]
    if not cal_gw.empty:
        prior = df_all[pd.to_datetime(df_all["result_time"], utc=True) < gw_cutoff]
        latest = (
            prior.sort_values("result_time", kind="stable")
            .groupby("player_id", sort=False)
            .last()
        )
        # Keep only non-appearers who have at least one prior PL appearance.
        cal_gw = cal_gw[cal_gw["player_id"].isin(latest.index)].copy()
        if not cal_gw.empty:
            dnp = latest.loc[cal_gw["player_id"].to_numpy()].reset_index()
            cal_gw = cal_gw.reset_index(drop=True)
            # Overwrite fixture identity & all causal calendar/minutes features.
            fixture_cols = [
                "match_id", "season", "gameweek", "team", "opponent", "is_home",
                "match_date", "forecast_time", "result_time",
            ]
            cal_feat_cols = [
                c for c in cal_gw.columns
                if c in dnp.columns and (
                    c in fixture_cols
                    or c.startswith(("minutes_roll", "starter_rate_roll", "full90_rate_roll", "last_"))
                    or c in ("gw_gap_since_last_appearance", "was_out_last_gw")
                )
            ]
            for c in cal_feat_cols:
                dnp[c] = cal_gw[c].to_numpy()
            # Overwrite shift(1) team/opponent features from this match's template.
            t_idx = pd.MultiIndex.from_arrays([dnp["match_id"], dnp["team"]])
            valid_t = t_idx.isin(team_templates.index)
            if valid_t.any():
                tmpl = team_templates.reindex(t_idx[valid_t])
                for c in team_opp_cols:
                    dnp.loc[valid_t, c] = tmpl[c].to_numpy()
            # Zero out target columns defensively (never read at inference).
            for zc in ("minutes", "goals", "assists", "saves", "defcon", "bonus",
                       "yellow_cards", "red_cards", "hit_threshold", "goals_conceded"):
                if zc in dnp.columns:
                    dnp[zc] = 0.0
            dnp = pipeline._recompute_interaction_features(dnp)
            parts.append(dnp)

    cand = pd.concat(parts, ignore_index=True)
    # Deduplicate any accidental (player_id, match_id) overlap preferring played row.
    cand = cand.drop_duplicates(["player_id", "match_id"], keep="first").reset_index(drop=True)
    cand["fixture_num"] = cand.groupby("player_id").cumcount() + 1

    # Attach official pre-season-fixed FPL position (known before GW1) from truth_gw.
    act_for_match = truth_gw.assign(team=truth_gw["team_canon"]).reset_index(drop=True)
    hits = FPLPipeline._match_fpl_actuals(
        cand["player_name"], act_for_match, cand["team"].map(_canon_club)
    )
    cand["_truth_row"] = hits
    matched_pos = [
        act_for_match.at[h, "position"] if h is not None else np.nan for h in hits
    ]
    cand["fpl_position"] = pd.Series(matched_pos, index=cand.index).fillna(
        cand.get("fpl_position", pd.Series(np.nan, index=cand.index))
    )
    cand = resolve_defcon_positions(cand)
    cand["fpl_is_def"] = cand["fpl_position"].astype(str).str.upper().eq("DEF").astype(float)
    cand["fpl_is_mid"] = cand["fpl_position"].astype(str).str.upper().eq("MID").astype(float)
    cand["fpl_is_fwd"] = cand["fpl_position"].astype(str).str.upper().eq("FWD").astype(float)
    return cand


def _fit_chunk_models(
    pipeline: FPLPipeline,
    df_all: pd.DataFrame,
    df_train: pd.DataFrame,
    cal_all: pd.DataFrame,
    teams_chunk: pd.DataFrame,
    backend: str,
    verbose: bool = False,
) -> dict:
    """Fit all pipeline models strictly on ``df_train``."""
    pipeline.model_backend = backend
    if backend == "neural":
        return pipeline._fit_neural(df_train, verbose=verbose, teams=teams_chunk)

    # Fast, strictly leak-free XGBoost chunk fit reusing prebuilt cal_all & teams_chunk.
    train = chronological_frame(df_train.copy()).reset_index(drop=True)
    mins_params = pipeline.tuned_params.get("minutes", {})
    cs_params = pipeline.tuned_params.get("clean_sheet", {})

    # Cross-fitted pred_minutes strictly causal over deadline_splits.
    oof_min = train.get("minutes_roll5", pd.Series(60.0, index=train.index)).fillna(60.0).clip(1, 90).to_numpy(copy=True, dtype=float)
    for ti, vi in deadline_splits(train):
        m_fold = MinutesModel(**mins_params)
        m_fold.fit(train.iloc[ti], verbose=False)  # skip redundant appearance_grid inside OOF folds
        oof_min[vi] = m_fold.predict(train.iloc[vi])
    train["pred_minutes"] = oof_min

    # Cross-fitted pred_team_goals strictly causal over deadline_splits.
    train_teams = teams_chunk[teams_chunk["match_id"].isin(train["match_id"])].reset_index(drop=True)
    oof_ga = train_teams["prior_lambda"].fillna(1.3).to_numpy(copy=True)
    for ti, vi in deadline_splits(train_teams):
        cs_fold = CleanSheetModel(**cs_params)
        cs_fold.fit_prepared(train_teams.iloc[ti], verbose=False)
        oof_ga[vi] = cs_fold.predict_goals_against(train_teams.iloc[vi])
    train["pred_team_goals"] = pipeline._map_team_prediction(train, train_teams, oof_ga, opponent=True)

    # Fit full chunk models on train.
    train_grid = cal_all[cal_all["match_id"].isin(train["match_id"])]
    mins_model = MinutesModel(**mins_params)
    mins_model.fit(train, verbose=False, appearance_grid=train_grid)
    cs_model = CleanSheetModel(**cs_params)
    cs_model.fit_prepared(train_teams, verbose=False)

    fitted = {"minutes": mins_model, "clean_sheet": cs_model}
    for name in ("goals", "assists", "defcon", "saves"):
        fitted[name] = pipeline._fit_model(name, train, pipeline.tuned_params.get(name, {}))
    fitted["cards"] = CardsModel(**pipeline.tuned_params.get("cards", {})).fit(train, verbose=False)
    fitted["bonus"] = BonusModel(n_simulations=pipeline.n_sims).fit(train, verbose=False)
    return fitted


def _load_lineup_snapshot_for_gw(data_dir: Path, gw: int, season: str, gw_cutoff) -> pd.DataFrame | None:
    """Return latest pre-deadline RotoWire snapshot CSV for (season, gw), if present."""
    if season != "2026/2027":
        return None
    ldir = data_dir / "lineups"
    if not ldir.exists():
        return None
    files = sorted(ldir.glob(f"gw{int(gw)}_*.csv"))
    best = None
    for f in files:
        # Filename format: gw{N}_YYYYMMDD_HHMMSS.csv (local time)
        stem = f.stem.split("_")
        if len(stem) >= 3:
            try:
                ts = pd.to_datetime(f"{stem[1]}_{stem[2]}", format="%Y%m%d_%H%M%S")
                ts_utc = ts.tz_localize("America/Chicago").tz_convert("UTC")
                if ts_utc < gw_cutoff:
                    best = f
            except Exception:
                continue
    return pd.read_csv(best) if best is not None else None


def _score_single_gw(
    pipeline: FPLPipeline,
    cand: pd.DataFrame,
    truth_gw: pd.DataFrame,
    teams_gw: pd.DataFrame,
    base_ga: np.ndarray,
    fitted: dict,
    probability: np.ndarray,
    state_minutes: np.ndarray,
    base_components: pd.DataFrame | None,
    w_market: float,
    alpha_attack: float,
    backend: str,
    n_sims: int,
    seed: int = 42,
) -> dict:
    """Evaluate one (w_market, alpha_attack) configuration on one gameweek."""
    frame = cand.copy()
    mkt_ga = teams_gw["mkt_goals_against"].to_numpy(float)
    blended_ga = blend_with_market(base_ga, mkt_ga, weight=w_market)

    # Map team goals_against and team_goals (opponent's goals_against) onto players.
    frame["pred_goals_against"] = pipeline._map_team_prediction(frame, teams_gw, blended_ga)
    frame["pred_team_goals"] = pipeline._map_team_prediction(frame, teams_gw, blended_ga, opponent=True)
    frame["pred_cs_prob"] = np.exp(-frame["pred_goals_against"])
    frame["pred_2plus_conceded"] = (
        1.0 - np.exp(-frame["pred_goals_against"]) * (1.0 + frame["pred_goals_against"])
    )

    if base_components is not None and (backend == "neural" or w_market == 0.0):
        # Reuse neural / baseline component predictions cleanly.
        for col in (
            "pred_exp_goals", "pred_exp_assists", "pred_exp_defcon",
            "pred_defcon_prob", "pred_yellow_prob", "pred_red_prob", "pred_exp_saves",
        ):
            frame[col] = base_components[col].to_numpy()
        frame["pred_4plus_conceded"] = _poisson.sf(3, frame["pred_goals_against"])
    else:
        # XGBoost takes pred_team_goals as an input feature -> recompute components.
        frame = pipeline._predict_player_components(frame, fitted)

    if alpha_attack != 0.0 and w_market > 0.0:
        stats_tg = pipeline._map_team_prediction(frame, teams_gw, base_ga, opponent=True)
        g_s, a_s, _ = scale_attackers_for_market(
            frame["pred_exp_goals"].to_numpy(),
            frame["pred_exp_assists"].to_numpy(),
            frame["pred_team_goals"].to_numpy(),
            stats_tg,
            alpha=alpha_attack,
        )
        frame["pred_exp_goals"] = g_s
        frame["pred_exp_assists"] = a_s

    scored, _ = pipeline._simulate_points(
        frame, probability, state_minutes, models=fitted, n_simulations=n_sims, seed=seed
    )

    # Align scoring rules to the evaluated season's official FPL ruleset.
    has_defcon = bool(truth_gw["has_defcon_rule"].iloc[0])
    if not has_defcon and "exp_defcon_pts" in scored.columns:
        scored["eval_exp_pts"] = scored["exp_total_pts"] - scored["exp_defcon_pts"]
    else:
        scored["eval_exp_pts"] = scored["exp_total_pts"]

    # Aggregate DGW player-fixtures onto truth_gw (unmatched FPL players -> 0.0, like fplbench).
    t = truth_gw.reset_index(drop=True).copy()
    matched = scored[scored["_truth_row"].notna()].copy()
    matched["_truth_row"] = matched["_truth_row"].astype(int)
    pred_by_row = matched.groupby("_truth_row")["eval_exp_pts"].sum()
    t["expected_points"] = t.index.map(pred_by_row).fillna(0.0)
    t["element_type"] = t["position"].map(POS_TO_TYPE)

    # Only players whose club actually played in this GW belong in the FH pool.
    playing_clubs = set(cand["team"].map(_canon_club).unique())
    t_play = t[t["team_canon"].isin(playing_clubs)].copy()

    squad = solve_free_hit(t_play, budget=100.0)
    fh = score_free_hit(
        squad,
        pts_col="actual_points",
        mins_col="actual_minutes",
        xpts_col="actual_xpts",
    )

    # fplbench 1%+ owned RMSE / MAE across playing-club players.
    owned = t_play[t_play["owned_1pct"]]
    err_own = owned["expected_points"].to_numpy(float) - owned["actual_points"].to_numpy(float)
    rmse_1pct = float(np.sqrt(np.mean(err_own ** 2))) if len(owned) else np.nan
    mae_1pct = float(np.mean(np.abs(err_own))) if len(owned) else np.nan

    # Top-30 predicted calibration & RMSE.
    top30 = t_play.nlargest(30, "expected_points")
    err_top30 = top30["expected_points"].to_numpy(float) - top30["actual_points"].to_numpy(float)
    rmse_top30 = float(np.sqrt(np.mean(err_top30 ** 2))) if len(top30) else np.nan
    pred_top30 = float(top30["expected_points"].mean()) if len(top30) else np.nan
    act_top30 = float(top30["actual_points"].mean()) if len(top30) else np.nan

    # Positional bias on 1%+ owned players.
    pos_stats = {}
    for pos in ("GK", "DEF", "MID", "FWD"):
        sub_p = owned[owned["position"] == pos]
        pos_stats[f"pred_{pos}"] = float(sub_p["expected_points"].mean()) if len(sub_p) else np.nan
        pos_stats[f"act_{pos}"] = float(sub_p["actual_points"].mean()) if len(sub_p) else np.nan

    # Team goals Poisson deviance & CS Brier for this GW.
    y_gc = teams_gw["goals_conceded"].to_numpy(float)
    mu_gc = np.clip(blended_ga, 1e-6, None)
    team_pdev = float(np.mean(2.0 * (np.where(y_gc > 0, y_gc * np.log(np.maximum(y_gc, 1e-12) / mu_gc), 0.0) - (y_gc - mu_gc))))
    cs_brier = float(np.mean(((y_gc == 0).astype(float) - np.exp(-mu_gc)) ** 2))

    return {
        "fh_pts": fh["total_points"],
        "fh_xpts": fh["total_xpts"],
        "cap_pts": fh["captain_bonus"],
        "cap_xpts": fh["captain_xpts"],
        "cap_name": fh["captain_name"],
        "cap_exp": fh["captain_exp"],
        "autosubs": fh["autosubs"],
        "rmse_1pct": rmse_1pct,
        "mae_1pct": mae_1pct,
        "n_1pct": len(owned),
        "rmse_top30": rmse_top30,
        "pred_top30": pred_top30,
        "act_top30": act_top30,
        "team_pdev": team_pdev,
        "cs_brier": cs_brier,
        "n_matched": int(matched["_truth_row"].nunique()),
        "n_playing_fpl": len(t_play),
        **pos_stats,
    }


def _parse_configs(spec_list: list[str]) -> list[tuple[str, float, float]]:
    """Parse CLI config specs like 'base:0:0' or 'mkt70:0.70:0.0'."""
    out = []
    for item in spec_list:
        parts = item.split(":")
        if len(parts) == 3:
            name, w, a = parts[0], float(parts[1]), float(parts[2])
        elif len(parts) == 2:
            w, a = float(parts[0]), float(parts[1])
            name = f"w{w:.2f}_a{a:.2f}"
        else:
            w, a = float(parts[0]), 0.0
            name = f"w{w:.2f}"
        out.append((name, w, a))
    return out


def run_benchmark(
    seasons: list[str],
    backend: str = "xgboost",
    refit_every: int = 10,
    n_sims: int = 2000,
    configs: list[tuple[str, float, float]] | None = None,
    use_lineups: bool = False,
    data_dir: str = "data",
    out_csv: str | None = None,
    feature_cache: str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    t0 = time.time()
    configs = configs or [
        ("stats_only", 0.0, 0.0),
        ("mkt_w50_a00", 0.50, 0.0),
        ("mkt_w70_a00", DEFAULT_MARKET_WEIGHT, 0.0),
        ("mkt_w50_a50", 0.50, 0.50),
        ("mkt_w70_a50", DEFAULT_MARKET_WEIGHT, 0.50),
        ("mkt_w70_a75", DEFAULT_MARKET_WEIGHT, 0.75),
        ("mkt_w70_a100", DEFAULT_MARKET_WEIGHT, 1.00),
    ]

    pipeline = FPLPipeline(data_dir, n_sims=n_sims)
    pipeline.model_backend = backend

    cache_path = Path(feature_cache) if feature_cache else None
    if cache_path is not None and cache_path.exists():
        if verbose:
            print(f"Loading cached features from {cache_path}...", flush=True)
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        pipeline.df = cached["df_all"]
        df_all = cached["df_all"]
        cal_all = cached["cal_all"]
        teams_all = cached["teams_all"]
    else:
        pipeline.load_data(verbose=verbose)
        pipeline.compute_features(verbose=verbose)
        df_all = chronological_frame(pipeline.df.copy())
        if verbose:
            print("Building causal appearance grid...", flush=True)
        cal_all = chronological_frame(build_appearance_grid(df_all, verbose=False))
        teams_all = CleanSheetModel().prepare_team_features(df_all)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump({"df_all": df_all, "cal_all": cal_all, "teams_all": teams_all}, f)
            if verbose:
                print(f"Saved feature cache -> {cache_path}", flush=True)

    if backend == "xgboost":
        for name in ("minutes", "clean_sheet", "goals", "assists", "defcon", "saves"):
            try:
                best = pipeline.best_run(name)
                if best is not None and isinstance(best.get("params"), dict):
                    pipeline.tuned_params[name] = best["params"]
            except Exception:
                pass

    odds_hist = load_historical_odds(data_dir, use_closing=False)
    teams_all = attach_market_odds(teams_all, odds_hist)

    if verbose:
        matched_odds = teams_all["mkt_goals_against"].notna().mean()
        print(f"\nBenchmarking seasons={seasons}, backend={backend}, refit_every={refit_every}, "
              f"n_sims={n_sims}, use_lineups={use_lineups}")
        print(f"Historical opening odds coverage on team-sides: {matched_odds:.2%}")
        print(f"Configs: {[c[0] for c in configs]}")

    records = []
    for season in seasons:
        truth_all = load_season_fpl_truth(season, Path(data_dir), pipeline_df=df_all)
        df_season = df_all[df_all["season"].astype(str).eq(season)]
        gws = sorted(
            set(pd.to_numeric(df_season["gameweek"], errors="coerce").dropna().astype(int).unique())
            & set(truth_all["gameweek"].unique())
        )
        if not gws:
            print(f"WARNING: No overlapping GWs for season {season}; skipping.")
            continue

        # Chunk GWs into expanding-window refit blocks.
        chunks = [gws[i:i + refit_every] for i in range(0, len(gws), refit_every)]
        for ci, chunk_gws in enumerate(chunks, 1):
            gw_lo, gw_hi = chunk_gws[0], chunk_gws[-1]
            chunk_rows = df_season[
                pd.to_numeric(df_season["gameweek"], errors="coerce").isin(chunk_gws)
            ]
            chunk_cutoff = pd.to_datetime(chunk_rows["forecast_time"], utc=True).min()
            df_train = df_all[pd.to_datetime(df_all["result_time"], utc=True) < chunk_cutoff].copy()
            teams_chunk = teams_all[
                teams_all["match_id"].isin(df_train["match_id"])
                | teams_all["match_id"].isin(chunk_rows["match_id"])
            ].copy()

            t_fit = time.time()
            if verbose:
                print(f"\n[{season}] Chunk {ci}/{len(chunks)} GW{gw_lo}-GW{gw_hi}: "
                      f"training {backend} on {len(df_train):,} rows (< {chunk_cutoff.date()})...",
                      flush=True)
            fitted = _fit_chunk_models(pipeline, df_all, df_train, cal_all, teams_chunk, backend, verbose=False)
            if verbose:
                print(f"  fitted in {time.time() - t_fit:.1f}s", flush=True)

            # Precompute stats-model goals_against for all team-sides in this chunk.
            chunk_team_mask = teams_chunk["match_id"].isin(chunk_rows["match_id"])
            teams_eval_chunk = teams_chunk[chunk_team_mask].copy()
            base_ga_chunk = fitted["clean_sheet"].predict_goals_against(teams_eval_chunk)
            teams_eval_chunk["_base_ga"] = base_ga_chunk

            for gw in chunk_gws:
                truth_gw = truth_all[truth_all["gameweek"] == gw].copy()
                cand = _build_gw_candidate_frame(pipeline, df_all, cal_all, season, gw, truth_gw)
                if cand.empty:
                    continue

                gw_mids = cand["match_id"].unique()
                teams_gw = teams_eval_chunk[teams_eval_chunk["match_id"].isin(gw_mids)].copy()
                base_ga_gw = teams_gw["_base_ga"].to_numpy(float)

                # Minutes distribution (optional pre-deadline lineup snapshot on 2026/27).
                lineup_p_start, lineup_avail = None, None
                if use_lineups:
                    gw_cutoff = pd.to_datetime(cand["forecast_time"], utc=True).min()
                    lu = _load_lineup_snapshot_for_gw(Path(data_dir), gw, season, gw_cutoff)
                    if lu is not None and not lu.empty:
                        from src.lineups import build_overrides, match_lineups
                        m_lu = match_lineups(lu, cand, verbose=False)
                        ov = build_overrides(m_lu, cand, verbose=False)
                        lineup_p_start = ov["lineup_p_start"].to_numpy()
                        lineup_avail = ov["lineup_available"].to_numpy()

                appear = (
                    fitted["minutes"].predict_appear_proba(cand)
                    if fitted["minutes"].appear_is_fitted
                    else np.ones(len(cand))
                )
                avail = np.where(np.isfinite(lineup_avail), lineup_avail, 1.0) if lineup_avail is not None else np.ones(len(cand))
                probability, state_minutes = fitted["minutes"].predict_distribution(
                    cand,
                    lineup_p_start=lineup_p_start,
                    appear_prob=appear,
                    availability=avail,
                    cap_keepers=True,
                )
                cand["pred_appear_prob"] = 1.0 - probability[:, 0]
                cand["pred_minutes"] = np.divide(
                    (probability * state_minutes).sum(axis=1),
                    cand["pred_appear_prob"].to_numpy(),
                    out=np.zeros(len(cand)),
                    where=cand["pred_appear_prob"].to_numpy() > 0,
                )

                # Precompute base player components once per GW (reused for neural & baseline).
                cand_base = cand.copy()
                cand_base["pred_goals_against"] = pipeline._map_team_prediction(cand_base, teams_gw, base_ga_gw)
                cand_base["pred_team_goals"] = pipeline._map_team_prediction(cand_base, teams_gw, base_ga_gw, opponent=True)
                cand_base["pred_cs_prob"] = np.exp(-cand_base["pred_goals_against"])
                base_components = pipeline._predict_player_components(cand_base, fitted)

                for cfg_name, w_mkt, alpha_atk in configs:
                    res = _score_single_gw(
                        pipeline=pipeline,
                        cand=cand,
                        truth_gw=truth_gw,
                        teams_gw=teams_gw,
                        base_ga=base_ga_gw,
                        fitted=fitted,
                        probability=probability,
                        state_minutes=state_minutes,
                        base_components=base_components,
                        w_market=w_mkt,
                        alpha_attack=alpha_atk,
                        backend=backend,
                        n_sims=n_sims,
                        seed=42 + gw,
                    )
                    records.append({
                        "season": season,
                        "gameweek": gw,
                        "config": cfg_name,
                        "w_market": w_mkt,
                        "alpha_attack": alpha_atk,
                        **res,
                    })

            if verbose:
                sub_c = pd.DataFrame([r for r in records if r["season"] == season and r["gameweek"] in chunk_gws])
                for cfg_name, _, _ in configs[:2]:
                    sc = sub_c[sub_c["config"] == cfg_name]
                    print(f"    {cfg_name:<14}: FH={sc['fh_pts'].mean():.2f} "
                          f"xFH={sc['fh_xpts'].mean():.2f} Cap={sc['cap_pts'].mean():.2f} "
                          f"RMSE1%={sc['rmse_1pct'].mean():.4f} PDev={sc['team_pdev'].mean():.4f}")

    res_df = pd.DataFrame(records)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out_csv, index=False)
        if verbose:
            print(f"\nSaved per-GW results -> {out_csv}")

    if verbose and not res_df.empty:
        _print_summary(res_df, time.time() - t0)
    return res_df


def _print_summary(res_df: pd.DataFrame, elapsed_s: float):
    base_name = res_df["config"].iloc[0]
    base = res_df[res_df["config"] == base_name].set_index(["season", "gameweek"])

    def _block(sub: pd.DataFrame, title: str):
        n_gws = sub.groupby("config").size().iloc[0]
        print(f"\n{'=' * 108}")
        print(f"{title} ({n_gws} GWs)")
        print(f"{'=' * 108}")
        hdr = (f"{'Config':<15} {'FH/GW':>7} {'dFH':>7} {'xFH/GW':>7} {'dxFH':>7} "
               f"{'Cap':>6} {'xCap':>6} {'RMSE1%':>8} {'Top30R':>8} {'T30Bias':>8} "
               f"{'TeamPD':>8} {'CSBrier':>8}")
        print(hdr)
        print("-" * len(hdr))
        b = sub[sub["config"] == base_name].set_index(["season", "gameweek"])
        for cfg, grp in sub.groupby("config", sort=False):
            g = grp.set_index(["season", "gameweek"]).reindex(b.index)
            dfh = g["fh_pts"] - b["fh_pts"]
            dxfh = g["fh_xpts"] - b["fh_xpts"]
            t_xfh = (dxfh.mean() / (dxfh.std(ddof=1) / np.sqrt(len(dxfh)))) if len(dxfh) > 1 and dxfh.std(ddof=1) > 0 else 0.0
            t30_bias = g["pred_top30"].mean() - g["act_top30"].mean()
            print(
                f"{cfg:<15} {g['fh_pts'].mean():>7.2f} {dfh.mean():>+7.2f} "
                f"{g['fh_xpts'].mean():>7.2f} {dxfh.mean():>+7.2f} "
                f"{g['cap_pts'].mean():>6.2f} {g['cap_xpts'].mean():>6.2f} "
                f"{g['rmse_1pct'].mean():>8.4f} {g['rmse_top30'].mean():>8.4f} "
                f"{t30_bias:>+8.3f} {g['team_pdev'].mean():>8.4f} {g['cs_brier'].mean():>8.5f}"
                + (f"  (t_xFH={t_xfh:+.2f})" if cfg != base_name else "")
            )

        # Positional calibration for baseline vs best xFH config.
        best_cfg = sub.groupby("config")["fh_xpts"].mean().idxmax()
        print(f"\n  Positional bias on 1%+ owned (mean pred - mean actual) [{base_name} -> {best_cfg}]:")
        for pos in ("GK", "DEF", "MID", "FWD"):
            gb = sub[sub["config"] == base_name]
            gm = sub[sub["config"] == best_cfg]
            print(f"    {pos:<4}: {gb[f'pred_{pos}'].mean():.3f} vs {gb[f'act_{pos}'].mean():.3f} "
                  f"({gb[f'pred_{pos}'].mean() - gb[f'act_{pos}'].mean():+.3f})  ->  "
                  f"{gm[f'pred_{pos}'].mean():.3f} vs {gm[f'act_{pos}'].mean():.3f} "
                  f"({gm[f'pred_{pos}'].mean() - gm[f'act_{pos}'].mean():+.3f})")

    _block(res_df, "OVERALL WALK-FORWARD FREE HIT BENCHMARK")
    if res_df["season"].nunique() > 1:
        for season, grp in res_df.groupby("season", sort=True):
            _block(grp, f"SEASON {season}")
    print(f"\nCompleted in {elapsed_s:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Multi-season walk-forward Free Hit benchmark")
    parser.add_argument(
        "--seasons", nargs="+", default=["2024/2025", "2026/2027"],
        help="Seasons to benchmark (e.g. 2023/2024 2024/2025 2026/2027)",
    )
    parser.add_argument("--backend", choices=["xgboost", "neural"], default="xgboost")
    parser.add_argument("--refit-every", type=int, default=10, help="GWs per expanding refit chunk")
    parser.add_argument("--n-sims", type=int, default=2000, help="Bonus Monte Carlo simulations per GW")
    parser.add_argument(
        "--configs", nargs="+", default=None,
        help="List of name:w_market:alpha_attack specs (default: sweep w=0, 0.5, 0.7 x alpha=0..1)",
    )
    parser.add_argument("--use-lineups", action="store_true",
                        help="Apply pre-deadline RotoWire lineup snapshots on 2026/27")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--feature-cache", default=None,
                        help="Optional pickle path to cache df_all/cal_all/teams_all across runs")
    args = parser.parse_args()

    configs = _parse_configs(args.configs) if args.configs else None
    run_benchmark(
        seasons=args.seasons,
        backend=args.backend,
        refit_every=args.refit_every,
        n_sims=args.n_sims,
        configs=configs,
        use_lineups=args.use_lineups,
        data_dir=args.data_dir,
        out_csv=args.out_csv,
        feature_cache=args.feature_cache,
    )


if __name__ == "__main__":
    main()
