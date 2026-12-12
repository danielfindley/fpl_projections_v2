"""Match-level betting odds ingestion, devigging, and Dixon-Coles Poisson inversion.

Converts 1X2 and Over/Under 2.5 match odds into implied team goal expectations
(``mkt_lambda_for``, ``mkt_lambda_against``) and clean-sheet probabilities
(``mkt_cs_prob``).

Historical data (2020/21 onwards) comes from football-data.co.uk's free E0 CSVs
using pre-match opening odds by default (never post-lineup closing odds) so
training and walk-forward backtests remain strictly leak-free. Live upcoming
fixtures pull from The Odds API when ``THE_ODDS_API_KEY`` is set, with a free
keyless fallback to football-data.co.uk's ``fixtures.csv`` (published Friday
mornings before weekend deadlines).
"""
from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import gammaln


FOOTBALL_DATA_SEASONS = [
    ("2021", "2020/2021"),
    ("2122", "2021/2022"),
    ("2223", "2022/2023"),
    ("2324", "2023/2024"),
    ("2425", "2024/2025"),
    ("2526", "2025/2026"),
    ("2627", "2026/2027"),
]

# Map football-data.co.uk / The Odds API names -> pipeline canonical lowercase names.
ODDS_TEAM_ALIASES = {
    "man city": "manchester city",
    "man united": "manchester united",
    "man utd": "manchester united",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "nott'm forest": "nottingham forest",
    "nottm forest": "nottingham forest",
    "wolves": "wolverhampton wanderers",
    "wolverhampton": "wolverhampton wanderers",
    "brighton": "brighton and hove albion",
    "brighton & hove albion": "brighton and hove albion",
    "west ham": "west ham united",
    "newcastle": "newcastle united",
    "leicester": "leicester city",
    "leeds": "leeds united",
    "afc bournemouth": "bournemouth",
    "coventry": "coventry city",
    "hull": "hull city",
    "ipswich": "ipswich town",
    "luton": "luton town",
    "norwich": "norwich city",
    "sheffield utd": "sheffield united",
    "west brom": "west bromwich albion",
}

_KEEP_COLS = [
    "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
    "BFEH", "BFED", "BFEA", "PSH", "PSD", "PSA", "AvgH", "AvgD", "AvgA",
    "B365H", "B365D", "B365A",
    "BFE>2.5", "BFE<2.5", "P>2.5", "P<2.5", "Avg>2.5", "Avg<2.5",
    "B365>2.5", "B365<2.5",
    "BFECH", "BFECD", "BFECA", "PSCH", "PSCD", "PSCA", "AvgCH", "AvgCD", "AvgCA",
    "BFEC>2.5", "BFEC<2.5", "PC>2.5", "PC<2.5", "AvgC>2.5", "AvgC<2.5",
    "AHh", "BFEAHH", "BFEAHA", "PAHH", "PAHA", "AvgAHH", "AvgAHA",
]

# Precomputed factorial grid for Dixon-Coles inversion (0..10 goals per side).
_G = np.arange(11, dtype=float)
_LOG_FACT = gammaln(_G + 1.0)
_I, _J = np.meshgrid(_G, _G, indexing="ij")
_HOME_WIN = _I > _J
_DRAW = _I == _J
_AWAY_WIN = _I < _J
_OVER_25 = (_I + _J) >= 3

# Default log-space blend weight on market-implied lambda when combined with the
# team goals model: log(lam) = w * log(mkt_lam) + (1 - w) * log(model_lam).
# Tuned strictly on pre-match opening odds:
#  - rho=0.0 matches actual 2021/22-2025/26 PL mean goals within +0.006 and
#    minimizes both Poisson deviance (1.0909) and clean-sheet Brier (0.1741).
#  - w=0.65, alpha=0.75 (for neural, where EventNet excludes pred_team_goals)
#    beats stats-only on 67.3% of GWs on fplbench 1%+ owned RMSE, 61.5% on
#    Top-30 RMSE, and lifts Free Hit actual & xPts across 52 neural + 90 XGB GWs.
DEFAULT_MARKET_WEIGHT = 0.65
DEFAULT_ATTACK_ALPHA = 0.75
DEFAULT_DC_RHO = 0.0

# Team-level goal/assist rate reconciliation (validated across 52 GPU neural GWs
# and 90 XGBoost GWs): aligns each club's per-990 player goal and assist sums
# toward its match-level expected goals (pred_team_goals, already blended with
# market odds). Coverage is capped at 1.0 so clubs with >990 projected minutes
# are never boosted above their match expectation.
DEFAULT_RECONCILE_GAMMA = 0.75
DEFAULT_GOAL_PER_TEAM_GOAL = 0.95    # ~3% own goals + ~2% unmodeled sub mins
DEFAULT_ASSIST_PER_TEAM_GOAL = 0.85  # ~0.89 FPL assists per non-OG team goal
# Log-space blend weight on power-devigged UK Anytime Goalscorer (ATGS) odds
# when player-level prop markets are available for the target gameweek.
DEFAULT_ATGS_WEIGHT = 0.65


def normalize_odds_team(name) -> str:
    """Canonical lowercase club name matching ``pipeline.normalize_team_name``."""
    if pd.isna(name):
        return ""
    s = str(name).lower().replace("_", " ").strip()
    s = " ".join(s.split())
    return ODDS_TEAM_ALIASES.get(s, s)


def devig_power(odds) -> np.ndarray:
    """Remove bookmaker overround via the power method (handles favorite-longshot bias).

    Finds ``k > 0`` such that ``sum((1 / o_i) ** k) == 1``. Falls back to
    proportional normalization if implied probabilities already sum to <= 1.
    """
    arr = np.asarray(odds, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 1.0):
        return np.full_like(arr, np.nan)
    q = 1.0 / arr
    s = float(q.sum())
    if s <= 1.0 + 1e-9:
        return q / s
    try:
        k = brentq(lambda c: float(np.sum(q ** c)) - 1.0, 1.0, 20.0, xtol=1e-9)
        p = q ** k
        return p / p.sum()
    except ValueError:
        return q / s


def _dc_matrix(lam_h: float, lam_a: float, rho: float = DEFAULT_DC_RHO) -> np.ndarray:
    """Dixon-Coles adjusted bivariate Poisson scoreline probabilities (0..10)."""
    log_ph = _G * np.log(lam_h) - lam_h - _LOG_FACT
    log_pa = _G * np.log(lam_a) - lam_a - _LOG_FACT
    mat = np.exp(log_ph[:, None] + log_pa[None, :])
    if rho != 0.0:
        # Clamp low-score multipliers safely above zero for extreme lambdas.
        mat[0, 0] *= max(1.0 - lam_h * lam_a * rho, 1e-4)
        mat[0, 1] *= max(1.0 + lam_h * rho, 1e-4)
        mat[1, 0] *= max(1.0 + lam_a * rho, 1e-4)
        mat[1, 1] *= max(1.0 - rho, 1e-4)
    total = mat.sum()
    return mat / total if total > 0 else mat


def invert_dixon_coles(
    p_home: float,
    p_draw: float,
    p_away: float,
    p_over25: float | None = None,
    rho: float = DEFAULT_DC_RHO,
) -> tuple[float, float, float, float]:
    """Solve for ``(lam_home, lam_away, cs_home, cs_away)`` matching 1X2 + O/U 2.5."""
    if not (np.isfinite(p_home) and np.isfinite(p_draw) and np.isfinite(p_away)):
        return np.nan, np.nan, np.nan, np.nan
    target_1x2 = np.clip(np.array([p_home, p_draw, p_away], dtype=float), 1e-5, 1.0)
    target_1x2 /= target_1x2.sum()
    has_ou = p_over25 is not None and np.isfinite(p_over25) and 0.01 < p_over25 < 0.99

    def loss(x):
        lh, la = float(np.exp(x[0])), float(np.exp(x[1]))
        mat = _dc_matrix(lh, la, rho)
        pred_1x2 = np.array([mat[_HOME_WIN].sum(), mat[_DRAW].sum(), mat[_AWAY_WIN].sum()])
        err = float(np.sum((pred_1x2 - target_1x2) ** 2))
        if has_ou:
            pred_ou = float(mat[_OVER_25].sum())
            err += 1.5 * (pred_ou - float(p_over25)) ** 2
        else:
            # Mildly anchor total goals near PL mean (~2.75) when O/U is absent.
            err += 0.02 * (lh + la - 2.75) ** 2
        return err

    # Fast warm start from home-away probability ratio
    ratio = np.clip((p_home + 0.5 * p_draw) / max(p_away + 0.5 * p_draw, 0.05), 0.25, 4.0)
    tot0 = 2.75 if not has_ou else float(np.clip(1.6 + 2.4 * p_over25, 1.8, 4.2))
    lh0 = np.clip(tot0 * ratio / (1.0 + ratio), 0.3, 4.0)
    la0 = np.clip(tot0 - lh0, 0.3, 4.0)

    res = minimize(
        loss,
        x0=np.log([lh0, la0]),
        method="L-BFGS-B",
        bounds=[(np.log(0.25), np.log(4.5)), (np.log(0.25), np.log(4.5))],
    )
    lam_h, lam_a = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    mat = _dc_matrix(lam_h, lam_a, rho)
    cs_h = float(mat[:, 0].sum())  # home keeps CS when away scores 0
    cs_a = float(mat[0, :].sum())  # away keeps CS when home scores 0
    return lam_h, lam_a, cs_h, cs_a


def _extract_row_odds(row, use_closing: bool = False):
    """Pick sharpest available 1X2 + O/U 2.5 pair from a football-data row."""
    if use_closing:
        h2h_sets = [
            ("BFE_close", ("BFECH", "BFECD", "BFECA")),
            ("PS_close", ("PSCH", "PSCD", "PSCA")),
            ("Avg_close", ("AvgCH", "AvgCD", "AvgCA")),
            ("BFE_open", ("BFEH", "BFED", "BFEA")),
            ("PS_open", ("PSH", "PSD", "PSA")),
            ("Avg_open", ("AvgH", "AvgD", "AvgA")),
            ("B365_open", ("B365H", "B365D", "B365A")),
        ]
        ou_sets = [
            ("BFEC>2.5", "BFEC<2.5"),
            ("PC>2.5", "PC<2.5"),
            ("AvgC>2.5", "AvgC<2.5"),
            ("BFE>2.5", "BFE<2.5"),
            ("P>2.5", "P<2.5"),
            ("Avg>2.5", "Avg<2.5"),
            ("B365>2.5", "B365<2.5"),
        ]
    else:
        h2h_sets = [
            ("BFE", ("BFEH", "BFED", "BFEA")),
            ("PS", ("PSH", "PSD", "PSA")),
            ("Avg", ("AvgH", "AvgD", "AvgA")),
            ("B365", ("B365H", "B365D", "B365A")),
        ]
        ou_sets = [
            ("BFE>2.5", "BFE<2.5"),
            ("P>2.5", "P<2.5"),
            ("Avg>2.5", "Avg<2.5"),
            ("B365>2.5", "B365<2.5"),
        ]

    src, h2h = None, None
    for label, cols in h2h_sets:
        if all(c in row and pd.notna(row[c]) and float(row[c]) > 1.0 for c in cols):
            src = label
            h2h = [float(row[c]) for c in cols]
            break
    ou = None
    for c_over, c_under in ou_sets:
        if (c_over in row and c_under in row
                and pd.notna(row[c_over]) and pd.notna(row[c_under])
                and float(row[c_over]) > 1.0 and float(row[c_under]) > 1.0):
            ou = [float(row[c_over]), float(row[c_under])]
            break
    return src, h2h, ou


def refresh_football_data_odds(
    data_dir: str | Path = "data",
    seasons: list[tuple[str, str]] | None = None,
    verbose: bool = True,
) -> Path:
    """Download/update football-data.co.uk Premier League odds CSVs."""
    import requests

    seasons = seasons or FOOTBALL_DATA_SEASONS
    frames = []
    for code, season in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
        resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200 or len(resp.text) < 200:
            continue
        df = pd.read_csv(io.StringIO(resp.content.decode("utf-8-sig")), on_bad_lines="skip")
        df = df[df["HomeTeam"].notna() & df["AwayTeam"].notna()].copy()
        sub = df[[c for c in _KEEP_COLS if c in df.columns]].copy()
        sub.insert(0, "season", season)
        frames.append(sub)
    if not frames:
        raise RuntimeError("Could not download any football-data.co.uk E0 odds CSVs")
    out = pd.concat(frames, ignore_index=True)
    out_path = Path(data_dir) / "odds" / "football_data_e0.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    if verbose:
        print(f"  Refreshed historical odds: {len(out):,} matches -> {out_path}")
    return out_path


def solve_odds_frame(raw: pd.DataFrame, use_closing: bool = False,
                     rho: float = DEFAULT_DC_RHO) -> pd.DataFrame:
    """Convert raw football-data match rows into implied lambdas and CS probs."""
    rows = []
    for _, r in raw.iterrows():
        src, h2h, ou = _extract_row_odds(r, use_closing=use_closing)
        if h2h is None:
            continue
        p_h, p_d, p_a = devig_power(h2h)
        p_o25 = float(devig_power(ou)[0]) if ou is not None else np.nan
        lam_h, lam_a, cs_h, cs_a = invert_dixon_coles(p_h, p_d, p_a, p_o25 if np.isfinite(p_o25) else None, rho=rho)
        rows.append({
            "season": r.get("season", ""),
            "home_norm": normalize_odds_team(r["HomeTeam"]),
            "away_norm": normalize_odds_team(r["AwayTeam"]),
            "odds_date": r.get("Date"),
            "mkt_p_home": float(p_h),
            "mkt_p_draw": float(p_d),
            "mkt_p_away": float(p_a),
            "mkt_p_over25": float(p_o25) if np.isfinite(p_o25) else np.nan,
            "mkt_lam_home": lam_h,
            "mkt_lam_away": lam_a,
            "mkt_cs_home": cs_h,
            "mkt_cs_away": cs_a,
            "odds_source": src,
        })
    return pd.DataFrame(rows)


def load_historical_odds(
    data_dir: str | Path = "data",
    use_closing: bool = False,
    refresh: bool = False,
    rho: float = DEFAULT_DC_RHO,
) -> pd.DataFrame:
    """Load solved historical match odds (cached in ``data/odds/football_data_e0.csv``)."""
    path = Path(data_dir) / "odds" / "football_data_e0.csv"
    if refresh or not path.exists():
        refresh_football_data_odds(data_dir, verbose=False)
    if not path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(path, low_memory=False)
    return solve_odds_frame(raw, use_closing=use_closing, rho=rho)


def _read_env_key(name: str = "THE_ODDS_API_KEY", data_dir: str | Path = "data") -> str | None:
    """Look up ``name`` in process env, then local gitignored ``.env`` files."""
    val = os.environ.get(name)
    if val:
        return val.strip()
    candidates = [Path(data_dir).resolve().parent / ".env", Path(".env")]
    seen = set()
    for env_path in candidates:
        if env_path in seen or not env_path.exists():
            continue
        seen.add(env_path)
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() == name:
                    cleaned = v.strip().strip('"').strip("'")
                    if cleaned:
                        return cleaned
        except OSError:
            continue
    return None


def fetch_live_odds(
    fixtures: pd.DataFrame | None = None,
    gameweek: int | None = None,
    season: str = "2026/2027",
    data_dir: str | Path = "data",
    api_key: str | None = None,
    snapshot: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Fetch upcoming Premier League 1X2 + Over/Under 2.5 match odds.

    Tries The Odds API when ``api_key``, ``THE_ODDS_API_KEY``, or ``.env``
    supplies a key, then falls back to football-data.co.uk's keyless
    ``fixtures.csv`` (published Fridays before weekend deadlines). Snapshots
    successful fetches to ``data/odds/gw{N}_{timestamp}.csv``.
    """
    import requests

    key = api_key or _read_env_key("THE_ODDS_API_KEY", data_dir=data_dir)
    solved = pd.DataFrame()

    if key:
        try:
            resp = requests.get(
                "https://api.the-odds-api.com/v4/sports/soccer_epl/odds",
                params={
                    "apiKey": key,
                    "regions": "eu,uk",
                    "markets": "h2h,totals",
                    "oddsFormat": "decimal",
                },
                timeout=20,
            )
            resp.raise_for_status()
            events = resp.json()
            sharp_order = ("pinnacle", "betfair_ex_eu", "betfair_ex_uk", "matchbook", "marathonbet")
            rows = []
            for ev in events:
                home, away = ev.get("home_team", ""), ev.get("away_team", "")
                bms = ev.get("bookmakers") or []
                h2h_by_bm, ou_by_bm = {}, {}
                for bm in bms:
                    bk = bm.get("key", "")
                    for mk in bm.get("markets") or []:
                        if mk.get("key") == "h2h":
                            prices = {o["name"]: float(o["price"]) for o in mk.get("outcomes") or []}
                            if home in prices and away in prices and "Draw" in prices:
                                h2h_by_bm[bk] = (prices[home], prices["Draw"], prices[away])
                        elif mk.get("key") == "totals":
                            o25 = [float(o["price"]) for o in mk.get("outcomes") or []
                                   if o.get("name") == "Over" and o.get("point") == 2.5]
                            u25 = [float(o["price"]) for o in mk.get("outcomes") or []
                                   if o.get("name") == "Under" and o.get("point") == 2.5]
                            if o25 and u25:
                                ou_by_bm[bk] = (o25[0], u25[0])
                if not h2h_by_bm:
                    continue
                chosen_h2h = next((h2h_by_bm[k] for k in sharp_order if k in h2h_by_bm), None)
                src = next((k for k in sharp_order if k in h2h_by_bm), "consensus")
                if chosen_h2h is None:
                    arr = np.array(list(h2h_by_bm.values()))
                    chosen_h2h = tuple(np.median(arr, axis=0))
                chosen_ou = next((ou_by_bm[k] for k in sharp_order if k in ou_by_bm), None)
                if chosen_ou is None and ou_by_bm:
                    chosen_ou = tuple(np.median(np.array(list(ou_by_bm.values())), axis=0))
                p_h, p_d, p_a = devig_power(chosen_h2h)
                p_o25 = float(devig_power(chosen_ou)[0]) if chosen_ou is not None else np.nan
                lam_h, lam_a, cs_h, cs_a = invert_dixon_coles(
                    p_h, p_d, p_a, p_o25 if np.isfinite(p_o25) else None
                )
                rows.append({
                    "season": season,
                    "home_norm": normalize_odds_team(home),
                    "away_norm": normalize_odds_team(away),
                    "odds_date": ev.get("commence_time"),
                    "mkt_p_home": float(p_h),
                    "mkt_p_draw": float(p_d),
                    "mkt_p_away": float(p_a),
                    "mkt_p_over25": float(p_o25) if np.isfinite(p_o25) else np.nan,
                    "mkt_lam_home": lam_h,
                    "mkt_lam_away": lam_a,
                    "mkt_cs_home": cs_h,
                    "mkt_cs_away": cs_a,
                    "odds_source": f"odds_api:{src}",
                })
            solved = pd.DataFrame(rows)
            if verbose:
                rem = resp.headers.get("x-requests-remaining", "?")
                print(f"  Live odds (The Odds API): {len(solved)} EPL fixtures (remaining quota: {rem})")
        except Exception as exc:
            if verbose:
                print(f"  WARNING: The Odds API fetch failed ({type(exc).__name__}: {exc}); trying football-data.co.uk")

    if solved.empty:
        try:
            resp = requests.get(
                "https://www.football-data.co.uk/fixtures.csv",
                timeout=20,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.content.decode("utf-8-sig")), on_bad_lines="skip")
            if "Div" in df.columns:
                e0 = df[df["Div"].eq("E0") & df["HomeTeam"].notna() & df["AwayTeam"].notna()].copy()
                if len(e0):
                    e0["season"] = season
                    solved = solve_odds_frame(e0, use_closing=False)
                    if verbose:
                        print(f"  Live odds (football-data.co.uk fixtures.csv): {len(solved)} EPL fixtures")
                elif verbose:
                    print("  Live odds: football-data.co.uk fixtures.csv has no upcoming E0 fixtures yet (publishes Fridays)")
        except Exception as exc:
            if verbose:
                print(f"  WARNING: football-data.co.uk live fixtures fetch failed ({type(exc).__name__}: {exc})")

    if fixtures is not None and len(fixtures) and not solved.empty:
        # Filter to target-GW matchups when fixture list is supplied.
        target_pairs = {
            (normalize_odds_team(r["home_team"]), normalize_odds_team(r["away_team"]))
            for _, r in fixtures.iterrows()
            if pd.notna(r.get("home_team")) and pd.notna(r.get("away_team"))
        }
        if target_pairs:
            keep = [
                (h, a) in target_pairs
                for h, a in zip(solved["home_norm"], solved["away_norm"])
            ]
            solved = solved.loc[keep].reset_index(drop=True)
            if verbose:
                print(f"  Matched live odds to {len(solved)}/{len(target_pairs)} target-GW fixtures")

    if snapshot and not solved.empty and gameweek is not None:
        out_dir = Path(data_dir) / "odds"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_path = out_dir / f"gw{gameweek}_{ts}.csv"
        snap = solved.copy()
        snap.insert(0, "gameweek", int(gameweek))
        snap.insert(1, "scraped_at", datetime.now().isoformat(timespec="seconds"))
        snap.to_csv(snap_path, index=False)
        if verbose:
            print(f"  Odds snapshot: {len(snap)} fixtures -> {snap_path}")

    return solved


def attach_market_odds(team_df: pd.DataFrame, odds_df: pd.DataFrame) -> pd.DataFrame:
    """Join market-implied goals against/for and CS prob onto a team-side frame.

    Adds ``mkt_goals_against``, ``mkt_team_goals``, ``mkt_cs_prob`` aligned to
    each defending team-side row (matching ``CleanSheetModel`` semantics where
    the row predicts goals conceded by ``team``).
    """
    out = team_df.copy()
    for col in ("mkt_goals_against", "mkt_team_goals", "mkt_cs_prob"):
        out[col] = np.nan
    if odds_df is None or odds_df.empty or out.empty:
        return out

    lookup = {}
    for r in odds_df.itertuples(index=False):
        key = (str(r.season), str(r.home_norm), str(r.away_norm))
        # Home side concedes away goals (mkt_lam_away), scores home goals (mkt_lam_home)
        lookup[(key[0], key[1], key[2], 1)] = (r.mkt_lam_away, r.mkt_lam_home, r.mkt_cs_home)
        # Away side concedes home goals (mkt_lam_home), scores away goals (mkt_lam_away)
        lookup[(key[0], key[2], key[1], 0)] = (r.mkt_lam_home, r.mkt_lam_away, r.mkt_cs_away)

    t_norm = out["team"].map(normalize_odds_team).to_numpy()
    o_norm = out["opponent"].map(normalize_odds_team).to_numpy()
    seasons = out["season"].astype(str).to_numpy()
    homes = pd.to_numeric(out["is_home"], errors="coerce").fillna(0).astype(int).to_numpy()

    ga = np.full(len(out), np.nan)
    gf = np.full(len(out), np.nan)
    cs = np.full(len(out), np.nan)
    for i, k in enumerate(zip(seasons, t_norm, o_norm, homes)):
        val = lookup.get(k)
        if val is not None:
            ga[i], gf[i], cs[i] = val
    out["mkt_goals_against"] = ga
    out["mkt_team_goals"] = gf
    out["mkt_cs_prob"] = cs
    return out


def blend_with_market(
    model_ga: np.ndarray,
    market_ga: np.ndarray,
    weight: float = DEFAULT_MARKET_WEIGHT,
    lo: float = 0.20,
    hi: float = 5.50,
) -> np.ndarray:
    """Log-space shrinkage blend of model and market goals-against lambdas.

    Rows without market odds (NaN) keep the pure model prediction untouched.
    """
    m = np.clip(np.asarray(model_ga, dtype=float), lo, hi)
    mkt = np.asarray(market_ga, dtype=float)
    have = np.isfinite(mkt) & (mkt > 0)
    if not have.any() or weight <= 0:
        return m
    w = float(np.clip(weight, 0.0, 1.0))
    blended = np.exp(w * np.log(np.clip(mkt[have], lo, hi)) + (1.0 - w) * np.log(m[have]))
    out = m.copy()
    out[have] = np.clip(blended, lo, hi)
    return out


def scale_attackers_for_market(
    pred_goals: np.ndarray,
    pred_assists: np.ndarray,
    blended_team_goals: np.ndarray,
    stats_team_goals: np.ndarray,
    alpha: float = DEFAULT_ATTACK_ALPHA,
    min_ratio: float = 0.5,
    max_ratio: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate market-vs-stats team scoring shifts into attacker rates.

    Used when the player event model does not consume ``pred_team_goals``
    directly (production ``neural`` backend). Scales expected goals and assists
    by ``(blended_team_goals / stats_team_goals) ** alpha`` with safe clamping.
    Rows where market odds did not move team goals get an exact 1.0 multiplier.
    """
    g = np.asarray(pred_goals, dtype=float)
    a = np.asarray(pred_assists, dtype=float)
    if alpha == 0.0:
        return g.copy(), a.copy(), np.ones_like(g)
    btg = np.asarray(blended_team_goals, dtype=float)
    stg = np.asarray(stats_team_goals, dtype=float)
    valid = np.isfinite(btg) & np.isfinite(stg) & (stg > 0.1) & (btg > 0.1)
    ratio = np.ones_like(g, dtype=float)
    ratio[valid] = np.clip(btg[valid] / np.maximum(stg[valid], 0.25), min_ratio, max_ratio)
    mult = ratio ** float(alpha)
    return g * mult, a * mult, mult


def reconcile_team_attack_rates(
    frame: pd.DataFrame,
    pred_goals: np.ndarray,
    pred_assists: np.ndarray,
    appear_prob: np.ndarray,
    pred_minutes: np.ndarray,
    gamma: float = DEFAULT_RECONCILE_GAMMA,
    goal_factor: float = DEFAULT_GOAL_PER_TEAM_GOAL,
    assist_factor: float = DEFAULT_ASSIST_PER_TEAM_GOAL,
    min_cov: float = 0.45,
    max_cov: float = 1.0,
    min_ratio: float = 0.65,
    max_ratio: float = 1.50,
    min_team_minutes: float = 450.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconcile per-club player goal and assist sums toward ``pred_team_goals``.

    For each ``(match_id, team)`` fixture side:
      1. Compute expected team minutes ``sum_m = sum(appear_prob * pred_minutes)``,
         unconditional team goals ``sum_g = sum(appear_prob * pred_goals)``,
         and unconditional team assists ``sum_a = sum(appear_prob * pred_assists)``.
      2. Compute squad coverage ``cov = clip(sum_m / 990, min_cov, max_cov)`` with
         ``max_cov = 1.0`` so teams whose projected minutes exceed 990 are never
         boosted beyond their team goal expectation.
      3. Scale each player's conditional ``pred_goals`` and ``pred_assists`` by
         ``clip(goal_factor * pred_team_goals / (sum_g / cov), min_ratio, max_ratio) ** gamma``
         and ``clip(assist_factor * pred_team_goals / (sum_a / cov), min_ratio, max_ratio) ** gamma``.

    Fixture sides with ``sum_m < min_team_minutes`` or missing ``pred_team_goals``
    receive an exact 1.0 multiplier.
    """
    g = np.asarray(pred_goals, dtype=float)
    a = np.asarray(pred_assists, dtype=float)
    n = len(g)
    ones = np.ones(n, dtype=float)
    if n == 0 or gamma <= 0.0 or "team" not in frame.columns or "pred_team_goals" not in frame.columns:
        return g.copy(), a.copy(), ones, ones.copy()

    p_app = np.clip(np.asarray(appear_prob, dtype=float), 0.0, 1.0)
    mins = np.clip(np.asarray(pred_minutes, dtype=float), 0.0, 90.0)
    um = p_app * mins
    ug = np.clip(g, 0.0, None) * p_app
    ua = np.clip(a, 0.0, None) * p_app

    if "match_id" in frame.columns:
        key_cols = ["match_id", "team"]
        tmp = pd.DataFrame({
            "match_id": frame["match_id"].to_numpy(),
            "team": frame["team"].to_numpy(),
            "um": um,
            "ug": ug,
            "ua": ua,
        })
    elif "opponent" in frame.columns:
        key_cols = ["team", "opponent"]
        tmp = pd.DataFrame({
            "team": frame["team"].to_numpy(),
            "opponent": frame["opponent"].to_numpy(),
            "um": um,
            "ug": ug,
            "ua": ua,
        })
    else:
        key_cols = ["team"]
        tmp = pd.DataFrame({
            "team": frame["team"].to_numpy(),
            "um": um,
            "ug": ug,
            "ua": ua,
        })

    grp = tmp.groupby(key_cols, dropna=False)
    sum_m = grp["um"].transform("sum").to_numpy(dtype=float)
    sum_g = grp["ug"].transform("sum").to_numpy(dtype=float)
    sum_a = grp["ua"].transform("sum").to_numpy(dtype=float)

    ptg = pd.to_numeric(frame["pred_team_goals"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(ptg) & (ptg > 0.1) & (sum_m >= float(min_team_minutes))

    mult_g = np.ones(n, dtype=float)
    mult_a = np.ones(n, dtype=float)
    if valid.any():
        cov = np.clip(sum_m[valid] / 990.0, min_cov, max_cov)
        raw_rate_g = sum_g[valid] / cov
        raw_rate_a = sum_a[valid] / cov
        target_g = float(goal_factor) * ptg[valid]
        target_a = float(assist_factor) * ptg[valid]
        ratio_g = np.clip(target_g / np.maximum(raw_rate_g, 0.25), min_ratio, max_ratio)
        ratio_a = np.clip(target_a / np.maximum(raw_rate_a, 0.25), min_ratio, max_ratio)
        mult_g[valid] = ratio_g ** float(gamma)
        mult_a[valid] = ratio_a ** float(gamma)

    return g * mult_g, a * mult_a, mult_g, mult_a


def load_latest_odds_snapshot(
    gameweek: int,
    season: str,
    data_dir: str | Path = "data",
) -> pd.DataFrame:
    """Return the latest saved ``data/odds/gw{N}_*.csv`` snapshot matching ``season``."""
    odds_dir = Path(data_dir) / "odds"
    if not odds_dir.exists():
        return pd.DataFrame()
    for path in sorted(odds_dir.glob(f"gw{int(gameweek)}_*.csv"), reverse=True):
        try:
            df = pd.read_csv(path)
            if not df.empty and ("season" not in df.columns or df["season"].astype(str).eq(str(season)).any()):
                return df[df["season"].astype(str).eq(str(season))].reset_index(drop=True) if "season" in df.columns else df
        except Exception:
            continue
    return pd.DataFrame()


def parse_atgs_event_payload(payload: dict, season: str = "2026/2027") -> pd.DataFrame:
    """Parse one The Odds API event ``player_goal_scorer_anytime`` JSON payload.

    Aggregates per-player decimal prices across returned UK bookmakers (storing
    both the consensus median price and ``betfair_ex_uk`` back price when
    present). Returns one row per raw player name listed on the event.
    """
    if not isinstance(payload, dict):
        return pd.DataFrame()
    home = normalize_odds_team(payload.get("home_team", ""))
    away = normalize_odds_team(payload.get("away_team", ""))
    if not home or not away:
        return pd.DataFrame()

    by_player: dict[str, list[float]] = {}
    bf_back: dict[str, float] = {}
    for bm in payload.get("bookmakers") or []:
        bk = str(bm.get("key", ""))
        for mk in bm.get("markets") or []:
            if mk.get("key") != "player_goal_scorer_anytime":
                continue
            for o in mk.get("outcomes") or []:
                raw_name = str(o.get("description") or o.get("name") or "").strip()
                try:
                    price = float(o.get("price", 0.0))
                except (TypeError, ValueError):
                    continue
                if not raw_name or not np.isfinite(price) or price <= 1.0:
                    continue
                by_player.setdefault(raw_name, []).append(price)
                if bk == "betfair_ex_uk":
                    bf_back[raw_name] = price

    rows = []
    for raw_name, prices in by_player.items():
        med = float(np.median(prices))
        rows.append({
            "season": str(season),
            "home_norm": home,
            "away_norm": away,
            "odds_date": payload.get("commence_time"),
            "raw_player_name": raw_name,
            "n_books": int(len(prices)),
            "med_odds": med,
            "bf_back_odds": float(bf_back[raw_name]) if raw_name in bf_back else np.nan,
            "q_raw": 1.0 / med,
        })
    return pd.DataFrame(rows)


def fetch_live_atgs_odds(
    fixtures: pd.DataFrame | None = None,
    gameweek: int | None = None,
    season: str = "2026/2027",
    data_dir: str | Path = "data",
    api_key: str | None = None,
    snapshot: bool = True,
    regions: str = "uk",
    max_events: int = 10,
    verbose: bool = True,
) -> pd.DataFrame:
    """Fetch upcoming EPL Anytime Goalscorer (ATGS) odds via The Odds API.

    Uses the free ``/v4/sports/soccer_epl/events`` endpoint (0 credits) to
    locate target-GW event IDs, then fetches ``player_goal_scorer_anytime`` on
    ``regions='uk'`` (1 credit per fixture, <=10 credits/GW). Snapshots to
    ``data/odds/atgs_gw{N}_{timestamp}.csv``.
    """
    import requests

    key = api_key or _read_env_key("THE_ODDS_API_KEY", data_dir=data_dir)
    if not key:
        if verbose:
            print("  Live ATGS odds: THE_ODDS_API_KEY not set — skipping")
        return pd.DataFrame()

    try:
        ev_resp = requests.get(
            "https://api.the-odds-api.com/v4/sports/soccer_epl/events",
            params={"apiKey": key},
            timeout=20,
        )
        ev_resp.raise_for_status()
        events = ev_resp.json() or []
    except Exception as exc:
        if verbose:
            print(f"  WARNING: The Odds API events list failed ({type(exc).__name__}: {exc})")
        return pd.DataFrame()

    target_pairs: set[tuple[str, str]] = set()
    if fixtures is not None and len(fixtures):
        target_pairs = {
            (normalize_odds_team(r["home_team"]), normalize_odds_team(r["away_team"]))
            for _, r in fixtures.iterrows()
            if pd.notna(r.get("home_team")) and pd.notna(r.get("away_team"))
        }

    selected = []
    for ev in events:
        pair = (normalize_odds_team(ev.get("home_team", "")), normalize_odds_team(ev.get("away_team", "")))
        if target_pairs:
            if pair in target_pairs:
                selected.append(ev)
        else:
            selected.append(ev)
    selected = selected[: int(max_events)]

    frames = []
    rem = "?"
    for ev in selected:
        eid = ev.get("id")
        if not eid:
            continue
        try:
            resp = requests.get(
                f"https://api.the-odds-api.com/v4/sports/soccer_epl/events/{eid}/odds",
                params={
                    "apiKey": key,
                    "regions": regions,
                    "markets": "player_goal_scorer_anytime",
                    "oddsFormat": "decimal",
                },
                timeout=20,
            )
            resp.raise_for_status()
            rem = resp.headers.get("x-requests-remaining", rem)
            parsed = parse_atgs_event_payload(resp.json(), season=season)
            if not parsed.empty:
                frames.append(parsed)
        except Exception as exc:
            if verbose:
                print(
                    f"  WARNING: ATGS fetch failed for {ev.get('home_team')} vs "
                    f"{ev.get('away_team')} ({type(exc).__name__}: {exc})"
                )

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if verbose:
        n_fx = int(out[["home_norm", "away_norm"]].drop_duplicates().shape[0]) if not out.empty else 0
        print(
            f"  Live ATGS odds (The Odds API, regions={regions}): "
            f"{len(out)} player lines across {n_fx}/{len(selected)} fixtures (remaining quota: {rem})"
        )

    if snapshot and not out.empty and gameweek is not None:
        out_dir = Path(data_dir) / "odds"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_path = out_dir / f"atgs_gw{int(gameweek)}_{ts}.csv"
        snap = out.copy()
        snap.insert(0, "gameweek", int(gameweek))
        snap.insert(1, "scraped_at", datetime.now().isoformat(timespec="seconds"))
        snap.to_csv(snap_path, index=False)
        if verbose:
            print(f"  ATGS snapshot: {len(snap)} rows -> {snap_path}")
    return out


def load_latest_atgs_snapshot(
    gameweek: int,
    season: str,
    data_dir: str | Path = "data",
) -> pd.DataFrame:
    """Return the latest saved ``data/odds/atgs_gw{N}_*.csv`` snapshot matching ``season``."""
    odds_dir = Path(data_dir) / "odds"
    if not odds_dir.exists():
        return pd.DataFrame()
    for path in sorted(odds_dir.glob(f"atgs_gw{int(gameweek)}_*.csv"), reverse=True):
        try:
            df = pd.read_csv(path)
            if not df.empty and ("season" not in df.columns or df["season"].astype(str).eq(str(season)).any()):
                return df[df["season"].astype(str).eq(str(season))].reset_index(drop=True) if "season" in df.columns else df
        except Exception:
            continue
    return pd.DataFrame()


def attach_atgs_odds(
    frame: pd.DataFrame,
    atgs_df: pd.DataFrame,
    min_books: int = 2,
    verbose: bool = True,
) -> pd.DataFrame:
    """Match player-level ATGS odds onto a prediction frame, scoped per fixture.

    Adds ``mkt_atgs_odds``, ``mkt_atgs_q_raw``, and ``mkt_atgs_books``. Only
    matches names within the two clubs playing each fixture to eliminate
    cross-league collisions.
    """
    from .data_loader import match_within_club
    from .lineups import _fold

    out = frame.copy()
    out["mkt_atgs_odds"] = np.nan
    out["mkt_atgs_q_raw"] = np.nan
    out["mkt_atgs_books"] = 0
    if atgs_df is None or atgs_df.empty or out.empty:
        return out

    # Filter out thin single-book outliers unless Betfair Exchange backs them.
    src = atgs_df.copy()
    n_bk = pd.to_numeric(src.get("n_books", 0), errors="coerce").fillna(0).astype(int)
    has_bf = pd.to_numeric(src.get("bf_back_odds", np.nan), errors="coerce").notna()
    src = src[(n_bk >= int(min_books)) | has_bf].copy()
    if src.empty:
        return out

    t_norm = out["team"].map(normalize_odds_team)
    o_norm = out["opponent"].map(normalize_odds_team)
    is_home = pd.to_numeric(out.get("is_home", 0), errors="coerce").fillna(0).astype(int)
    out_home = np.where(is_home == 1, t_norm, o_norm)
    out_away = np.where(is_home == 1, o_norm, t_norm)

    # Index prediction rows by (home_norm, away_norm)
    fx_to_idx: dict[tuple[str, str], list] = {}
    for idx, h, a in zip(out.index, out_home, out_away):
        fx_to_idx.setdefault((str(h), str(a)), []).append(idx)

    total_matched = 0
    for (h, a), grp in src.groupby(["home_norm", "away_norm"], dropna=False):
        idxs = fx_to_idx.get((str(h), str(a)))
        if not idxs:
            continue
        sub = out.loc[idxs]
        # Map folded player_name -> list of row indices (usually 1 per fixture)
        pool: dict[str, list] = {}
        for idx, pname in zip(sub.index, sub["player_name"]):
            k = _fold(pname)
            if k:
                pool.setdefault(k, []).append(idx)
        pool_keys = list(pool.keys())
        claimed: set[str] = set()

        # Match highest book-count rows first so richer lines claim canonical names
        grp_sorted = grp.sort_values("n_books", ascending=False)
        for r in grp_sorted.itertuples(index=False):
            key = _fold(r.raw_player_name)
            if not key:
                continue
            hit_key = None
            if key in pool and key not in claimed:
                hit_key = key
            else:
                toks = set(key.split())
                # Bidirectional token subset catches full legal names like
                # 'Francisco Evanilson de Lima Barbosa' <-> 'Evanilson'.
                cands = [
                    pk for pk in pool_keys
                    if pk not in claimed and (set(pk.split()) <= toks or toks <= set(pk.split()))
                ]
                if len(cands) == 1:
                    hit_key = cands[0]
                else:
                    # Unique surname within the two fixture clubs
                    last = key.split()[-1]
                    if len(last) >= 3:
                        s_cands = [pk for pk in pool_keys if pk not in claimed and pk.split()[-1:] == [last]]
                        if len(s_cands) == 1:
                            hit_key = s_cands[0]
                    if hit_key is None:
                        hit_key = match_within_club(key, pool_keys, claimed)
            if hit_key is None:
                continue
            claimed.add(hit_key)
            med = float(r.med_odds)
            if not np.isfinite(med) or med <= 1.0:
                continue
            for idx in pool[hit_key]:
                out.at[idx, "mkt_atgs_odds"] = med
                out.at[idx, "mkt_atgs_q_raw"] = 1.0 / med
                out.at[idx, "mkt_atgs_books"] = int(r.n_books)
                total_matched += 1

    if verbose and total_matched > 0:
        outf = out[out.get("fpl_position", pd.Series("", index=out.index)).astype(str).str.upper() != "GK"]
        starters = outf[pd.to_numeric(outf.get("pred_appear_prob", 0), errors="coerce").fillna(0) >= 0.90]
        st_m = int(starters["mkt_atgs_q_raw"].notna().sum()) if len(starters) else 0
        print(f"  ATGS name match: {total_matched} players matched ({st_m}/{len(starters)} outfield starters)")
    return out


def blend_atgs_goals(
    frame: pd.DataFrame,
    pred_goals: np.ndarray,
    appear_prob: np.ndarray,
    pred_minutes: np.ndarray,
    weight: float = DEFAULT_ATGS_WEIGHT,
    goal_factor: float = DEFAULT_GOAL_PER_TEAM_GOAL,
    min_xi_matched: int = 5,
) -> tuple[np.ndarray, int, int]:
    """Power-devig ATGS odds per club and log-blend with model expected goals.

    Pre-lineup UK ATGS odds are priced conditional on a player starting a full
    match (~78-85'). For each ``(match_id, team)`` fixture side with at least
    ``min_xi_matched`` matched outfield starters:
      1. Solve for a single club power-devigging exponent ``k in [0.6, 5.0]``
         such that the 10 predicted outfield starters' Poisson lambdas
         ``-ln(1 - q_raw ** k)`` (filling unmatched starters from the model)
         sum to ``goal_factor * pred_team_goals``. Power devigging accounts for
         bookmaker favorite-longshot bias (tight vig on #9 strikers, heavy vig
         on 20.0-odds defenders) and matches Betfair Exchange back/lay midpoints.
      2. Scale every matched outfield player's starter-equivalent ATGS lambda
         by ``pred_minutes / ref_mins`` (where ``ref_mins`` is the club XI's
         mean starter minutes, clamped to ``[70, 88]``) so benched players with
         starter-priced ATGS lines scale cleanly to their cameo duration.
      3. Blend in log-space with ``pred_goals``:
         ``exp(w * log(atgs_g) + (1 - w) * log(model_g))``.

    Goalkeepers and clubs below ``min_xi_matched`` retain exact model goals.
    Returns ``(blended_goals, n_players_blended, n_team_sides_blended)``.
    """
    g = np.asarray(pred_goals, dtype=float).copy()
    n = len(g)
    if (
        n == 0
        or weight <= 0.0
        or "mkt_atgs_q_raw" not in frame.columns
        or "pred_team_goals" not in frame.columns
        or "team" not in frame.columns
    ):
        return g, 0, 0

    w = float(np.clip(weight, 0.0, 1.0))
    p_app = np.clip(np.asarray(appear_prob, dtype=float), 0.0, 1.0)
    mins = np.clip(np.asarray(pred_minutes, dtype=float), 0.0, 90.0)
    um = p_app * mins
    q_raw = pd.to_numeric(frame["mkt_atgs_q_raw"], errors="coerce").to_numpy(dtype=float)
    ptg = pd.to_numeric(frame["pred_team_goals"], errors="coerce").to_numpy(dtype=float)
    pos = frame.get("fpl_position", pd.Series("", index=frame.index)).astype("string").str.upper().fillna("").to_numpy()
    is_gk = (pos == "GK")
    if "is_gk" in frame.columns:
        is_gk = is_gk | pd.to_numeric(frame["is_gk"], errors="coerce").fillna(0).eq(1).to_numpy()

    if "match_id" in frame.columns:
        keys = list(zip(frame["match_id"].to_numpy(), frame["team"].to_numpy()))
    elif "opponent" in frame.columns:
        keys = list(zip(frame["team"].to_numpy(), frame["opponent"].to_numpy()))
    else:
        keys = list(frame["team"].to_numpy())

    groups: dict = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)

    n_blended = 0
    n_sides = 0
    for idx_list in groups.values():
        idx = np.asarray(idx_list, dtype=int)
        team_ptg = float(np.nanmean(ptg[idx])) if np.isfinite(ptg[idx]).any() else np.nan
        if not np.isfinite(team_ptg) or team_ptg <= 0.15:
            continue

        out_idx = idx[~is_gk[idx]]
        if len(out_idx) < int(min_xi_matched):
            continue
        xi_idx = out_idx[np.argsort(um[out_idx])[::-1][:10]]
        xi_have = np.isfinite(q_raw[xi_idx]) & (q_raw[xi_idx] > 0.0) & (q_raw[xi_idx] < 1.0)
        if int(xi_have.sum()) < int(min_xi_matched):
            continue

        ref_mins = float(np.clip(np.mean(mins[xi_idx]), 70.0, 88.0))
        q_xi = q_raw[xi_idx[xi_have]]
        xi_miss = xi_idx[~xi_have]
        unm_sum = float(np.sum(np.divide(
            np.maximum(g[xi_miss], 0.0) * ref_mins, np.maximum(mins[xi_miss], 1.0)
        ))) if len(xi_miss) else 0.0
        target = max(float(goal_factor) * team_ptg - unm_sum, 0.20)

        def _obj(k: float) -> float:
            return float(np.sum(-np.log(np.clip(1.0 - q_xi ** k, 1e-6, 1.0)))) - target

        f_lo, f_hi = _obj(0.6), _obj(5.0)
        if f_lo > 0.0 > f_hi:
            k_pow = float(brentq(_obj, 0.6, 5.0, xtol=1e-6))
        elif f_lo <= 0.0:
            k_pow = 0.6
        else:
            k_pow = 5.0

        # Blend every matched outfield player on this club-side (starters & subs)
        m_mask = (~is_gk[idx]) & np.isfinite(q_raw[idx]) & (q_raw[idx] > 0.0) & (q_raw[idx] < 1.0) & (mins[idx] > 0.0)
        if not m_mask.any():
            continue
        m_idx = idx[m_mask]
        lam_start = -np.log(np.clip(1.0 - q_raw[m_idx] ** k_pow, 1e-6, 1.0))
        lam_cond = np.maximum(lam_start * (mins[m_idx] / ref_mins), 1e-4)
        g_mod = np.maximum(g[m_idx], 1e-4)
        g[m_idx] = np.exp(w * np.log(lam_cond) + (1.0 - w) * np.log(g_mod))
        n_blended += len(m_idx)
        n_sides += 1

    return g, n_blended, n_sides
