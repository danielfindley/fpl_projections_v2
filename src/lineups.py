"""Predicted lineups from RotoWire.

The pipeline's weakest moment is a season opener: every feature is three months
stale, so the minutes model cannot tell a nailed starter from a squad player and
hedges on both. A lineup feed supplies exactly the missing fact — who is in the XI —
and slots into the one place the model is guessing, ``p_start`` in
``MinutesModel._blend``.

Used at inference only. Nothing here touches training, so no model needs retuning.
Scrapes are cached to data/lineups/ because RotoWire serves only the current slate:
per-gameweek history cannot be recovered later, and it is what lets us measure the
feed's hit rate and eventually train on it as a feature.
"""
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import match_within_club, normalize_player_name

LINEUPS_URL = "https://www.rotowire.com/soccer/lineups.php"
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# Statuses that mean the player cannot feature at all, whatever the XI says.
UNAVAILABLE = {'OUT', 'SUS'}
# QUES is not applied: over GW1-5 2026/27 every QUES-flagged player appeared, so a
# discount only removed points from players who then played. evaluate_snapshots
# still reports P(appeared | QUES) in case that changes.

def _fold(name) -> str:
    """Normalised name. Letter folding and hyphen splitting now live in
    normalize_player_name, so every FPL/FotMob/RotoWire join shares one rule."""
    return normalize_player_name(name)

_BOX = re.compile(r'lineup__box"(.*?)(?=lineup__box"|\Z)', re.S)
_TEAM_HOME = re.compile(r'lineup__mteam is-home">\s*([^<]+?)\s*<', re.S)
_TEAM_AWAY = re.compile(r'lineup__mteam is-visit">\s*([^<]+?)\s*<', re.S)
_LIST = re.compile(r'<ul class="lineup__list is-(home|visit)">(.*?)</ul>', re.S)
_STATUS = re.compile(r'lineup__status is-(\w+)')
_INJ_SPLIT = re.compile(r'<li class="lineup__title is-middle">Injuries</li>', re.S)
_PLAYER = re.compile(
    r'<li class="lineup__player">\s*'
    r'<div class="lineup__pos[^"]*">([^<]*)</div>\s*'
    r'<a title="([^"]*)" href="/soccer/player/[^"]*?-(\d+)">([^<]*)</a>'
    r'(?:\s*<span class="lineup__inj">([A-Z]+)</span>)?',
    re.S)


def fetch_lineups(url: str = LINEUPS_URL, timeout: int = 25) -> str:
    """Fetch the lineups page. One request per deploy — do not poll."""
    import requests
    resp = requests.get(url, headers={'User-Agent': _UA}, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def parse_lineups(html: str) -> pd.DataFrame:
    """Parse the lineups page into one row per listed player.

    The display name is often abbreviated ('R. Calafiori'), but every row carries
    the full name in the anchor's title attribute and a stable RotoWire id in its
    href, so matching never has to work from initials.

    Returns columns: fixture, team, is_home, confirmed, position_code, player_name,
    display_name, rw_id, status, is_predicted_starter.
    """
    rows = []
    for fi, box in enumerate(_BOX.findall(html)):
        home = _TEAM_HOME.search(box)
        away = _TEAM_AWAY.search(box)
        teams = {'home': home.group(1).strip() if home else None,
                 'visit': away.group(1).strip() if away else None}
        for side, body in _LIST.findall(box):
            status_m = _STATUS.search(body)
            confirmed = bool(status_m and status_m.group(1) == 'confirmed')
            # Everything before the 'Injuries' divider is the XI; after it is the
            # unavailable list, which repeats some XI names with a status.
            parts = _INJ_SPLIT.split(body)
            for is_xi, chunk in ((True, parts[0]),
                                 (False, parts[1] if len(parts) > 1 else '')):
                for pos, full, rw_id, disp, inj in _PLAYER.findall(chunk):
                    rows.append({
                        'fixture': fi,
                        'team': teams[side],
                        'is_home': side == 'home',
                        'confirmed': confirmed,
                        'position_code': pos.strip(),
                        'player_name': full.strip(),
                        'display_name': disp.strip(),
                        'rw_id': int(rw_id),
                        'status': inj.strip() or None,
                        'is_predicted_starter': is_xi,
                    })
    return pd.DataFrame(rows)


def save_lineups(lineups: pd.DataFrame, gameweek: int, season: str,
                 data_dir: str = 'data', verbose: bool = True) -> Path:
    """Persist a scrape. RotoWire only ever serves the current slate, so a snapshot
    not taken now is gone — same constraint as prices."""
    out_dir = Path(data_dir) / 'lineups'
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = out_dir / f'gw{gameweek}_{ts}.csv'
    snap = lineups.copy()
    snap.insert(0, 'season', season)
    snap.insert(1, 'gameweek', gameweek)
    snap.insert(2, 'scraped_at', datetime.now().isoformat(timespec='seconds'))
    snap.to_csv(path, index=False)
    if verbose:
        print(f"  Lineup snapshot: {len(snap)} rows -> {path}")
    return path


def evaluate_snapshots(actuals: pd.DataFrame, data_dir: str = 'data',
                       verbose: bool = True) -> pd.DataFrame:
    """Score past lineup snapshots against what actually happened.

    ``actuals`` is the feature frame: player_name, team, season, gameweek, minutes.
    Only gameweeks that have since been played can be scored, so this quietly
    returns empty until the first one completes.

    Answers the questions the override parameters are currently guessing at:
    how often a predicted starter really starts, how often a benched player does,
    and whether QUES means anything. It also sweeps ``lineup_weight`` so that hedge
    can be set from data rather than picked.
    """
    snap_dir = Path(data_dir) / 'lineups'
    if not snap_dir.exists():
        return pd.DataFrame()

    files = sorted(snap_dir.glob('*.csv'))
    if not files:
        return pd.DataFrame()

    played = actuals[['player_name', 'team', 'season', 'gameweek', 'minutes']].copy()
    played['minutes'] = pd.to_numeric(played['minutes'], errors='coerce').fillna(0)
    # A gameweek is scoreable once we hold real match data for it
    have = played.groupby(['season', 'gameweek']).size()

    rows = []
    for path in files:
        snap = pd.read_csv(path)
        if snap.empty or 'season' not in snap.columns:
            continue
        season, gw = snap['season'].iloc[0], int(snap['gameweek'].iloc[0])
        if (season, gw) not in have.index:
            continue
        truth = played[(played['season'] == season) & (played['gameweek'] == gw)]
        if truth.empty:
            continue
        # Match against the whole squad, not only those who played: a listed
        # player who never came on must count as a miss, not vanish.
        start = int(str(season)[:4])
        squad = played[played['season'].isin([season, f'{start - 1}/{start}'])]
        squad = squad.drop_duplicates('player_name', keep='last')[['player_name', 'team']]
        matched = match_lineups(snap, squad, verbose=False)
        m = matched[matched['matched_name'].notna()]
        actual = truth.groupby('player_name')['minutes'].max()
        for r in m.itertuples():
            mins = actual.get(r.matched_name)
            if mins is None:
                mins = 0.0
            rows.append({
                'season': season, 'gameweek': gw, 'snapshot': path.name,
                'player_name': r.matched_name,
                'predicted_starter': bool(r.is_predicted_starter),
                'status': r.status, 'actual_minutes': float(mins),
                'started': float(mins) >= 60, 'appeared': float(mins) > 0,
            })

    ev = pd.DataFrame(rows)
    if ev.empty:
        if verbose:
            print("  Lineup accuracy: no completed gameweeks to score yet")
        return ev

    if verbose:
        xi = ev[ev['predicted_starter']]
        bench = ev[~ev['predicted_starter']]
        print(f"  Lineup accuracy over {ev['gameweek'].nunique()} gameweek(s), "
              f"{len(ev)} player-rows:")
        if len(xi):
            print(f"    predicted starter -> started {xi['started'].mean():.3f}, "
                  f"appeared {xi['appeared'].mean():.3f}  (p_in currently 1.0)")
            xq = xi[xi['status'] == 'QUES']
            if len(xq):
                print(f"    predicted starter flagged QUES -> started {xq['started'].mean():.3f}, "
                      f"appeared {xq['appeared'].mean():.3f}  (p_in_ques currently 0.65)")
        if len(bench):
            print(f"    injury-list player -> started {bench['started'].mean():.3f}, "
                  f"appeared {bench['appeared'].mean():.3f}")
        q = ev[ev['status'] == 'QUES']
        if len(q):
            print(f"    QUES -> appeared {q['appeared'].mean():.3f}")
    return ev


def match_lineups(lineups: pd.DataFrame, predictions: pd.DataFrame,
                  verbose: bool = True) -> pd.DataFrame:
    """Attach our player_name to each lineup row, matching within club.

    Scoping by club is what makes this safe: disambiguation runs over ~25 squad
    members rather than every player in the league. Cascade is exact normalised
    full name, then a token-subset pass for middle names, mirroring the FPL price
    match.

    An unmatched *starter* is the dangerous case — silently treated as benched it
    would wreck that player's projection — so unmatched names are reported and the
    caller leaves them on the model's own estimate.
    """
    # imported here, not at module scope: pipeline pulls in lineups lazily and a
    # top-level import would close the cycle
    from .pipeline import normalize_team_name

    # Drop fixtures on RotoWire that are not part of the target slate (e.g., a
    # prior gameweek's Monday Night Football still listed as confirmed).
    if 'fixture' in lineups.columns and 'opponent' in predictions.columns:
        target_pairs = {
            frozenset((normalize_team_name(t), normalize_team_name(o)))
            for t, o in zip(predictions['team'], predictions['opponent'])
            if pd.notna(t) and pd.notna(o)
        }
        if target_pairs:
            drop_fixtures = set()
            dropped_labels = []
            for fi, grp in lineups.groupby('fixture'):
                clubs = sorted({normalize_team_name(t) for t in grp['team'].dropna() if str(t).strip()})
                if len(clubs) == 2 and frozenset(clubs) not in target_pairs:
                    drop_fixtures.add(fi)
                    dropped_labels.append(' vs '.join(clubs))
            if drop_fixtures:
                lineups = lineups[~lineups['fixture'].isin(drop_fixtures)].copy()
                if verbose:
                    print(f"  Lineup filter: dropped {len(drop_fixtures)} non-target fixture(s): "
                          + ', '.join(dropped_labels))

    preds = predictions[['player_name', 'team']].copy()
    preds['_key'] = preds['player_name'].map(_fold)
    preds['_team'] = preds['team'].map(normalize_team_name)

    by_team = {}
    for team, grp in preds.groupby('_team'):
        by_team[team] = dict(zip(grp['_key'], grp['player_name']))

    def _match(row):
        team = normalize_team_name(row['team']) if row['team'] else None
        pool = by_team.get(team, {})
        key = _fold(row['player_name'])
        if not key:
            return None
        if key in pool:
            return pool[key]
        tokens = set(key.split())
        if len(tokens) >= 2:
            hits = [v for k, v in pool.items() if tokens <= set(k.split())]
            if len(hits) == 1:
                return hits[0]
            # surname alone, but only when unique within this club. Compared
            # against our surname only: any-token matching paired an OUT
            # 'Conor Bradley' with starter 'Bradley Barcola' and zeroed him.
            last = key.split()[-1]
            hits = [v for k, v in pool.items() if k.split()[-1:] == [last]]
            if len(hits) == 1:
                return hits[0]
        else:
            # mononyms ('Alisson') against our fuller record ('Alisson Becker')
            hits = [v for k, v in pool.items() if key in k.split()]
            if len(hits) == 1:
                return hits[0]
        return None

    out = lineups.copy()
    out['matched_name'] = out.apply(_match, axis=1)
    # Misses are retried with the shared club fallback ('Florentino Luis' vs our
    # 'Florentino', 'Yarmolyuk' vs 'Yarmoliuk'); names already taken are excluded.
    for i in out.index[out['matched_name'].isna()]:
        team = normalize_team_name(out.at[i, 'team']) if out.at[i, 'team'] else None
        pool = by_team.get(team, {})
        claimed = {_fold(n) for n in out.loc[out['team'] == out.at[i, 'team'], 'matched_name'].dropna()}
        key = match_within_club(_fold(out.at[i, 'player_name']), list(pool), claimed)
        if key is not None:
            out.at[i, 'matched_name'] = pool[key]

    if verbose:
        xi = out[out['is_predicted_starter']]
        n = xi['matched_name'].notna().sum()
        print(f"  Lineup match: {n}/{len(xi)} predicted starters ({n / max(len(xi), 1):.1%})")
        missing = xi.loc[xi['matched_name'].isna(), ['team', 'player_name']]
        if len(missing):
            preview = ', '.join(f"{r.player_name} ({r.team})"
                                for r in missing.head(8).itertuples())
            print(f"    unmatched starters (left on model estimate): {preview}"
                  + (' …' if len(missing) > 8 else ''))
    return out


def build_overrides(matched: pd.DataFrame, predictions: pd.DataFrame,
                    p_in: float = 1.0, p_out: float = 0.10,
                    p_in_ques: float = 0.65, p_out_gk: float = 0.03,
                    verbose: bool = True) -> pd.DataFrame:
    """Turn matched lineup rows into per-player overrides aligned to predictions.

    Returns a frame indexed like ``predictions`` with:
      lineup_p_start   P(starts) asserted by the feed, NaN where it says nothing
      lineup_available 0.0 for OUT/SUS, else NaN

    Players the feed does not mention at all keep NaN and fall through to the model,
    since absence from the page is not evidence of being dropped.

    Over GW1-10 2026/27 a predicted starter flagged QUES played 60+ in 59% of
    cases and appeared in 70%, against 84% and 94% unflagged, hence ``p_in_ques``.
    A goalkeeper left out of the XI appeared in 3%, hence ``p_out_gk``.
    """
    from .pipeline import normalize_team_name

    ok = matched[matched['matched_name'].notna()]
    xi = ok[ok['is_predicted_starter']]
    listed = ok[~ok['is_predicted_starter']]

    starters = set(xi['matched_name'])

    # Benching is inferred from absence, so it is only safe when an unmatched starter
    # is genuinely someone we have no row for — not someone we failed to recognise.
    # Those are distinguishable: if nobody in our squad for that club even shares the
    # surname, the name is simply outside our data (a promoted-club player, a new
    # signing) and the rest of the squad can still be benched. If a surname does
    # collide, we might be about to bench the very player who is starting, so that
    # club gets positive overrides only. Getting this wrong turned Bruno Guimaraes
    # into a 39-minute sub in an early version.
    surnames = {}
    for team, grp in predictions.groupby(predictions['team'].map(normalize_team_name)):
        surnames[team] = {tok for name in grp['player_name']
                          for tok in _fold(name).split()}

    all_xi = matched[matched['is_predicted_starter']]
    complete = set()
    for team, grp in all_xi.groupby('team'):
        tn = normalize_team_name(team)
        pool_tokens = surnames.get(tn, set())
        risky = [n for n, mn in zip(grp['player_name'], grp['matched_name'])
                 if pd.isna(mn) and _fold(n).split()[-1:] and _fold(n).split()[-1] in pool_tokens]
        if not risky:
            complete.add(tn)

    doubtful = set(xi.loc[xi['status'] == 'QUES', 'matched_name'])
    keepers = pd.to_numeric(predictions.get('is_gk', pd.Series(0, index=predictions.index)),
                            errors='coerce').fillna(0).eq(1).to_numpy()
    unavailable = set(listed.loc[listed['status'].isin(UNAVAILABLE), 'matched_name'])
    unavailable |= set(xi.loc[xi['status'].isin(UNAVAILABLE), 'matched_name'])

    p_start = np.full(len(predictions), np.nan)
    available = np.full(len(predictions), np.nan)
    teams = predictions['team'].map(normalize_team_name)

    for i, (name, team) in enumerate(zip(predictions['player_name'], teams)):
        if name in unavailable:
            available[i] = 0.0
            p_start[i] = p_out
            continue
        if name in starters:
            p_start[i] = p_in_ques if name in doubtful else p_in
        elif team in complete:
            p_start[i] = p_out_gk if keepers[i] else p_out

    if verbose:
        n_partial = len(set(all_xi['team'].map(normalize_team_name)) - complete)
        print(f"  Lineup overrides: {int(np.sum(p_start >= p_in_ques))} starters "
              f"({int(np.sum(p_start == p_in_ques))} doubtful), "
              f"{int(np.sum((p_start <= p_out) & (available != 0.0)))} benched, "
              f"{int(np.nansum(available == 0.0))} unavailable, "
              f"{int(np.sum(np.isnan(p_start)))} left to the model")
        if n_partial:
            print(f"    {n_partial} club(s) had an incomplete XI match — "
                  f"their non-starters were NOT benched")
    return pd.DataFrame({'lineup_p_start': p_start, 'lineup_available': available},
                        index=predictions.index)
