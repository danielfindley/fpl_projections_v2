"""
Data loading utilities for FotMob data.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from glob import glob
import time


# Column name mapping from FotMob to internal names
COLUMN_MAP = {
    'name': 'player_name',
    'minutes_played': 'minutes',
    'accurate_passes_attempted': 'passes_attempted',
    'expected_goals_(xg)': 'xg',
    'expected_assists_(xa)': 'xa',
    'xg_non-penalty': 'npxg',
    'total_shots': 'shots',
    'chances_created': 'key_passes',
    'round': 'gameweek',
}


def load_player_stats(data_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """Load player stats from FotMob CSV files."""
    data_dir = Path(data_dir)

    # Try canonical path first, fall back to timestamped glob
    player_file = data_dir / 'players' / 'player_stats.csv'
    if not player_file.exists():
        player_files = list((data_dir / 'players').glob('player_stats_*.csv'))
        if not player_files:
            raise FileNotFoundError(f"No player stats files found in {data_dir / 'players'}")
        player_file = sorted(player_files)[-1]

    if verbose:
        print(f"Loading player stats from: {player_file.name}")
    
    df = pd.read_csv(player_file, on_bad_lines='skip')
    
    # Reconstruct total_shots from breakdown when FotMob only provides components
    _has_breakdown = df["total_shots"].isna() & (
        df["shots_on_target"].notna() | df["shots_off_target"].notna()
    )
    df.loc[_has_breakdown, "total_shots"] = (
        df.loc[_has_breakdown, "shots_on_target"].fillna(0)
        + df.loc[_has_breakdown, "shots_off_target"].fillna(0)
        + df.loc[_has_breakdown, "blocked_shots"].fillna(0)
    )

    # Rename columns
    df = df.rename(columns=COLUMN_MAP)

    # Ensure numeric columns
    numeric_cols = ['minutes', 'goals', 'assists', 'xg', 'xa', 'shots', 'key_passes',
                    'tackles', 'interceptions', 'clearances', 'blocks', 'recoveries',
                    'fotmob_rating', 'touches', 'touches_in_opposition_box', 'own_goal']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # Create player_id if not exists
    if 'player_id' not in df.columns:
        df['player_id'] = df['player_name'].astype(str) + '_' + df['team'].astype(str)
    
    # CRITICAL: Remove duplicate rows (same player, same match)
    # This can happen from scraping issues or data appending
    n_before = len(df)
    
    # Normalize strings to handle whitespace/encoding issues
    df['_player_norm'] = df['player_name'].astype(str).str.strip().str.lower()
    df['_team_norm'] = df['team'].astype(str).str.strip().str.lower()
    
    # Deduplicate using normalized columns
    df = df.drop_duplicates(subset=['match_id', '_player_norm', '_team_norm'], keep='first')
    
    # Drop temp columns
    df = df.drop(columns=['_player_norm', '_team_norm'])

    # Penalty goals have a flat 12-BPS value in 2026/27, unlike normal goals
    # whose value depends on position. FotMob exposes the distinction in the
    # shot map rather than the player-stat payload, so attach the count here.
    shotmap_file = data_dir / 'matches' / 'shotmap.csv'
    df['penalty_goals'] = 0
    if shotmap_file.exists() and {'match_id', 'player_id'} <= set(df.columns):
        try:
            shots = pd.read_csv(
                shotmap_file,
                usecols=['match_id', 'player_id', 'event_type', 'situation'],
                on_bad_lines='skip',
            )
            penalty_goals = shots[
                shots['event_type'].astype(str).str.casefold().eq('goal')
                & shots['situation'].astype(str).str.casefold().eq('penalty')
            ].copy()
            if not penalty_goals.empty:
                penalty_goals['match_id'] = pd.to_numeric(
                    penalty_goals['match_id'], errors='coerce')
                penalty_goals['player_id'] = pd.to_numeric(
                    penalty_goals['player_id'], errors='coerce')
                counts = penalty_goals.groupby(
                    ['match_id', 'player_id']).size()
                keys = pd.MultiIndex.from_arrays([
                    pd.to_numeric(df['match_id'], errors='coerce'),
                    pd.to_numeric(df['player_id'], errors='coerce'),
                ])
                df['penalty_goals'] = counts.reindex(keys, fill_value=0).to_numpy()
        except (OSError, ValueError, KeyError):
            # Old/minimal datasets may not carry the full shot-map schema.
            pass
    
    # FotMob leaves xg_non-penalty NaN when a player's only shots were penalties
    # (and when they had no shots). Rebuild it as xG minus shot-map penalty xG,
    # which agrees with FotMob's own npxG on all but 3 of ~32k populated rows.
    pen_xg = np.zeros(len(df))
    if shotmap_file.exists() and {'match_id', 'player_id'} <= set(df.columns):
        try:
            pens = pd.read_csv(shotmap_file, usecols=['match_id', 'player_id', 'xG', 'situation'],
                               on_bad_lines='skip')
            pens = pens[pens['situation'].astype(str).str.casefold().eq('penalty')]
            totals = pens.groupby([pd.to_numeric(pens['match_id'], errors='coerce'),
                                   pd.to_numeric(pens['player_id'], errors='coerce')])['xG'].sum()
            keys = pd.MultiIndex.from_arrays([
                pd.to_numeric(df['match_id'], errors='coerce'),
                pd.to_numeric(df['player_id'], errors='coerce'),
            ])
            pen_xg = totals.reindex(keys, fill_value=0).to_numpy()
        except (OSError, ValueError, KeyError):
            pass
    npxg = pd.to_numeric(df['npxg'], errors='coerce') if 'npxg' in df.columns else pd.Series(np.nan, index=df.index)
    df['npxg'] = npxg.fillna(pd.Series((df['xg'] - pen_xg).clip(lower=0), index=df.index))
    
    n_dupes = n_before - len(df)
    
    if verbose:
        print(f"  Loaded {len(df):,} player-match records")
        if n_dupes > 0:
            print(f"  Removed {n_dupes:,} duplicate rows")
        print(f"  Seasons: {sorted(df['season'].unique())}")
    
    return df


def load_fixtures(data_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """Load fixtures from CSV."""
    data_dir = Path(data_dir)

    # Try canonical path first, fall back to old name
    fixtures_file = data_dir / 'fixtures.csv'
    if not fixtures_file.exists():
        fixtures_file = data_dir / 'all_fixtures_8_seasons.csv'
    if not fixtures_file.exists():
        raise FileNotFoundError(f"Fixtures file not found in {data_dir}")
    
    df = pd.read_csv(fixtures_file)
    df = df.rename(columns=COLUMN_MAP)
    
    # Remove duplicate fixtures (same match_id)
    n_before = len(df)
    df = df.drop_duplicates(subset=['match_id'], keep='first')
    n_dupes = n_before - len(df)
    
    if verbose:
        print(f"Loaded {len(df):,} fixtures")
        if n_dupes > 0:
            print(f"  Removed {n_dupes:,} duplicate fixtures")
    
    return df


def merge_fixtures(player_df: pd.DataFrame, fixtures_df: pd.DataFrame) -> pd.DataFrame:
    """Merge player stats with fixture info to get home/away and opponent."""
    # Create home/away lookup
    home_games = fixtures_df[['match_id', 'home_team', 'away_team']].copy()
    home_games['is_home'] = 1
    home_games = home_games.rename(columns={'home_team': 'team_fixture', 'away_team': 'opponent'})
    
    away_games = fixtures_df[['match_id', 'home_team', 'away_team']].copy()
    away_games['is_home'] = 0
    away_games = away_games.rename(columns={'away_team': 'team_fixture', 'home_team': 'opponent'})
    
    fixture_lookup = pd.concat([home_games, away_games], ignore_index=True)
    
    # Team name mapping to handle variations (FotMob vs FPL vs fixtures)
    TEAM_ALIASES = {
        'bournemouth': 'afc_bournemouth',
        'brighton': 'brighton_&_hove_albion',
        'brighton_and_hove_albion': 'brighton_&_hove_albion',
        'man_city': 'manchester_city',
        'man_utd': 'manchester_united',
        'man_united': 'manchester_united',
        'newcastle': 'newcastle_united',
        'nottm_forest': 'nottingham_forest',
        "nott'm_forest": 'nottingham_forest',
        'spurs': 'tottenham_hotspur',
        'tottenham': 'tottenham_hotspur',
        'wolves': 'wolverhampton_wanderers',
        'west_ham': 'west_ham_united',
        'leicester': 'leicester_city',
        'leeds': 'leeds_united',
        'sheffield_utd': 'sheffield_united',
        'ipswich': 'ipswich_town',
    }
    
    # Normalize team names for matching
    def normalize_team(name):
        if pd.isna(name):
            return ''
        name_lower = str(name).lower().replace(' ', '_').replace("'", "").strip()
        # Apply aliases
        return TEAM_ALIASES.get(name_lower, name_lower)
    
    fixture_lookup['team_norm'] = fixture_lookup['team_fixture'].apply(normalize_team)
    player_df = player_df.copy()
    player_df['team_norm'] = player_df['team'].apply(normalize_team)
    
    # Merge
    merged = player_df.merge(
        fixture_lookup[['match_id', 'team_norm', 'opponent', 'is_home']],
        on=['match_id', 'team_norm'],
        how='left'
    )
    
    merged = merged.drop(columns=['team_norm'])
    merged['is_home'] = merged['is_home'].fillna(0).astype(int)
    merged['opponent'] = merged['opponent'].fillna('Unknown')
    
    return merged


def load_fpl_schedule(data_dir: str = 'data') -> pd.Series:
    """(season, kickoff) -> FPL gameweek, from the archived per-gameweek files."""
    frames = []
    for path in sorted(Path(data_dir, 'fpl_history').glob('*_merged_gw.csv')):
        start = int(path.name[:4])
        gws = pd.read_csv(path, usecols=['GW', 'kickoff_time'])
        gws['season'] = f'{start}/{start + 1}'
        frames.append(gws)
    if not frames:
        return pd.Series(dtype=float)
    gws = pd.concat(frames, ignore_index=True)
    gws['kickoff'] = pd.to_datetime(gws['kickoff_time'], errors='coerce', utc=True)
    return gws.dropna(subset=['kickoff']).groupby(['season', 'kickoff'])['GW'].agg(
        lambda values: values.mode().iloc[0])


def assign_played_gameweek(df: pd.DataFrame, match_dates: pd.DataFrame,
                           schedule: pd.Series = None,
                           tolerance_days: float = 2.5) -> pd.DataFrame:
    """Move rescheduled fixtures to the gameweek they were actually played in.

    FotMob keeps a postponed match under its original round, months before its
    kickoff. FPL scores it in the gameweek whose deadline precedes it, which is
    also the information cutoff a forecast of that match would have had. Left
    alone, the row's features freeze at the original deadline and its FPL stats
    join the wrong gameweek.

    Seasons in ``schedule`` (from ``load_fpl_schedule``) take FPL's own gameweek
    by kickoff time. Other seasons move a match played away from its round's
    main block to the latest round that had started by then.
    """
    dates = match_dates.drop_duplicates('match_id').set_index('match_id')['match_date']
    matches = df[['match_id', 'season', 'gameweek']].drop_duplicates('match_id').copy()
    matches['date'] = pd.to_datetime(matches['match_id'].map(dates), errors='coerce', utc=True)
    matches = matches.dropna(subset=['date', 'gameweek'])
    moved = {}
    known = set(schedule.index.get_level_values(0)) if schedule is not None and len(schedule) else set()
    for name, season in matches.groupby('season'):
        if name in known:
            official = schedule.loc[name].reindex(season['date'])
            moved.update(dict(zip(season['match_id'][official.notna().to_numpy()], official.dropna())))
            continue
        median = season.groupby('gameweek')['date'].transform('median')
        on_time = (season['date'] - median).abs() <= pd.Timedelta(days=tolerance_days)
        starts = season[on_time].groupby('gameweek')['date'].min().sort_values()
        for match_id, date in season.loc[~on_time, ['match_id', 'date']].itertuples(index=False):
            earlier = starts[starts <= date + pd.Timedelta(hours=12)]
            if len(earlier):
                moved[match_id] = earlier.index[-1]
    out = df.copy()
    out['gameweek'] = out['match_id'].map(moved).fillna(out['gameweek'])
    return out


def get_fpl_positions() -> dict:
    """Fetch ambiguity-safe FPL positions keyed by normalized player names.

    FPL web names and surnames are not unique.  Keep a short variant only when
    every player using it has the same position; otherwise callers must match a
    full name.  This prevents shared surnames such as Munoz from assigning
    Daniel Munoz Mejia's DEF position to Victor Munoz (MID).
    """
    import requests
    try:
        bootstrap = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=10).json()
        POS_MAP = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}

        position_sets = {}
        for p in bootstrap['elements']:
            names = [p['web_name'], f"{p['first_name']} {p['second_name']}", p['second_name']]
            pos = POS_MAP.get(p['element_type'], 'MID')
            for name in names:
                key = normalize_player_name(name)
                if key:
                    position_sets.setdefault(key, set()).add(pos)
        return {
            key: next(iter(values))
            for key, values in position_sets.items()
            if len(values) == 1
        }
    except Exception:
        return {}


def map_fpl_position(position_code, player_name: str = None,
                     fpl_positions: dict = None,
                     fallback_to_fotmob: bool = True):
    """Resolve FPL position, optionally refusing a FotMob-role fallback."""
    # Try FPL API first
    if fpl_positions and player_name:
        key = normalize_player_name(player_name)
        if key in fpl_positions:
            return fpl_positions[key]

        # FotMob sometimes omits an FPL middle/compound surname (for example,
        # "Daniel Munoz" vs "Daniel Munoz Mejia"). Match only when all of the
        # player's tokens identify one position across the candidate names.
        tokens = set(key.split())
        if len(tokens) >= 2:
            subset_positions = {
                pos for name, pos in fpl_positions.items()
                if len(name.split()) >= 2 and tokens <= set(name.split())
            }
            if len(subset_positions) == 1:
                return next(iter(subset_positions))

        # A surname-only key is present only when it was position-unambiguous
        # in get_fpl_positions().
        parts = key.split()
        if len(parts) > 1 and parts[-1] in fpl_positions:
            return fpl_positions[parts[-1]]
    
    if not fallback_to_fotmob:
        return pd.NA

    # Fall back to FotMob position code for non-DefCon legacy consumers only.
    try:
        code = int(position_code)
        return {0: 'GK', 1: 'DEF', 2: 'MID', 3: 'FWD'}.get(code, 'MID')
    except (TypeError, ValueError):
        return 'MID'


def get_fpl_availability() -> dict:
    """Fetch player availability from FPL API.
    
    Returns dict: player_name (lowercase) -> {
        'chance_of_playing': 0-100 or None,
        'status': 'a' (available), 'i' (injured), 'd' (doubtful), 's' (suspended), 'u' (unavailable)
        'news': injury/suspension description
    }
    """
    import requests
    try:
        bootstrap = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=10).json()
        
        availability = {}
        teams = {t['id']: t['name'] for t in bootstrap['teams']}
        for p in bootstrap['elements']:
            names = [
                p['web_name'].lower(),
                f"{p['first_name']} {p['second_name']}".lower(),
                p['second_name'].lower()
            ]
            
            info = {
                'chance_of_playing': p.get('chance_of_playing_next_round'),
                'status': p.get('status', 'a'),  # a=available, i=injured, d=doubtful, s=suspended
                'news': p.get('news', ''),
                'fpl_id': p['id'],
                'team': teams.get(p['team']),
            }
            
            for name in names:
                availability[name] = info
        
        return availability
    except Exception as e:
        print(f"Warning: Could not fetch FPL availability: {e}")
        return {}


# NFD decomposition strips combining accents (é, ã, ü) but not letters that are their
# own codepoint and never decompose. FotMob writes these plainly while FPL keeps the
# native spelling, so without folding, Kadioglu never matches Kadıoğlu and Petrovic
# never matches Petrović — and the squad override then drops the player as departed.
# Đ/đ transliterates to "dj" rather than "d" (Đorđe -> Djordje).
_LETTER_FOLD = str.maketrans({
    'ø': 'o', 'æ': 'ae', 'å': 'a', 'ß': 'ss', 'đ': 'dj', 'ð': 'd',
    'ł': 'l', 'þ': 'th', 'ħ': 'h', 'ı': 'i', 'œ': 'oe', 'ŋ': 'n',
})


def normalize_player_name(name) -> str:
    """Lowercase, accent-stripped, letter-folded player name for FPL<->FotMob matching.

    Hyphens become spaces so a compound surname tokenises: FPL stores Solanke as
    'Dominic Solanke-Mitchell', and without this 'solanke' is not a token of
    'solanke-mitchell', so the token-subset pass finds nothing.
    """
    import unicodedata
    if pd.isna(name):
        return ''
    stripped = ''.join(
        c for c in unicodedata.normalize('NFD', str(name))
        if unicodedata.category(c) != 'Mn'
    )
    stripped = stripped.lower().translate(_LETTER_FOLD)
    return ' '.join(stripped.replace('-', ' ').split())


def match_within_club(name, roster, claimed=frozenset()):
    """Resolve a player the league-wide name matches missed, within his own club.

    FotMob and FPL often name one player differently ('Joshua King' vs 'Josh
    King', 'Edward Nketiah' vs 'Eddie Nketiah', 'Jaden Philogene-Bidace' vs
    'Jaden Philogene'). League-wide a surname like King is ambiguous; within one
    squad it rarely is. ``roster`` holds the club's normalized FPL full names and
    ``claimed`` those already matched to someone else. Returns the FPL full name
    only when exactly one unclaimed squad member fits.
    """
    toks = normalize_player_name(name).split()
    pool = [f for f in roster if f not in claimed]
    # FPL's name inside ours: 'Juan Riquelme Angulo' -> 'Juan Angulo'
    hits = [f for f in pool if set(f.split()) <= set(toks)]
    if len(hits) != 1 and len(toks) >= 2:
        surnames = set(toks[1:])
        hits = [f for f in pool if surnames & set(f.split()[1:])]
    if len(hits) != 1 and len(toks) >= 2:
        # transliteration: 'Timur Tuterov' vs FPL's 'Tymur Tutierov'
        from difflib import SequenceMatcher
        hits = [f for f in pool if any(SequenceMatcher(None, toks[-1], s).ratio() >= 0.85
                                       for s in f.split()[1:])]
    return hits[0] if len(hits) == 1 else None


def fetch_fpl_ownership(season: str, gameweeks, data_dir: str = 'data',
                        verbose: bool = True) -> pd.DataFrame:
    """Per-gameweek FPL ownership counts (``selected``) for the current season.

    Only element-summary histories carry them, one request per player, so they
    are cached to data/fpl_ownership.csv and refetched only when a requested
    gameweek is missing. Like prices, the API drops this history at rollover.
    """
    import requests
    from concurrent.futures import ThreadPoolExecutor

    path = Path(data_dir) / 'fpl_ownership.csv'
    cached = pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=['season', 'gameweek', 'fpl_id', 'selected'])
    have = set(cached.loc[cached['season'] == season, 'gameweek'])
    if set(gameweeks) <= have:
        return cached[cached['season'] == season]

    api = 'https://fantasy.premierleague.com/api/'
    ids = [e['id'] for e in requests.get(api + 'bootstrap-static/', timeout=20).json()['elements']]

    def history(i):
        for _ in range(3):
            try:
                return [(season, h['round'], i, h['selected'])
                        for h in requests.get(api + f'element-summary/{i}/', timeout=20).json()['history']]
            except Exception:
                pass
        raise RuntimeError(f'ownership history unavailable for element {i}')

    with ThreadPoolExecutor(8) as pool:
        rows = [r for rs in pool.map(history, ids) for r in rs]
    fresh = pd.DataFrame(rows, columns=['season', 'gameweek', 'fpl_id', 'selected'])
    out = pd.concat([cached[cached['season'] != season], fresh], ignore_index=True)
    out.to_csv(path, index=False)
    if verbose:
        print(f"  FPL ownership: {len(fresh):,} player-gameweeks cached -> {path}")
    return fresh


def get_fpl_current_squads() -> dict:
    """Fetch current FPL squads from bootstrap-static.

    Returns two dicts (full_names, variants): normalized name -> FPL team name.
    full_names uses only 'first second' full names; variants adds web_name and
    second_name. Names that map to more than one team are dropped from both.
    """
    import requests
    bootstrap = requests.get(
        "https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15
    ).json()
    teams_map = {t['id']: t['name'] for t in bootstrap['teams']}

    full_names = {}
    variants = {}
    for p in bootstrap['elements']:
        team = teams_map.get(p['team'], '')
        full = normalize_player_name(f"{p['first_name']} {p['second_name']}")
        if full:
            full_names.setdefault(full, set()).add(team)
        for name in (full, normalize_player_name(p['web_name']),
                     normalize_player_name(p['second_name'])):
            if name:
                variants.setdefault(name, set()).add(team)

    full_names = {k: next(iter(v)) for k, v in full_names.items() if len(v) == 1}
    variants = {k: next(iter(v)) for k, v in variants.items() if len(v) == 1}
    return full_names, variants


def fetch_fpl_actual_points(gameweeks: list = None, cache_dir: str = None,
                            verbose: bool = True) -> pd.DataFrame:
    """Fetch actual FPL points from the FPL API for all completed gameweeks.

    Uses the event/{gw}/live/ endpoint for each gameweek and bootstrap-static
    for player/team metadata.

    Args:
        gameweeks: Specific GWs to fetch. If None, fetches all completed GWs.
        cache_dir: If provided, caches results as CSV to avoid re-fetching.
        verbose: Print progress.

    Returns:
        DataFrame with columns: fpl_id, player_name, web_name, team, gameweek,
        actual_total_points, minutes, goals_scored, assists, bonus, bps,
        clean_sheets, yellow_cards, red_cards, saves, goals_conceded
    """
    import requests

    cache_path = Path(cache_dir) / 'fpl_actual_points.csv' if cache_dir else None
    cached_df = None
    if cache_path and cache_path.exists():
        cached_df = pd.read_csv(cache_path)
        if 'season' not in cached_df.columns:
            cached_df['season'] = '2025/2026'

    # Fetch bootstrap for player/team metadata
    try:
        bootstrap = requests.get(
            "https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15
        ).json()
    except Exception:
        if cached_df is not None and len(cached_df):
            if verbose:
                print("FPL API unavailable; using cached actual points and positions")
            return cached_df
        raise

    teams_map = {t['id']: t['name'] for t in bootstrap['teams']}

    # Current FPL season label from GW1 deadline (the API rolls over in summer,
    # so gameweek numbers alone are ambiguous across seasons)
    try:
        deadline = bootstrap['events'][0]['deadline_time']
        y, m = int(deadline[:4]), int(deadline[5:7])
        start_year = y if m >= 6 else y - 1
    except Exception:
        start_year = pd.Timestamp.now().year
    api_season = f"{start_year}/{start_year + 1}"

    # Build player lookup
    player_lookup = {}
    for p in bootstrap['elements']:
        player_lookup[p['id']] = {
            'full_name': f"{p['first_name']} {p['second_name']}",
            'web_name': p['web_name'],
            'team': teams_map.get(p['team'], ''),
            'team_id': p['team'],
            'position': {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}.get(p['element_type'], 'MID'),
        }

    # Determine which GWs to fetch
    # The event flag waits for FPL's data check, often days after the last
    # match, and each fixture's `finished` waits for confirmed bonus, which can
    # lag the last match by hours. Grade a GW once every fixture is
    # `finished_provisional`, but keep re-fetching it until the event is final
    # so confirmed bonus and late stat corrections replace the provisional rows.
    provisional_gws = set()
    if gameweeks is None:
        gameweeks = [ev['id'] for ev in bootstrap['events'] if ev.get('finished')]
        current = next((ev['id'] for ev in bootstrap['events']
                        if ev.get('is_current') and not ev.get('finished')), None)
        if current is not None:
            try:
                fx = requests.get(
                    f"https://fantasy.premierleague.com/api/fixtures/?event={current}",
                    timeout=15).json()
                if fx and all(f.get('finished_provisional') for f in fx):
                    gameweeks.append(current)
                    provisional_gws.add(current)
            except Exception:
                pass

    if verbose and gameweeks:
        print(f"Fetching actual FPL points for GW {min(gameweeks)}-{max(gameweeks)} ({len(gameweeks)} GWs)...")
    elif verbose:
        print(f"No finished gameweeks in FPL API for {api_season} — using cache only")

    # Check cache for already-fetched GWs (cache is per-season; GW numbers repeat)
    cached_gws = set()
    if cached_df is not None:
        current_cache = cached_df[cached_df['season'] == api_season]
        # A pre-migration cache has no BPS. Re-fetch those current-season GWs
        # rather than silently treating the incomplete rows as authoritative.
        if 'bps' in current_cache.columns:
            complete = current_cache['bps'].notna()
            if 'provisional' in current_cache.columns:
                complete &= current_cache['provisional'].fillna(False).astype(bool) == False
            cached_gws = set(current_cache.loc[complete, 'gameweek'].unique())
        if verbose:
            print(f"  Cache has {len(cached_gws)} complete BPS GWs already for {api_season}")

    gws_to_fetch = [gw for gw in gameweeks if gw not in cached_gws]

    rows = []
    for gw in gws_to_fetch:
        try:
            live = requests.get(
                f"https://fantasy.premierleague.com/api/event/{gw}/live/", timeout=15
            ).json()
            for el in live['elements']:
                pid = el['id']
                stats = el['stats']
                pinfo = player_lookup.get(pid, {})
                rows.append({
                    'fpl_id': pid,
                    'player_name': pinfo.get('full_name', ''),
                    'web_name': pinfo.get('web_name', ''),
                    'team': pinfo.get('team', ''),
                    'fpl_position': pinfo.get('position', 'MID'),
                    'season': api_season,
                    'gameweek': gw,
                    'actual_total_points': stats.get('total_points', 0),
                    'minutes': stats.get('minutes', 0),
                    'goals_scored': stats.get('goals_scored', 0),
                    'assists': stats.get('assists', 0),
                    'bonus': stats.get('bonus', 0),
                    'bps': stats.get('bps'),
                    'clean_sheets': stats.get('clean_sheets', 0),
                    'yellow_cards': stats.get('yellow_cards', 0),
                    'red_cards': stats.get('red_cards', 0),
                    'saves': stats.get('saves', 0),
                    'goals_conceded': stats.get('goals_conceded', 0),
                    'provisional': gw in provisional_gws,
                })
            if verbose:
                print(f"  GW{gw}: {sum(1 for el in live['elements'] if el['stats']['minutes'] > 0)} players played")
            time.sleep(0.3)  # Rate limit
        except Exception as e:
            if verbose:
                print(f"  GW{gw}: FAILED ({e})")

    new_df = pd.DataFrame(rows)

    # Merge with cache
    if cached_df is not None and len(cached_df) > 0:
        result = pd.concat([cached_df, new_df], ignore_index=True)
    else:
        result = new_df

    # Re-fetched rows replace incomplete cache entries instead of duplicating
    # a player-gameweek in the cache.
    dedupe_keys = [c for c in ('season', 'gameweek', 'fpl_id') if c in result.columns]
    if len(dedupe_keys) == 3:
        result = result.drop_duplicates(dedupe_keys, keep='last')

    # Save cache
    if cache_path and len(result) > 0:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(cache_path, index=False)
        if verbose:
            print(f"  Cached to {cache_path}")

    if verbose:
        print(f"  Total: {len(result):,} player-gameweek records")

    return result


# FPL team name -> normalized name (matching FotMob conventions after lowercasing)
_FPL_TEAM_NORMALIZE = {
    'arsenal': 'arsenal',
    'aston villa': 'aston villa',
    'bournemouth': 'afc bournemouth',
    'brentford': 'brentford',
    'brighton': 'brighton',
    'brighton & hove albion': 'brighton',
    'brighton and hove albion': 'brighton',
    'chelsea': 'chelsea',
    'crystal palace': 'crystal palace',
    'everton': 'everton',
    'fulham': 'fulham',
    'ipswich': 'ipswich town',
    'leicester': 'leicester city',
    'liverpool': 'liverpool',
    'man city': 'manchester city',
    'man utd': 'manchester united',
    'newcastle': 'newcastle united',
    "nott'm forest": 'nottingham forest',
    'southampton': 'southampton',
    'spurs': 'tottenham hotspur',
    'west ham': 'west ham united',
    'wolves': 'wolverhampton wanderers',
    # Historical
    'burnley': 'burnley',
    'luton': 'luton town',
    'sheffield utd': 'sheffield united',
    'leeds': 'leeds united',
    'sunderland': 'sunderland',
    'norwich': 'norwich city',
    'west brom': 'west bromwich albion',
}


def load_fpl_history(data_dir: str = 'data') -> pd.DataFrame:
    """Per-gameweek FPL assists and yellow cards for seasons before the API cache.

    The FPL API drops per-gameweek history at season rollover, so earlier
    seasons come from the vaastav/Fantasy-Premier-League archive, saved as
    data/fpl_history/{YYYY-YY}_merged_gw.csv and {YYYY-YY}_players_raw.csv.
    Only assists and yellow cards are taken: bonus, BPS, reds and positions
    stay API-only. Names are built as in fetch_fpl_actual_points so both
    sources go through the same join.
    """
    frames = []
    for gw_path in sorted(Path(data_dir, 'fpl_history').glob('*_merged_gw.csv')):
        label = gw_path.name.split('_')[0]
        start = int(label[:4])
        players = pd.read_csv(gw_path.with_name(f'{label}_players_raw.csv'),
                              usecols=['id', 'first_name', 'second_name', 'web_name'])
        gws = pd.read_csv(gw_path, usecols=['element', 'team', 'GW', 'assists', 'yellow_cards'])
        # A double gameweek has one archive row per fixture; the API reports totals.
        gws = gws.groupby(['element', 'GW'], as_index=False).agg(
            team=('team', 'last'), assists=('assists', 'sum'),
            yellow_cards=('yellow_cards', 'sum'))
        gws = gws.merge(players, left_on='element', right_on='id', how='left', validate='many_to_one')
        frames.append(pd.DataFrame({
            'fpl_id': gws['element'],
            'player_name': gws['first_name'] + ' ' + gws['second_name'],
            'web_name': gws['web_name'],
            'team': gws['team'],
            'season': f'{start}/{start + 1}',
            'gameweek': gws['GW'],
            'assists': gws['assists'],
            'yellow_cards': gws['yellow_cards'],
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def merge_fpl_card_data(df: pd.DataFrame, data_dir: str = 'data',
                        verbose: bool = True) -> pd.DataFrame:
    """Merge yellow/red card data from FPL API into the main DataFrame.

    Fetches actual FPL points (which include yellow_cards, red_cards per
    player per gameweek) and merges into the FotMob training data by
    matching on player name + team + gameweek.

    Args:
        df: Main DataFrame with FotMob player-match data (must have
            player_name, team, gameweek columns).
        data_dir: Path to data directory (for caching FPL responses).
        verbose: Print progress.

    Returns:
        DataFrame with yellow_cards and red_cards columns added where matched.
    """
    def _norm_name(name):
        return normalize_player_name(name)

    def _norm_team(name):
        if pd.isna(name):
            return ''
        n = str(name).lower().strip()
        return _FPL_TEAM_NORMALIZE.get(n, n)

    try:
        fpl_df = fetch_fpl_actual_points(cache_dir=data_dir, verbose=verbose)
    except Exception as e:
        if verbose:
            print(f"Warning: Could not fetch FPL card data: {e}")
        return df

    if fpl_df is None or len(fpl_df) == 0:
        if verbose:
            print("Warning: No FPL data returned, skipping card merge")
        return df

    # Prepare FPL side: normalize names and teams
    fpl_df = fpl_df.copy()
    if 'season' not in fpl_df.columns:
        fpl_df['season'] = '2025/2026'
    # Archived seasons fill assists and yellows only; the API cache wins
    # wherever it has the season.
    history = load_fpl_history(data_dir)
    if len(history):
        history = history[~history['season'].isin(fpl_df['season'].unique())]
    fpl_df = pd.concat([fpl_df.assign(_backfill=False), history.assign(_backfill=True)],
                       ignore_index=True)
    fpl_df['_name_norm'] = fpl_df['player_name'].apply(_norm_name)
    fpl_df['_team_norm'] = fpl_df['team'].apply(_norm_team)
    fpl_df['gameweek'] = pd.to_numeric(fpl_df['gameweek'], errors='coerce')

    # Also prepare web_name for fallback matching
    if 'web_name' in fpl_df.columns:
        fpl_df['_web_norm'] = fpl_df['web_name'].apply(_norm_name)

    # Prepare main df side
    df = df.copy()
    df['_name_norm'] = df['player_name'].apply(_norm_name)
    df['_team_norm'] = df['team'].apply(_norm_team)

    # Build FPL lookup: (name_norm, team_norm, gameweek) -> dict of FPL stats
    fpl_lookup = {}
    # The API cache files a player under his current club, so matches he played
    # before a mid-season move miss the club-scoped keys. A full name held by one
    # FPL player that gameweek is safe to match without the club.
    any_club = {}
    team_gw_candidates = {}
    position_sets = {}
    for _, row in fpl_df.iterrows():
        entry = {
            'fpl_id': row.get('fpl_id'),
            'assists': row.get('assists', np.nan),
            'yellow_cards': row.get('yellow_cards', 0),
            'red_cards': row.get('red_cards', 0),
            'bonus': row.get('bonus', 0),
            'bps': row.get('bps', np.nan),
            'clean_sheets': row.get('clean_sheets', np.nan),
            'goals_conceded': row.get('goals_conceded', np.nan),
            'actual_total_points': row.get('actual_total_points', 0),
            'fpl_position': row.get('fpl_position', pd.NA),
        }
        key = (row['_name_norm'], row['_team_norm'], row['season'], row['gameweek'])
        fpl_lookup[key] = entry
        if ' ' in row['_name_norm']:
            any_club.setdefault((row['_name_norm'], row['season'], row['gameweek']), {})[row.get('fpl_id')] = entry
        candidate_key = (row['_team_norm'], row['season'], row['gameweek'])
        candidate_names = {
            name for name in (row['_name_norm'], row.get('_web_norm', '')) if name
        }
        team_gw_candidates.setdefault(candidate_key, []).append(
            (row.get('fpl_id'), candidate_names, entry))
        # Archived rows carry no position, so they stay out of the position lookup.
        if row['_name_norm'] and not row['_backfill']:
            position_sets.setdefault(
                (row['_name_norm'], row['season']), set()
            ).add(entry['fpl_position'])
        # Also add web_name as alternate key
        if '_web_norm' in row.index and row['_web_norm']:
            alt_key = (row['_web_norm'], row['_team_norm'], row['season'], row['gameweek'])
            if alt_key not in fpl_lookup:
                fpl_lookup[alt_key] = entry
            if not row['_backfill']:
                position_sets.setdefault(
                    (row['_web_norm'], row['season']), set()
                ).add(entry['fpl_position'])
    fpl_position_lookup = {
        key: next(iter(positions))
        for key, positions in position_sets.items()
        if len(positions) == 1
    }

    def _match_team_candidate(name, team, season, gameweek):
        """Resolve FPL middle/compound-name differences within one club/GW."""
        player_tokens = set(name.split())
        if not player_tokens:
            return None
        candidates = team_gw_candidates.get((team, season, gameweek), [])

        def unique_hit(predicate):
            hits = {}
            for fpl_id, names, entry in candidates:
                if any(predicate(set(candidate.split())) for candidate in names):
                    hits[fpl_id] = entry
            return next(iter(hits.values())) if len(hits) == 1 else None

        if len(player_tokens) >= 2:
            result = unique_hit(
                lambda candidate: len(candidate) >= 2 and (
                    player_tokens <= candidate or candidate <= player_tokens))
            if result is not None:
                return result

        # FPL often carries extra surnames or an initialised web name. A unique
        # surname within the already-scoped club is conservative enough.
        surname = name.split()[-1]
        return unique_hit(lambda candidate: surname in candidate)

    # Detect DGW: count FotMob rows per player per gameweek.
    # FPL reports cards per gameweek, not per match, so in a DGW we can't
    # attribute which match the yellow came from. Exclude DGW rows from
    # card data (NaN) — the model trains on SGW rows only (binary 0/1).
    df['_gw_num'] = pd.to_numeric(df['gameweek'], errors='coerce')
    matches_per_gw = df.groupby(['_name_norm', '_team_norm', 'season', '_gw_num'])['_gw_num'].transform('size')

    # Match rows
    yellows = np.full(len(df), np.nan)
    assists = np.full(len(df), np.nan)
    reds = np.full(len(df), np.nan)
    bonus = np.full(len(df), np.nan)
    bps = np.full(len(df), np.nan)
    fpl_clean_sheets = np.full(len(df), np.nan)
    fpl_goals_conceded = np.full(len(df), np.nan)
    fpl_total_pts = np.full(len(df), np.nan)
    fpl_positions = np.full(len(df), None, dtype=object)
    matched = 0
    dgw_skipped = 0

    for i in range(len(df)):
        row = df.iloc[i]
        gw = row['_gw_num']
        if pd.isna(gw):
            continue
        # Try full name match
        key = (row['_name_norm'], row['_team_norm'], row['season'], gw)
        result = fpl_lookup.get(key)
        # Try last-name-only match
        if result is None:
            parts = row['_name_norm'].split()
            if len(parts) > 1:
                last_key = (parts[-1], row['_team_norm'], row['season'], gw)
                result = fpl_lookup.get(last_key)
        if result is None:
            result = _match_team_candidate(
                row['_name_norm'], row['_team_norm'], row['season'], gw)
        if result is None:
            elsewhere = any_club.get((row['_name_norm'], row['season'], gw), {})
            if len(elsewhere) == 1:
                result = next(iter(elsewhere.values()))
        if result is not None:
            fpl_positions[i] = result['fpl_position']
        else:
            # FPL position is season-level identity metadata. Reuse an
            # ambiguity-safe cached full/web-name match even when that exact GW
            # was not fetched or the player did not appear.
            fpl_positions[i] = fpl_position_lookup.get(
                (row['_name_norm'], row['season']))
        # Skip DGW stats — FPL reports per-gameweek totals, can't attribute per match.
        # Position is identity metadata and remains safe to attach to both fixtures.
        if matches_per_gw.iloc[i] > 1:
            dgw_skipped += 1
            continue
        if result is not None:
            yellows[i] = result['yellow_cards']
            assists[i] = result['assists']
            reds[i] = result['red_cards']
            bonus[i] = result['bonus']
            bps[i] = result['bps']
            fpl_clean_sheets[i] = result['clean_sheets']
            fpl_goals_conceded[i] = result['goals_conceded']
            fpl_total_pts[i] = result['actual_total_points']
            matched += 1

    df['yellow_cards'] = yellows
    df['fpl_assists'] = assists
    df['red_cards'] = reds
    df['bonus'] = bonus
    df['bps'] = bps
    df['fpl_clean_sheets'] = fpl_clean_sheets
    df['fpl_goals_conceded'] = fpl_goals_conceded
    df['fpl_total_points'] = fpl_total_pts
    df['fpl_position'] = pd.Series(fpl_positions, index=df.index, dtype='string')

    # Clean up temp columns
    df = df.drop(columns=['_name_norm', '_team_norm', '_gw_num'], errors='ignore')

    if verbose:
        n_with_data = int(np.sum(~np.isnan(yellows)))
        n_yellows = int(np.nansum(yellows))
        print(f"  FPL card merge: {matched:,} rows matched, "
              f"{n_with_data:,} with card data, {n_yellows} total yellows"
              f"{f', {dgw_skipped:,} DGW rows excluded' if dgw_skipped > 0 else ''}")

    return df
