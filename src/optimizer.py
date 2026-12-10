"""Budget-constrained FPL squad selection.

Picks the 15 that maximise expected points under the £100.0m budget and FPL's squad
rules, solved exactly as a MILP via scipy. The bench is valued by how likely it is to
actually score: a bench slot only pays out when a starter fails to appear, so its
weight comes from the appearance model rather than a hand-set discount.

Prices come from the FPL API, which is the only source for them — nothing in the repo
stores a price. ``snapshot_prices`` appends each fetch to data/fpl_prices.csv because
per-gameweek price history is unrecoverable once a season rolls over.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import milp, LinearConstraint, Bounds

from .data_loader import match_within_club, normalize_player_name

# FPL squad rules
SQUAD_SIZE = 15
BUDGET = 100.0
SQUAD_QUOTA = {'GK': 2, 'DEF': 5, 'MID': 5, 'FWD': 3}
XI_MIN = {'GK': 1, 'DEF': 3, 'MID': 2, 'FWD': 1}
XI_MAX = {'GK': 1, 'DEF': 5, 'MID': 5, 'FWD': 3}
XI_SIZE = 11
MAX_PER_TEAM = 3
POSITIONS = ['GK', 'DEF', 'MID', 'FWD']


def fetch_fpl_prices(verbose: bool = True) -> pd.DataFrame:
    """Current price for every FPL player.

    Returns fpl_id, player_name, web_name, team, position, price (in £m).
    """
    import requests
    bootstrap = requests.get(
        "https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15
    ).json()
    teams = {t['id']: t['name'] for t in bootstrap['teams']}
    pos_map = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}

    rows = [{
        'fpl_id': e['id'],
        'player_name': f"{e['first_name']} {e['second_name']}",
        'web_name': e['web_name'],
        'second_name': e['second_name'],
        'team': teams.get(e['team'], ''),
        'position': pos_map.get(e['element_type'], 'MID'),
        'price': e['now_cost'] / 10.0,
        'status': e['status'],
    } for e in bootstrap['elements']]

    df = pd.DataFrame(rows)
    if verbose:
        print(f"  Fetched prices for {len(df)} FPL players "
              f"(£{df['price'].min():.1f}m–£{df['price'].max():.1f}m)")
    return df


def snapshot_prices(prices: pd.DataFrame, gameweek: int, season: str,
                    data_dir: str = 'data', verbose: bool = True) -> Path:
    """Append this week's prices to data/fpl_prices.csv.

    The FPL API only serves per-gameweek price history for the current season and
    drops it at rollover, keeping just start_cost/end_cost per player per season. So
    a snapshot not taken now cannot be reconstructed later.
    """
    path = Path(data_dir) / 'fpl_prices.csv'
    snap = prices[['fpl_id', 'player_name', 'web_name', 'team', 'position', 'price']].copy()
    snap.insert(0, 'season', season)
    snap.insert(1, 'gameweek', gameweek)

    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, snap], ignore_index=True)
        combined = combined.drop_duplicates(subset=['season', 'gameweek', 'fpl_id'], keep='last')
    else:
        combined = snap

    combined.to_csv(path, index=False)
    if verbose:
        print(f"  Price snapshot: GW{gameweek} {season} -> {path} ({len(combined):,} rows total)")
    return path


def attach_prices(predictions: pd.DataFrame, prices: pd.DataFrame = None,
                  verbose: bool = True) -> pd.DataFrame:
    """Join FPL prices onto predictions by name.

    Same problem the FPL card merge has: FotMob and FPL spell names differently. Uses
    exact full name, then web_name/second_name, then a token-subset match for FPL's
    middle names ('Bruno Fernandes' -> 'Bruno Borges Fernandes'). Only unambiguous
    matches are taken; players left unpriced are dropped by the optimizer and reported.
    """
    if prices is None:
        prices = fetch_fpl_prices(verbose=verbose)

    full, web, second = {}, {}, {}
    for _, r in prices.iterrows():
        rec = (r['price'], r['position'], r['team'], r['status'], r['web_name'])
        full.setdefault(normalize_player_name(r['player_name']), []).append(rec)
        web.setdefault(normalize_player_name(r['web_name']), []).append(rec)
        second.setdefault(normalize_player_name(r['second_name']), []).append(rec)

    def lookup(name):
        key = normalize_player_name(name)
        if not key:
            return None
        for table in (full, web, second):
            if len(table.get(key, [])) == 1:
                return table[key][0]
        tokens = set(key.split())
        if len(tokens) >= 2:
            hits = [v[0] for fk, v in full.items()
                    if tokens <= set(fk.split()) and len(v) == 1]
            if len(hits) == 1:
                return hits[0]
        return None

    out = predictions.copy()
    matched = out['player_name'].apply(lookup)
    if 'team' in out.columns:
        # Misses are retried within the player's club ('Dan Burn' vs FPL's
        # 'Daniel Burn'), excluding FPL names another prediction already took.
        from .pipeline import normalize_team_name
        keys = prices['player_name'].map(normalize_player_name)
        clubs = prices['team'].map(normalize_team_name)
        recs = {k: (r['price'], r['position'], r['team'], r['status'], r['web_name'])
                for k, (_, r) in zip(keys, prices.iterrows())}
        taken = {rec: k for k, rec in recs.items()}
        claimed = {taken[m] for m in matched if m is not None and m in taken}
        for i in out.index[matched.isna()]:
            roster = list(keys[clubs == normalize_team_name(out.at[i, 'team'])])
            full = match_within_club(out.at[i, 'player_name'], roster, claimed)
            if full is not None:
                matched.at[i] = recs[full]
                claimed.add(full)
    out['price'] = [m[0] if m else np.nan for m in matched]
    out['fpl_status'] = [m[3] if m else None for m in matched]
    # FPL's own short name — what the pitch view labels each dot with
    out['web_name'] = [m[4] if m else None for m in matched]

    if verbose:
        n = out['price'].notna().sum()
        print(f"  Price match: {n}/{len(out)} ({n / len(out):.1%})")
        missing = out.loc[out['price'].isna(), 'player_name'].tolist()
        if missing:
            preview = ', '.join(missing[:6]) + (' …' if len(missing) > 6 else '')
            print(f"    unpriced (excluded): {preview}")
    return out


def _bench_weights(p_appear_xi: np.ndarray, n_bench: int = 3) -> np.ndarray:
    """P(at least k starters fail to appear), k = 1..n_bench.

    An outfield bench slot scores only via autosub, which needs a starter to blank.
    The count of blanking starters is Poisson-binomial over the XI, computed exactly
    by convolving the per-player Bernoullis.
    """
    dist = np.array([1.0])
    for p in p_appear_xi:
        blank = 1.0 - p
        nxt = np.zeros(len(dist) + 1)
        nxt[:-1] += dist * p
        nxt[1:] += dist * blank
        dist = nxt
    tail = 1.0 - np.cumsum(dist)          # tail[k-1] = P(blanks > k-1) = P(blanks >= k)
    return np.array([tail[k - 1] if k - 1 < len(tail) else 0.0
                     for k in range(1, n_bench + 1)])


def optimize_squad(predictions: pd.DataFrame, budget: float = BUDGET,
                   points_col: str = 'exp_total_pts', verbose: bool = True,
                   max_iter: int = 25, captain_multiplier: float = 2.0) -> dict:
    """Select the 15 maximising XI points plus probability-weighted bench points.

    Bench weights depend on the XI's appearance probabilities, and the XI depends on
    the weights, so the MILP is solved repeatedly with weights recomputed from the
    previous solution until the squad stops changing (usually 2-3 rounds).

    Returns a dict with the squad frame, the XI, the bench in autosub order, the
    formation, cost, and the bench weights that were used.
    """
    df = predictions.copy()
    df = df[df['price'].notna()]
    df = df[df['fpl_position'].isin(POSITIONS)]
    # Suspended / injured / unavailable can't be picked
    if 'fpl_status' in df.columns:
        df = df[~df['fpl_status'].isin(['s', 'u'])]
    df = df.reset_index(drop=True)

    if 'pred_appear_prob' in df.columns and df['pred_appear_prob'].notna().any():
        p_appear = df['pred_appear_prob'].fillna(0.75).clip(0, 1).values
    else:
        raise ValueError(
            "optimize_squad needs pred_appear_prob — train the pipeline so "
            "MinutesModel fits its AppearClassifier"
        )

    # New runs publish unconditional points explicitly. Legacy archives without
    # that field still need their original appearance discount. Bench activation
    # is a separate event and is weighted below in either case.
    if points_col == 'exp_total_pts' and 'exp_total_pts_uncond' in df:
        ep = df['exp_total_pts_uncond'].to_numpy(dtype=float)
    elif points_col == 'exp_total_pts_uncond':
        ep = df[points_col].to_numpy(dtype=float)
    else:
        ep = df[points_col].to_numpy(dtype=float) * p_appear
    df['exp_pts_uncond'] = ep
    price = df['price'].values.astype(float)
    pos = df['fpl_position'].values
    team = df['team'].values
    n = len(df)

    pos_idx = {p: np.where(pos == p)[0] for p in POSITIONS}
    for p, need in SQUAD_QUOTA.items():
        if len(pos_idx[p]) < need:
            raise ValueError(f"Only {len(pos_idx[p])} priced {p} available, need {need}")

    # Variables: [squad_0..n-1, start_0..n-1, slot_{k,j}] where slot_{k,j} = 1 when the
    # j-th outfield player occupies bench slot k. The slots carry very different
    # weights (~.40 / ~.09 / ~.01), so which seat a benched player takes has to be a
    # decision the solver makes, not something averaged over afterwards — otherwise
    # slot 3 gets valued ~15x too high and the optimiser overpays for a seat that
    # never plays.
    out_idx = np.where(pos != 'GK')[0]
    m = len(out_idx)
    N_BENCH = 3
    # The armband is part of the objective because you always captain someone, so
    # those points are real; leaving it out systematically undervalues premiums.
    # On GW1 2026/27 it is the difference between Haaland being unaffordable at
    # 1x and being both picked and captained at 2x. Set to 1.0 to disable, 3.0
    # for Triple Captain.
    use_captain = captain_multiplier > 1.0
    n_var = 2 * n + N_BENCH * m + (n if use_captain else 0)
    S, X = slice(0, n), slice(n, 2 * n)
    C = slice(2 * n + N_BENCH * m, n_var)

    def slot_pos(k, j):
        return 2 * n + k * m + j

    constraints = []

    def row(squad_coef=None, start_coef=None):
        r = np.zeros(n_var)
        if squad_coef is not None:
            r[S] = squad_coef
        if start_coef is not None:
            r[X] = start_coef
        return r

    constraints.append(LinearConstraint(row(squad_coef=np.ones(n)), SQUAD_SIZE, SQUAD_SIZE))
    constraints.append(LinearConstraint(row(start_coef=np.ones(n)), XI_SIZE, XI_SIZE))
    constraints.append(LinearConstraint(row(squad_coef=price), 0, budget))

    for p in POSITIONS:
        sel = np.zeros(n)
        sel[pos_idx[p]] = 1
        constraints.append(LinearConstraint(row(squad_coef=sel), SQUAD_QUOTA[p], SQUAD_QUOTA[p]))
        constraints.append(LinearConstraint(row(start_coef=sel), XI_MIN[p], XI_MAX[p]))

    for t in pd.unique(team):
        sel = (team == t).astype(float)
        constraints.append(LinearConstraint(row(squad_coef=sel), 0, MAX_PER_TEAM))

    # A starter must be in the squad: start_i - squad_i <= 0
    link = np.zeros((n, n_var))
    link[np.arange(n), np.arange(n)] = -1.0
    link[np.arange(n), n + np.arange(n)] = 1.0
    constraints.append(LinearConstraint(link, -np.inf, 0))

    # Each bench slot is filled by exactly one outfield player.
    for k in range(N_BENCH):
        r = np.zeros(n_var)
        r[slot_pos(k, 0):slot_pos(k, m - 1) + 1] = 1.0
        constraints.append(LinearConstraint(r, 1, 1))

    # An outfield player sits in exactly one slot iff they are squadded but not
    # starting: sum_k slot_{k,j} - squad_j + start_j = 0. With 15 squad / 11 XI and
    # exactly one GK benched, this leaves exactly 3 outfield players to seat.
    seat = np.zeros((m, n_var))
    for j, i in enumerate(out_idx):
        for k in range(N_BENCH):
            seat[j, slot_pos(k, j)] = 1.0
        seat[j, i] = -1.0
        seat[j, n + i] = 1.0
    constraints.append(LinearConstraint(seat, 0, 0))

    if use_captain:
        # Exactly one captain, who must be a starter.
        r = np.zeros(n_var)
        r[C] = 1.0
        constraints.append(LinearConstraint(r, 1, 1))
        cap_link = np.zeros((n, n_var))
        cap_link[np.arange(n), 2 * n + N_BENCH * m + np.arange(n)] = 1.0
        cap_link[np.arange(n), n + np.arange(n)] = -1.0
        constraints.append(LinearConstraint(cap_link, -np.inf, 0))

    integrality = np.ones(n_var)
    bounds = Bounds(np.zeros(n_var), np.ones(n_var))

    # Seed weights: bench value before any XI is known. Deliberately small.
    weights = np.array([0.18, 0.09, 0.04])
    gk_bench_weight = 0.10
    squad_idx = None

    for it in range(max_iter):
        # Starters score in full. A benched GK is worth their points times the chance
        # the first-choice keeper blanks. A benched outfielder is worth their points
        # times the weight of whichever slot the solver seats them in.
        is_gk = (pos == 'GK').astype(float)
        gk_bench_value = ep * is_gk * gk_bench_weight

        c = np.zeros(n_var)
        c[S] = -gk_bench_value                  # GK bench value applies on squad…
        c[X] = -(ep - gk_bench_value)           # …and is upgraded to full when starting
        for k in range(N_BENCH):
            for j, i in enumerate(out_idx):
                c[slot_pos(k, j)] = -ep[i] * weights[k]
        if use_captain:
            # start_i already counts 1x, so the armband adds the extra multiple
            c[C] = -ep * (captain_multiplier - 1.0)

        res = milp(c=c, constraints=constraints, integrality=integrality, bounds=bounds)
        if not res.success:
            raise RuntimeError(f"MILP failed: {res.message}")

        new_squad = np.where(res.x[S] > 0.5)[0]
        new_start = np.where(res.x[X] > 0.5)[0]
        captain_idx = int(np.argmax(res.x[C])) if use_captain else None
        # Bench order straight from the solver's slot assignment
        slot_order = [int(out_idx[j]) for k in range(N_BENCH) for j in range(m)
                      if res.x[slot_pos(k, j)] > 0.5]

        outfield_xi = [i for i in new_start if pos[i] != 'GK']
        weights = _bench_weights(p_appear[outfield_xi], n_bench=3)
        gk_start = [i for i in new_start if pos[i] == 'GK']
        gk_bench_weight = float(1.0 - p_appear[gk_start[0]]) if gk_start else 0.10

        if squad_idx is not None and set(new_squad) == set(squad_idx) and set(new_start) == set(start_idx):
            squad_idx, start_idx = new_squad, new_start
            if verbose:
                print(f"  Converged after {it + 1} iteration(s)")
            break
        squad_idx, start_idx = new_squad, new_start

    squad = df.iloc[squad_idx].copy()
    squad['is_starter'] = squad.index.isin(df.index[start_idx])

    xi = squad[squad['is_starter']].sort_values('exp_pts_uncond', ascending=False)
    bench = squad[~squad['is_starter']].copy()
    # Autosub order: GK first (they only ever replace the GK), then outfield in the
    # slot order the solver chose.
    bench_gk = bench[bench['fpl_position'] == 'GK']
    bench_out = df.loc[slot_order].copy()
    bench_out['is_starter'] = False
    bench = pd.concat([bench_gk, bench_out])

    formation = {p: int((xi['fpl_position'] == p).sum()) for p in POSITIONS}
    formation_str = f"{formation['DEF']}-{formation['MID']}-{formation['FWD']}"

    result = {
        'squad': squad,
        'xi': xi,
        'bench': bench,
        'formation': formation_str,
        'total_cost': float(squad['price'].sum()),
        'budget_left': float(budget - squad['price'].sum()),
        'xi_points': float(xi['exp_pts_uncond'].sum()),
        'captain_bonus': (float(df.iloc[captain_idx]['exp_pts_uncond'])
                          * (captain_multiplier - 1.0)) if captain_idx is not None else 0.0,
        'bench_cost': float(bench['price'].sum()),
        'bench_weights': weights.tolist(),
        'gk_bench_weight': gk_bench_weight,
        'captain': (df.iloc[captain_idx]['player_name'] if captain_idx is not None
                    else (xi.iloc[0]['player_name'] if len(xi) else None)),
        'captain_multiplier': captain_multiplier,
    }

    if verbose:
        _print_squad(result)
    return result


def _print_squad(result: dict):
    xi, bench = result['xi'], result['bench']
    print(f"\n  Formation {result['formation']} | "
          f"cost £{result['total_cost']:.1f}m (£{result['budget_left']:.1f}m left) | "
          f"XI E[pts] {result['xi_points']:.1f}")
    print(f"  Captain: {result['captain']}")
    print(f"  {'':2} {'Player':<24}{'Pos':<5}{'Team':<18}{'£':>6}{'E[pts]':>8}{'P(app)':>8}")
    for _, r in xi.iterrows():
        print(f"  {'':2} {r['player_name'][:23]:<24}{r['fpl_position']:<5}{str(r['team'])[:17]:<18}"
              f"{r['price']:>6.1f}{r['exp_pts_uncond']:>8.2f}{r.get('pred_appear_prob', float('nan')):>8.2f}")
    print(f"  bench (£{result['bench_cost']:.1f}m, slot weights "
          f"{[round(w, 3) for w in result['bench_weights']]}, GK {result['gk_bench_weight']:.3f})")
    for i, (_, r) in enumerate(bench.iterrows(), 1):
        print(f"  {i:>2} {r['player_name'][:23]:<24}{r['fpl_position']:<5}{str(r['team'])[:17]:<18}"
              f"{r['price']:>6.1f}{r['exp_pts_uncond']:>8.2f}{r.get('pred_appear_prob', float('nan')):>8.2f}")


# fplbench grades a Free Hit squad built from each model's published CSV. These are
# the multipliers its scoring implies (fitted on GW10 2026/27, where they reproduce
# its 70-point squad): the captain doubles, and the vice, the backup keeper and each
# bench slot pay out only when someone above them blanks.
FPLBENCH_WEIGHTS = dict(cap=2.0, vice=1.0322, gk=0.0194, b1=0.2603, b2=0.0751, b3=0.0165)


POS_TO_TYPE = {'GK': 1, 'DEF': 2, 'MID': 3, 'FWD': 4}
TYPE_TO_POS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}


def solve_free_hit(candidates: pd.DataFrame, budget: float = BUDGET,
                   weights: dict | None = None) -> pd.DataFrame:
    """Solve the fplbench Free Hit MILP offline from a priced candidate table.

    ``candidates`` needs ``fpl_id``, ``price``, ``expected_points``,
    ``element_type`` (1..4, or ``position`` in GK/DEF/MID/FWD), and
    ``team_id`` (or ``team``). Returns the 15-man squad with ``start``,
    ``captain``, ``vice``, and ``bench`` (0 for backup GK, 1-3 for outfield
    autosub order, -1 for starters).
    """
    t = candidates.copy()
    if 'element_type' not in t.columns:
        t['element_type'] = t['position'].astype(str).str.upper().map(POS_TO_TYPE)
    t = t[t['element_type'].isin([1, 2, 3, 4]) & t['price'].notna()].copy()
    if 'team_id' not in t.columns:
        t['team_id'] = pd.factorize(t['team'].astype(str).str.lower().str.strip())[0]
    t['expected_points'] = pd.to_numeric(t['expected_points'], errors='coerce').fillna(0.0)
    t['price'] = pd.to_numeric(t['price'], errors='coerce')

    # Every plausible pick plus the cheapest enablers in each position.
    pool = pd.concat([
        t[t['expected_points'] > 0].nlargest(260, 'expected_points'),
        t.sort_values(['price', 'expected_points'], ascending=[True, False]).groupby('element_type').head(8),
    ])
    t = pool.drop_duplicates('fpl_id').reset_index(drop=True)
    n, p = len(t), t['expected_points'].to_numpy(float)
    typ, gk = t['element_type'].to_numpy(int), t['element_type'].to_numpy(int) == 1
    w = FPLBENCH_WEIGHTS if weights is None else weights

    # Variables: squad X, start S, captain C, vice V, outfield bench slots B1-B3.
    X, S, C, V, B1, B2, B3 = (np.arange(n) + k * n for k in range(7))
    obj = np.zeros(7 * n)
    obj[X[gk]] = w['gk'] * p[gk]                       # a squad keeper who doesn't start
    obj[S] = p
    obj[S[gk]] = p[gk] * (1 - w['gk'])
    obj[C], obj[V] = (w['cap'] - 1) * p, (w['vice'] - 1) * p
    obj[B1], obj[B2], obj[B3] = w['b1'] * p, w['b2'] * p, w['b3'] * p

    A, lo, hi = [], [], []

    def con(idx, coef, low, high):
        r = np.zeros(7 * n)
        r[idx] = coef
        A.append(r), lo.append(low), hi.append(high)

    con(X, 1, SQUAD_SIZE, SQUAD_SIZE)
    con(X, t['price'].to_numpy(float), 0, budget)
    for k, q in ((1, 2), (2, 5), (3, 5), (4, 3)):
        con(X[typ == k], 1, q, q)
    for club in t['team_id'].unique():
        con(X[t['team_id'].to_numpy() == club], 1, 0, MAX_PER_TEAM)
    con(S, 1, XI_SIZE, XI_SIZE)
    for k, (low, high) in ((1, (1, 1)), (2, (3, 5)), (3, (2, 5)), (4, (1, 3))):
        con(S[typ == k], 1, low, high)
    con(C, 1, 1, 1)
    con(V, 1, 1, 1)
    for B in (B1, B2, B3):
        con(B[~gk], 1, 1, 1)
        con(B[gk], 1, 0, 0)
    for i in range(n):
        con([S[i], X[i]], [1, -1], -1, 0)                          # starter is squadded
        con([C[i], V[i], S[i]], [1, 1, -1], -1, 0)                 # captain, vice: distinct starters
        if not gk[i]:
            con([B1[i], B2[i], B3[i], X[i], S[i]], [1, 1, 1, -1, 1], 0, 0)  # benched = squad - start
    res = milp(-obj, constraints=LinearConstraint(np.array(A), lo, hi),
               integrality=np.ones(7 * n), bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError(f"Free Hit MILP failed: {res.message}")
    z = np.round(res.x).astype(int)
    t['start'], t['captain'], t['vice'] = z[S], z[C], z[V]
    t['bench'] = np.where(z[S] == 1, -1, z[B1] + 2 * z[B2] + 3 * z[B3])
    squad = t[z[X] == 1].copy()
    squad['bench'] = squad['bench'].where(~(squad['element_type'].eq(1) & squad['start'].eq(0)), 0)
    return squad.sort_values(['start', 'element_type', 'bench', 'expected_points'],
                             ascending=[False, True, True, False]).reset_index(drop=True)


def score_free_hit(squad: pd.DataFrame, pts_col: str = 'actual_points',
                   mins_col: str = 'actual_minutes',
                   xpts_col: str | None = None) -> dict:
    """Grade a 15-man Free Hit squad under exact FPL autosub + captaincy rules."""
    df = squad.copy()
    if 'element_type' not in df.columns:
        df['element_type'] = df['position'].astype(str).str.upper().map(POS_TO_TYPE)
    df['_mins'] = pd.to_numeric(df[mins_col], errors='coerce').fillna(0.0)
    df['_pts'] = pd.to_numeric(df[pts_col], errors='coerce').fillna(0.0)
    has_xpts = xpts_col is not None and xpts_col in df.columns
    if has_xpts:
        df['_xpts'] = pd.to_numeric(df[xpts_col], errors='coerce').fillna(0.0)

    starters = df[df['start'] == 1]
    bench = df[df['start'] == 0]

    # Active GK: starting GK if played > 0 else bench GK if played > 0.
    start_gk = starters[starters['element_type'] == 1]
    bench_gk = bench[bench['element_type'] == 1]
    active_idx = []
    autosubs = 0
    if len(start_gk) and start_gk.iloc[0]['_mins'] > 0:
        active_idx.append(start_gk.index[0])
    elif len(bench_gk) and bench_gk.iloc[0]['_mins'] > 0:
        active_idx.append(bench_gk.index[0])
        autosubs += 1

    # Outfield starters who played, plus priority-ordered valid autosubs.
    out_starters = starters[starters['element_type'] != 1]
    playing_out = out_starters[out_starters['_mins'] > 0]
    active_idx.extend(playing_out.index.tolist())
    counts = {p: int((playing_out['element_type'] == POS_TO_TYPE[p]).sum())
              for p in ('DEF', 'MID', 'FWD')}
    open_slots = 10 - len(playing_out)

    out_bench = bench[bench['element_type'] != 1].sort_values('bench')
    for idx, r in out_bench.iterrows():
        if open_slots <= 0:
            break
        if r['_mins'] <= 0:
            continue
        pos = TYPE_TO_POS[int(r['element_type'])]
        if counts[pos] >= XI_MAX[pos]:
            continue
        new_counts = {**counts, pos: counts[pos] + 1}
        rem_slots = open_slots - 1
        needed = sum(max(0, XI_MIN[p] - new_counts[p]) for p in ('DEF', 'MID', 'FWD'))
        helps_deficit = counts[pos] < XI_MIN[pos]
        if needed <= rem_slots or helps_deficit:
            active_idx.append(idx)
            counts = new_counts
            open_slots = rem_slots
            autosubs += 1

    active = df.loc[active_idx]
    xi_pts = float(active['_pts'].sum())
    xi_xpts = float(active['_xpts'].sum()) if has_xpts else np.nan

    cap_rows = df[df['captain'] == 1]
    vice_rows = df[df['vice'] == 1]
    cap_row = cap_rows.iloc[0] if len(cap_rows) else None
    vice_row = vice_rows.iloc[0] if len(vice_rows) else None

    cap_bonus, cap_xbonus, cap_used = 0.0, 0.0 if has_xpts else np.nan, 'none'
    if cap_row is not None and cap_row['_mins'] > 0:
        cap_bonus = float(cap_row['_pts'])
        if has_xpts:
            cap_xbonus = float(cap_row['_xpts'])
        cap_used = 'C'
    elif vice_row is not None and vice_row['_mins'] > 0:
        cap_bonus = float(vice_row['_pts'])
        if has_xpts:
            cap_xbonus = float(vice_row['_xpts'])
        cap_used = 'V'

    return {
        'total_points': xi_pts + cap_bonus,
        'xi_points': xi_pts,
        'captain_bonus': cap_bonus,
        'captain_used': cap_used,
        'captain_name': (cap_row.get('web_name', cap_row.get('player_name', ''))
                         if cap_row is not None else ''),
        'captain_exp': float(cap_row['expected_points']) if cap_row is not None else np.nan,
        'total_xpts': (xi_xpts + cap_xbonus) if has_xpts else np.nan,
        'xi_xpts': xi_xpts,
        'captain_xpts': cap_xbonus,
        'autosubs': autosubs,
        'playing_xi': len(active),
        'squad_cost': float(df['price'].sum()),
    }


def pick_free_hit(export: pd.DataFrame, gameweek: int, bootstrap: dict = None,
                  fixtures: list = None, budget: float = BUDGET) -> pd.DataFrame:
    """The Free Hit squad fplbench would pick from our ``fpl_predictions.csv``.

    ``export`` is the frame ``FPLPipeline.export_fpl_predictions`` returns
    (``fpl_id``, ``expected_points`` unconditional). Prices are FPL's ``now_cost``.
    Returns the 15 with ``start``, ``captain``, ``vice`` and ``bench`` (0 for the
    backup keeper, 1-3 for the outfield autosub order), plus team short names and
    an ``fixture`` label such as ``LEE (H)``.
    """
    import requests
    if bootstrap is None:
        bootstrap = requests.get('https://fantasy.premierleague.com/api/bootstrap-static/',
                                 timeout=20).json()
    if fixtures is None:
        fixtures = requests.get(f'https://fantasy.premierleague.com/api/fixtures/?event={gameweek}',
                                timeout=20).json()
    short = {t['id']: t['short_name'] for t in bootstrap['teams']}
    el = pd.DataFrame([{'fpl_id': e['id'], 'price': e['now_cost'] / 10.0,
                        'element_type': e['element_type'], 'team_id': e['team']}
                       for e in bootstrap['elements']])
    t = export[['fpl_id', 'web_name', 'team', 'position', 'expected_points']].merge(el, on='fpl_id')
    t['team_short'] = t['team_id'].map(short)
    labels = {}
    for f in fixtures:
        labels.setdefault(f['team_h'], []).append(f"{short[f['team_a']]} (H)")
        labels.setdefault(f['team_a'], []).append(f"{short[f['team_h']]} (A)")
    t['fixture'] = t['team_id'].map(lambda i: ', '.join(labels.get(i, [])))
    return solve_free_hit(t, budget=budget)
