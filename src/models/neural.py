"""Pure deep-learning backend (``MODEL_BACKEND = 'neural'`` in pipeline.py).

Every component the pipeline calls is a neural network; no XGBoost output is
used anywhere. Each network takes the row's engineered features (quantile
clipped, NaN flags, optional piecewise-linear encoding) plus history sequences,
each encoded by a transformer/GRU, attention-pooled by the static features, and
concatenated with its last token:

* appearances: the player's last 20 raw per-match stat lines;
* calendar: the club's last fixtures for that player, including weeks he did not
  play (minutes 0), so absences are visible;
* squad: up to 30 squad-mates eligible for the same fixture, pre-match state;
* team / opponent: the last 10 team-matches of each side.

Every token is restricted to results known before the row's forecast deadline.

Components (the recipe frozen from the 2025/26 GW29-38 and 2026/27 GW1-10 holdouts):

* minutes: a split P(60+ | appears) classifier plus start/sub minute regressors
  (GRU), with P(60+) averaged with a 3-class grid net (did not play / 1-59 / 60+)
  trained on every eligible fixture, which also gives P(appear);
* events: per-90 Poisson rates on a log(minutes/90) exposure offset plus a
  strictly causal per-position log(team_gf / 1.36) fixture offset on goals and
  assists (using opening pre-match team priors during training and live blended
  ``pred_team_goals`` at inference). Non-penalty goals blend a 35-match mean-pool
  net (0.40), a multi-task PLE net (0.40), and a 15-match recency GRU net (0.20),
  while penalty goals are modeled separately via a causal team penalty-rate and
  6-param within-team taker softmax; assists blend a dedicated 25-match mean-pool
  net (0.50) with the multi-task net (0.50); defcon averages a single-task and a
  multi-task net; fouls and yellow cards come from the multi-task net; baseline
  BPS and saves each have dedicated single-task nets. The defcon Negative
  Binomial ``r`` comes from early-stopped nets scored on their own validation
  slice (the refit nets are in-sample: r 23.8 vs 18.5);
* goals conceded: a no-offset team net, 10 seeds.

``NeuralSystem.models()`` returns objects with the XGBoost models' interfaces,
so predict(), the holdout evaluation, the simulation and the five-week forecast
run unchanged. Training needs a CUDA GPU (~20 minutes on an RTX 4070 SUPER).
"""
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn.functional as F
from torch import nn

from ..features import ManagerFeatureMixin
from ..odds import fit_causal_penalty_model
from .assists import AssistsModel
from .bonus import BaselineBPSModel, BonusModel, normalize_team_name
from .cards import CardsModel, RED_PER_FOUL
from .clean_sheet import CleanSheetModel
from .defcon import DefconModel
from .goals import GoalsModel
from .minutes import ALL_FEATURES as MIN_FEATS, MinutesModel
from .saves import SavesModel
from .sequence import baseline_bps_target


def _device():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "MODEL_BACKEND='neural' needs a CUDA GPU (torch reports none; CPU training "
            "takes hours). Install a CUDA torch build, or set MODEL_BACKEND='xgboost' "
            "in src/pipeline.py to use the XGBoost models deliberately.")
    return torch.device('cuda')


# ---------------------------------------------------------------- inputs
class StaticScaler:
    def __init__(self, cols, ple=0, hi_pct=99.5):
        self.cols, self.ple, self.hi_pct = cols, ple, float(hi_pct)

    def fit(self, frame):
        v = frame.reindex(columns=self.cols).apply(pd.to_numeric, errors='coerce').to_numpy(float)
        self.lo = np.nan_to_num(np.nanpercentile(v, 0.5, axis=0))
        self.hi = np.nan_to_num(np.nanpercentile(v, self.hi_pct, axis=0))
        c = np.clip(v, self.lo, self.hi)
        self.med = np.nan_to_num(np.nanmedian(c, axis=0))
        c = np.where(np.isfinite(c), c, self.med)
        self.mu, self.sd = c.mean(0), c.std(0) + 1e-6
        self.nan_cols = np.flatnonzero(np.isnan(v).mean(0) > 0.01)
        if self.ple:
            q = np.nanquantile(c, np.linspace(0, 1, self.ple + 1), axis=0).T
            self.edges = [np.unique(e) for e in q]
        return self

    def _ple(self, c):
        out = []
        for j, e in enumerate(self.edges):
            if len(e) < 3:
                continue
            lo, hi = e[:-1], e[1:]
            out.append(np.clip((c[:, j:j + 1] - lo) / (hi - lo), 0, 1))
        return np.concatenate(out, 1).astype(np.float32)

    def transform(self, frame):
        v = frame.reindex(columns=self.cols).apply(pd.to_numeric, errors='coerce').to_numpy(float)
        miss = np.isnan(v[:, self.nan_cols]).astype(np.float32)
        c = np.clip(v, self.lo, self.hi)
        c = np.where(np.isfinite(c), c, self.med)
        parts = [((c - self.mu) / self.sd).astype(np.float32), miss]
        if self.ple:
            parts.append(self._ple(c))
        return np.concatenate(parts, 1)


def history(pool, rows, cols, length, key, row_key=None, same=None):
    """Right-aligned (n, length, len(cols)+2) tokens strictly before each row's deadline."""
    row_key = row_key or key
    pool = pool.sort_values([key, 'result_time'], kind='stable')
    base = np.column_stack([pd.to_numeric(pool[c], errors='coerce').fillna(0).to_numpy(np.float32)
                            if c in pool else np.zeros(len(pool), np.float32) for c in cols])
    t = pool['result_time'].to_numpy('datetime64[ns]')
    ids = pool[key].to_numpy()
    edges = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
    spans = {ids[a]: (a, b) for a, b in zip(edges[:-1], edges[1:])}
    psame = pool[same].astype(str).to_numpy() if same else None
    rsame = rows[same].astype(str).to_numpy() if same else None
    dl = rows['forecast_time'].to_numpy('datetime64[ns]')
    tok = np.zeros((len(rows), length, len(cols) + 2), np.float32)
    mask = np.ones((len(rows), length), bool)
    for i, rid in enumerate(rows[row_key].to_numpy()):
        s = spans.get(rid)
        if s is None:
            continue
        lo, hi = s
        end = lo + int(np.searchsorted(t[lo:hi], dl[i], side='left'))
        b = max(lo, end - length)
        k = end - b
        if k == 0:
            continue
        tok[i, -k:, :-2] = base[b:end]
        tok[i, -k:, -2] = np.log1p(np.maximum((dl[i] - t[b:end]) / np.timedelta64(1, 'D'), 0))
        if same:
            tok[i, -k:, -1] = psame[b:end] == rsame[i]
        mask[i, -k:] = False
    return tok, mask


class TokenScaler:
    def fit(self, tok, mask):
        x = tok[~mask]
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        return self

    def transform(self, tok, mask):
        out = np.clip((tok - self.mu) / self.sd, -10, 10)
        return np.where(mask[..., None], 0, out).astype(np.float32)


# ---------------------------------------------------------------- network
class SeqEncoder(nn.Module):
    def __init__(self, n_in, d, length, kind, heads, layers, dropout, pool='last'):
        super().__init__()
        self.kind = kind
        self.pool_mode = pool
        self.embed = nn.Linear(n_in, d)
        self.start = nn.Parameter(torch.zeros(1, 1, d))
        if kind == 'transformer':
            self.pos = nn.Parameter(torch.zeros(1, length + 1, d))
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True,
                                               norm_first=True, activation='gelu')
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            rnn = nn.LSTM if kind == 'lstm' else nn.GRU
            self.enc = rnn(d, d, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0)
        self.pool = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, tok, mask, query):
        b = tok.shape[0]
        x = torch.cat([self.start.expand(b, -1, -1), self.embed(tok)], 1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=mask.device), mask], 1)
        if self.kind == 'transformer':
            x = self.enc(x + self.pos, src_key_padding_mask=pad)
        else:
            # Right-aligned padding: zeroed tokens precede the real history.
            x, _ = self.enc(x)
        x = self.norm(x)
        pooled, _ = self.pool(query[:, None], x, x, key_padding_mask=pad)
        if self.pool_mode == 'mean':
            valid_f = (~pad).float().unsqueeze(-1)
            summary = (x * valid_f).sum(1) / valid_f.sum(1).clamp(min=1)
        else:
            summary = x[:, -1]
        return torch.cat([pooled[:, 0], summary], 1)


class Net(nn.Module):
    def __init__(self, n_static, seq_dims, n_out, cfg):
        super().__init__()
        d, dr = cfg['d'], cfg['dropout']
        pool_mode = cfg.get('pool', 'last')
        self.static = nn.Sequential(nn.Linear(n_static, cfg['hidden']), nn.GELU(), nn.Dropout(dr),
                                    nn.Linear(cfg['hidden'], d), nn.LayerNorm(d))
        self.seqs = nn.ModuleList([
            SeqEncoder(n, d, L, cfg['kind'], cfg['heads'], cfg['layers'], dr, pool=pool_mode)
            for n, L in seq_dims
        ])
        width = d + 2 * d * len(seq_dims)
        self.head = nn.Sequential(nn.Linear(width, cfg['hidden']), nn.GELU(), nn.Dropout(dr),
                                  nn.Linear(cfg['hidden'], cfg['hidden'] // 2), nn.GELU(),
                                  nn.Linear(cfg['hidden'] // 2, n_out))
        if cfg.get('bias_init') is not None:
            with torch.no_grad():
                self.head[-1].bias.copy_(torch.tensor(cfg['bias_init'], dtype=torch.float32))

    def forward(self, static, *seqs):
        q = self.static(static)
        parts = [q] + [enc(seqs[2 * i], seqs[2 * i + 1], q) for i, enc in enumerate(self.seqs)]
        return self.head(torch.cat(parts, 1))


DEFAULT = dict(d=64, hidden=256, heads=4, layers=2, dropout=0.15, kind='transformer',
               lr=1e-3, wd=1e-4, batch=512, epochs=60, patience=6, seeds=5, refit=False)


def _tensors(X, seqs):
    return [torch.tensor(X)] + [torch.tensor(a) for s in seqs for a in s]


def train_net(X, seqs, T, loss_fn, cfg, valid_mask, label='', verbose=True):
    """Early-stop on the latest 10% of deadlines; with ``refit``, retrain on all rows
    for the best epoch count. Returns (nets, early-stopped nets or [])."""
    dev = _device()
    cfg = {**DEFAULT, **cfg}
    data = [d.to(dev) for d in _tensors(X, seqs)]
    T = torch.tensor(T, dtype=torch.float32, device=dev)
    fit_idx = torch.tensor(np.flatnonzero(~valid_mask), device=dev)
    val_idx = torch.tensor(np.flatnonzero(valid_mask), device=dev)
    seq_dims = [(s[0].shape[2], s[0].shape[1]) for s in seqs]
    nets, early = [], []

    def run(net, idx, train, opt=None):
        tot, n = 0., 0
        order = idx[torch.randperm(len(idx), device=dev)] if train else idx
        bs = cfg['batch'] if train else 8192
        for a in range(0, len(order), bs):
            j = order[a:a + bs]
            loss = loss_fn(net(*(d[j] for d in data)), T[j])
            if train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            tot += float(loss.detach()) * len(j)
            n += len(j)
        return tot / max(n, 1)

    for seed in range(cfg['seeds']):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = Net(X.shape[1], seq_dims, cfg['n_out'], cfg).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
        best, state, best_ep, stale = np.inf, None, 0, 0
        for ep in range(cfg['epochs']):
            net.train()
            run(net, fit_idx, True, opt)
            net.eval()
            with torch.no_grad():
                v = run(net, val_idx, False)
            if v < best - 1e-6:
                best, best_ep, stale = v, ep, 0
                state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                stale += 1
                if stale >= cfg['patience']:
                    break
        if cfg['refit']:
            es = Net(X.shape[1], seq_dims, cfg['n_out'], cfg).to(dev)
            es.load_state_dict(state)
            es.eval()
            early.append(es)
            torch.manual_seed(100 + seed)
            net = Net(X.shape[1], seq_dims, cfg['n_out'], cfg).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
            all_idx = torch.arange(len(X), device=dev)
            for ep in range(best_ep + 1):
                net.train()
                run(net, all_idx, True, opt)
        else:
            net.load_state_dict(state)
        net.eval()
        nets.append(net)
        if verbose:
            print(f'  {label} seed {seed}: best ep {best_ep + 1} val {best:.4f}', flush=True)
    return nets, early


def predict_nets(nets, X, seqs):
    dev = _device()
    data = _tensors(X, seqs)
    outs = []
    with torch.no_grad():
        for net in nets:
            o = [net(*(d[a:a + 8192].to(dev) for d in data)).float().cpu().numpy()
                 for a in range(0, len(X), 8192)]
            outs.append(np.concatenate(o))
    return np.stack(outs)  # (seeds, n, k)


def valid_split(frame, frac=0.1):
    dls = np.sort(frame['forecast_time'].unique())
    return (frame['forecast_time'] >= dls[int(len(dls) * (1 - frac))]).to_numpy()


def poisson_dev(log_mu, y, w=None):
    loss = torch.exp(log_mu) - y + torch.xlogy(y, y) - y * log_mu
    if w is None:
        return 2 * loss.mean()
    return 2 * (loss * w).sum() / w.sum().clamp(min=1)


def huber(pred, y, w=None, delta=10.):
    l = F.huber_loss(pred, y, delta=delta, reduction='none')
    if w is None:
        return l.mean()
    return (l * w).sum() / w.sum().clamp(min=1)


# ---------------------------------------------------------------- data
REST = ['rest_team', 'rest_player', 'rest_excess', 'season_opener']
MATCHUP_STATIC = [
    'match_prior_ga', 'match_prior_gf', 'match_elo_ga', 'match_elo_gf',
    'match_elo_team_att', 'match_elo_team_def', 'match_elo_opp_att', 'match_elo_opp_def',
    'match_elo_recent5_opp_def', 'match_elo_recent5_opp_att',
]
EXCLUDE = {'pred_minutes', 'pred_team_goals', 'pred_goals_against'}
POSITIONS = ['is_gk', 'is_def', 'is_mid', 'is_fwd']
FPL_POSITIONS = ['fpl_is_def', 'fpl_is_mid', 'fpl_is_fwd']
PLAYER_STATIC = [c for c in dict.fromkeys(
    MIN_FEATS + GoalsModel.FEATURES + AssistsModel.FEATURES + DefconModel.FEATURES
    + SavesModel.FEATURES + CardsModel.FEATURES + BaselineBPSModel.FEATURES
    + ['is_home', 'team_xga_roll30', 'opp_xga_roll30'] + POSITIONS + FPL_POSITIONS) if c not in EXCLUDE]
# Focused static feature set for the dedicated goals net (avoids dumping saves,
# clearances, tackles, and card/foul columns into a high-variance goals head).
GOALS_STATIC = [c for c in dict.fromkeys(
    GoalsModel.FEATURES
    + ['is_home', 'team_xga_roll30', 'opp_xga_roll30',
       'minutes_roll5', 'minutes_roll10', 'lifetime_minutes', 'lifetime_appearances',
       'lifetime_xg_per90', 'lifetime_goals_per90', 'xg_per90_roll10', 'adj_xg_per90_roll5',
       'adj_npxg_per90_roll5', 'adj_xg_trend', 'player_sos_att_roll3']
    + POSITIONS + FPL_POSITIONS
) if c not in EXCLUDE]
# Clean non-penalty static features for the dedicated open-play goals net:
# strips penalty-contaminated total goal/xG columns while retaining all npxG,
# non-penalty goal, shot, touch, and team/opponent context features.
_PEN_CONTAM = (
    'pen_xg', 'pen_share', 'penalty_',
    'xg_per90', 'goals_per90', 'goals_last1', 'goals_roll',
    'lifetime_goals_per90', 'lifetime_xg_per90',
    'xg_share_', 'goal_share_', 'xg_x_opp', 'xg_trend', 'goals_trend',
    'adj_xg_', 'adj_goals_', 'xg_overperformance', 'lifetime_xg_overperformance',
)
NP_GOALS_STATIC = [
    c for c in GOALS_STATIC
    if not any(c.startswith(p) or p in c for p in _PEN_CONTAM)
    or c.startswith(('npxg', 'np_goals', 'adj_npxg', 'lifetime_npxg', 'lifetime_np_goals'))
]
# Focused creative static feature set for the dedicated assists net.
ASSISTS_STATIC = [c for c in dict.fromkeys(
    AssistsModel.FEATURES
    + ['is_home', 'team_xga_roll30', 'opp_xga_roll30',
       'minutes_roll5', 'minutes_roll10', 'lifetime_minutes', 'lifetime_appearances',
       'lifetime_xa_per90', 'lifetime_assists_per90', 'xa_per90_roll10', 'adj_xa_per90_roll5',
       'key_passes_per90_roll10', 'big_chances_created_per90_roll5',
       'accurate_crosses_per90_roll5', 'corners_per90_roll10', 'corner_share_roll30',
       'player_sos_att_roll3']
    + POSITIONS + FPL_POSITIONS
) if c not in EXCLUDE]
APP_TOKENS = ['minutes', 'goals', 'assists', 'xg', 'npxg', 'xa', 'shots', 'key_passes',
              'penalty_goals', 'touches_in_opposition_box', 'fotmob_rating', 'is_home',
              'defcon', 'saves', 'fouls_committed', 'yellow_cards', 'bps_target',
              'elo_opp_def', 'elo_opp_att', 'match_ease_att']
# Raw per-match stats. Shots keep the on/off/blocked breakdown (total_shots was
# deprecated mid-season by FotMob; blocked NaN = 0, which history() fills).
APP_TOKENS_WIDE = APP_TOKENS + [
    'shots_on_target', 'shots_off_target', 'blocked_shots', 'big_chances_missed',
    'big_chances_created', 'expected_goals_on_target_(xgot)', 'touches', 'accurate_passes',
    'passes_attempted', 'passes_into_final_third', 'accurate_crosses', 'accurate_long_balls',
    'successful_dribbles', 'dispossessed', 'tackles', 'blocks', 'clearances', 'interceptions',
    'recoveries', 'dribbled_past', 'duels_won', 'duels_lost', 'aerial_duels_won', 'was_fouled',
    'offsides', 'goals_conceded', 'xgot_faced', 'saves_inside_box', 'penalties_won',
    'missed_penalty', 'hit_woodwork', 'corners', 'red_cards']
CAL_TOKENS = ['minutes', 'appeared', 'started', 'full90', 'is_home']
SQUAD_TOKENS = POSITIONS + ['last_minutes', 'last_was_starter', 'gw_gap_since_last_appearance',
                            'minutes_roll1', 'minutes_roll3', 'minutes_roll5', 'minutes_roll10',
                            'starter_rate_roll3', 'starter_rate_roll5', 'starter_rate_roll10',
                            'full90_rate_roll5']
TEAM_TOKENS = ['goals', 'goals_conceded', 'xg', 'xga', 'shots_on_target', 'key_passes',
               'touches', 'is_home', 'elo_opp_def', 'elo_opp_att',
               'team_xg_excess', 'team_xga_excess']
TEAM_STATIC = list(dict.fromkeys(
    CleanSheetModel.FEATURES + [
        'prior_lambda', 'is_home', 'elo_team_att', 'elo_team_def',
        'elo_opp_att', 'elo_opp_def', 'elo_lambda',
        'elo_recent5_opp_def', 'elo_recent5_opp_att',
    ]))
GRID_STATIC = ['last_minutes', 'last_was_starter', 'last_was_full_90', 'gw_gap_since_last_appearance',
               'last_app_prev_season', 'minutes_roll1', 'minutes_roll2', 'minutes_roll3', 'minutes_roll5',
               'minutes_roll7', 'minutes_roll10', 'starter_rate_roll1', 'starter_rate_roll2',
               'starter_rate_roll3', 'starter_rate_roll5', 'starter_rate_roll7', 'starter_rate_roll10',
               'full90_rate_roll1', 'full90_rate_roll2', 'full90_rate_roll3', 'full90_rate_roll5',
               'full90_rate_roll7', 'full90_rate_roll10', 'is_home', 'gameweek'] + POSITIONS


def num(f, c, default=np.nan):
    return pd.to_numeric(f[c], errors='coerce') if c in f else pd.Series(default, index=f.index)


def _naive(v):
    return pd.to_datetime(v, utc=True).dt.tz_localize(None).astype('datetime64[ns]')


class Data:
    """History pools built once from the full frame; tokens are cut at each row's deadline."""

    def __init__(self, df, teams):
        from ..features import _compute_calendar_minutes_features
        app = df[df['minutes'] >= 1].copy()
        team_src_cols = [c for c in (
            'match_id', 'season', 'gameweek', 'team', 'opponent', 'is_home',
            'match_date', 'forecast_time', 'result_time', 'goals', 'own_goal',
            'xg', 'tackles', 'interceptions', 'clearances', 'blocks', 'saves',
            'xgot_faced', 'accurate_passes', 'touches', 'key_passes', 'shots_on_target',
        ) if c in app.columns]
        self._team_source = app[team_src_cols].copy()
        app['fotmob_rating'] = num(app, 'fotmob_rating') - 6.8
        app['minutes'] = app['minutes'] / 90
        bps, _ = baseline_bps_target(df[df['minutes'] >= 1])
        app['bps_target'] = bps.reindex(app.index).fillna(0) / 10
        self.teams = teams.copy()
        self.teams['_team'] = self.teams['team'].map(normalize_team_name)
        self.teams['_opp'] = self.teams['opponent'].map(normalize_team_name)
        self.team_pool = self.teams[self.teams['goals_conceded'].notna()]
        self._matchup_lookup = {}
        self.register_teams(self.teams)
        # Attach pre-match opponent defensive & attacking ratings onto each
        # historical player appearance so sequence tokens see WHO stats came vs.
        app_keys = list(zip(app['match_id'].to_numpy(), app['team'].map(normalize_team_name).to_numpy()))
        app['elo_opp_def'] = [self._matchup_lookup.get(k, {}).get('elo_opp_def', 0.0) for k in app_keys]
        app['elo_opp_att'] = [self._matchup_lookup.get(k, {}).get('elo_opp_att', 0.0) for k in app_keys]
        self.app = app
        cal = _compute_calendar_minutes_features(df, include_appeared=True, per_fixture=True)
        m = df[df['minutes'] >= 1][['player_id', 'match_id', 'minutes']]
        cal = cal.drop(columns=[c for c in ('minutes',) if c in cal]).merge(
            m.drop_duplicates(['player_id', 'match_id']), on=['player_id', 'match_id'], how='left')
        cal['minutes'] = cal['minutes'].fillna(0)
        cal['appeared'] = (cal['minutes'] > 0).astype(float)
        cal['full90'] = (cal['minutes'] >= 89).astype(float)
        cal['started'] = (cal['minutes'] >= 60).astype(float)
        cal['minutes'] = cal['minutes'] / 90
        home = df.drop_duplicates(['match_id', 'team']).set_index(['match_id', 'team'])['is_home']
        cal['is_home'] = home.reindex(pd.MultiIndex.from_frame(cal[['match_id', 'team']])).to_numpy()
        self.positions = app.sort_values('result_time').groupby('player_id')[POSITIONS].last()
        cal = cal.drop(columns=[k for k in POSITIONS if k in cal]).join(self.positions, on='player_id')
        opp = app.drop_duplicates(['match_id', 'team']).set_index(['match_id', 'team'])['opponent']
        cal['opponent'] = opp.reindex(pd.MultiIndex.from_frame(cal[['match_id', 'team']])).to_numpy()
        self.cal = cal
        tt = app[['team', 'result_time']].drop_duplicates()
        self._team_times = tt.assign(_t_team=_naive(tt['result_time']))[['team', '_t_team']].sort_values('_t_team')
        pt = app[['player_id', 'result_time']]
        self._player_times = pt.assign(_t_pl=_naive(pt['result_time']))[['player_id', '_t_pl']].sort_values('_t_pl')
        self._augmented = set()
        self._build_squads()

    def register_teams(self, teams):
        """Record causal team-side matchup priors keyed by (match_id, team)."""
        if teams is None or not len(teams):
            return
        t_norm = teams['_team'] if '_team' in teams else teams['team'].map(normalize_team_name)
        cols = [
            'prior_lambda', 'elo_lambda', 'mkt_goals_against',
            'elo_team_att', 'elo_team_def',
            'elo_opp_att', 'elo_opp_def', 'elo_recent5_opp_def', 'elo_recent5_opp_att',
        ]
        vals = {c: (pd.to_numeric(teams[c], errors='coerce').to_numpy(float)
                    if c in teams else np.full(len(teams), np.nan))
                for c in cols}
        mids = teams['match_id'].to_numpy()
        for i, (mid, tn) in enumerate(zip(mids, t_norm.to_numpy())):
            rec = {}
            for c in cols:
                v = vals[c][i]
                if np.isfinite(v):
                    rec[c] = float(v)
            if rec:
                self._matchup_lookup[(mid, tn)] = rec

    def add_matchup(self, rows):
        """Attach strictly causal team/opponent matchup priors and Elo ratings."""
        mids = rows['match_id'].to_numpy()
        tn = rows['team'].map(normalize_team_name).to_numpy()
        on = rows['opponent'].map(normalize_team_name).to_numpy()
        missing_idx = [i for i, (m, t, o) in enumerate(zip(mids, tn, on))
                       if (m, t) not in self._matchup_lookup or (m, o) not in self._matchup_lookup]
        if missing_idx and {'team', 'opponent', 'season', 'gameweek', 'is_home'} <= set(rows.columns):
            sub = rows.iloc[missing_idx]
            fcols = [c for c in ('team', 'opponent', 'season', 'gameweek', 'is_home',
                                 'match_id', 'match_date', 'forecast_time', 'result_time')
                     if c in sub.columns]
            fix = sub[fcols].drop_duplicates(['match_id', 'team', 'opponent']).copy()
            # Ensure both sides of every missing fixture exist for opponent joins.
            mirror = fix.copy()
            mirror['team'] = fix['opponent'].to_numpy()
            mirror['opponent'] = fix['team'].to_numpy()
            mirror['is_home'] = 1 - pd.to_numeric(fix['is_home'], errors='coerce').fillna(0).astype(int)
            both = pd.concat([fix, mirror], ignore_index=True).drop_duplicates(['match_id', 'team', 'opponent'])
            min_ft = pd.to_datetime(sub['forecast_time'], utc=True).min()
            hist = self._team_source[pd.to_datetime(self._team_source['result_time'], utc=True) < min_ft]
            if len(hist):
                prepared = CleanSheetModel().prepare_team_features(hist, prediction_fixtures=both)
                self.register_teams(prepared[prepared['_is_prediction'].astype(bool)])

        out = rows.copy()
        n = len(rows)
        arrs = {c: np.full(n, 1.36 if ('_ga' in c or '_gf' in c) else 0.0, dtype=float)
                for c in MATCHUP_STATIC}
        for i, (m, t, o) in enumerate(zip(mids, tn, on)):
            own = self._matchup_lookup.get((m, t))
            opp = self._matchup_lookup.get((m, o))
            if own:
                arrs['match_prior_ga'][i] = own.get('prior_lambda', 1.36)
                arrs['match_elo_ga'][i] = own.get('elo_lambda', arrs['match_prior_ga'][i])
                arrs['match_elo_team_att'][i] = own.get('elo_team_att', 0.0)
                arrs['match_elo_team_def'][i] = own.get('elo_team_def', 0.0)
                arrs['match_elo_opp_att'][i] = own.get('elo_opp_att', 0.0)
                arrs['match_elo_opp_def'][i] = own.get('elo_opp_def', 0.0)
                arrs['match_elo_recent5_opp_def'][i] = own.get('elo_recent5_opp_def', 0.0)
                arrs['match_elo_recent5_opp_att'][i] = own.get('elo_recent5_opp_att', 0.0)
            if opp:
                arrs['match_prior_gf'][i] = opp.get('prior_lambda', 1.36)
                arrs['match_elo_gf'][i] = opp.get('elo_lambda', arrs['match_prior_gf'][i])
        for c, v in arrs.items():
            out[c] = v
        return out

    def causal_team_gf(self, rows: pd.DataFrame) -> np.ndarray:
        """Strictly causal team expected goals for EventNet's multiplicative fixture offset.

        Uses ``pred_team_goals`` when present and finite (at inference / holdout
        evaluation, where TeamNet + live/opening market odds are already blended),
        and otherwise falls back to the strictly pre-match matchup prior
        ``0.65 * sqrt(prior_gf * elo_gf) + 0.35 * opening_mkt_gf`` (or pure
        ``sqrt(prior_gf * elo_gf)`` when market odds are absent).
        """
        n = len(rows)
        if n == 0:
            return np.zeros(0, dtype=float)
        ptg = None
        ptg_valid = None
        if 'pred_team_goals' in rows.columns:
            ptg = pd.to_numeric(rows['pred_team_goals'], errors='coerce').to_numpy(dtype=float)
            ptg_valid = np.isfinite(ptg) & (ptg > 0.1)
            if ptg_valid.all():
                return np.clip(ptg, 0.25, 4.5)
        if not {'match_id', 'team', 'opponent'} <= set(rows.columns):
            out = np.full(n, 1.36, dtype=float)
            if ptg is not None and ptg_valid is not None and ptg_valid.any():
                out = np.where(ptg_valid, np.clip(ptg, 0.25, 4.5), out)
            return out
        # Ensure matchup priors are populated for any unseen prediction fixtures.
        mids = rows['match_id'].to_numpy()
        tn = rows['team'].map(normalize_team_name).to_numpy()
        on = rows['opponent'].map(normalize_team_name).to_numpy()
        if any((m, o) not in self._matchup_lookup for m, o in zip(mids, on)):
            self.add_matchup(rows)
        out = np.full(n, 1.36, dtype=float)
        for i, (m, o) in enumerate(zip(mids, on)):
            opp = self._matchup_lookup.get((m, o))
            if not opp:
                continue
            p = opp.get('prior_lambda', np.nan)
            e = opp.get('elo_lambda', np.nan)
            mk = opp.get('mkt_goals_against', np.nan)
            if np.isfinite(p) and np.isfinite(e) and p > 0.1 and e > 0.1:
                st = float(np.sqrt(np.clip(p, 0.3, 4.0) * np.clip(e, 0.3, 4.0)))
            elif np.isfinite(e) and e > 0.1:
                st = float(np.clip(e, 0.3, 4.0))
            elif np.isfinite(p) and p > 0.1:
                st = float(np.clip(p, 0.3, 4.0))
            else:
                st = 1.36
            if np.isfinite(mk) and mk > 0.1:
                out[i] = 0.65 * st + 0.35 * float(np.clip(mk, 0.25, 4.5))
            else:
                out[i] = st
        if ptg is not None and ptg_valid is not None and ptg_valid.any():
            out = np.where(ptg_valid, np.clip(ptg, 0.25, 4.5), out)
        return np.clip(out, 0.25, 4.5)

    def add_rest(self, rows):
        """log days since the club's and the player's last result before the deadline.

        A season opener reads as a 90-day gap for everyone; only the excess of the
        player's rest over his club's marks an injury or a squad absence."""
        r = rows[['team', 'player_id', 'forecast_time']].copy()
        r['_i'] = np.arange(len(r))
        r['forecast_time'] = _naive(r['forecast_time'])
        r = r.sort_values('forecast_time')
        r = pd.merge_asof(r, self._team_times, left_on='forecast_time', right_on='_t_team',
                          by='team', allow_exact_matches=False)
        r = pd.merge_asof(r.sort_values('forecast_time'), self._player_times, left_on='forecast_time',
                          right_on='_t_pl', by='player_id', allow_exact_matches=False).sort_values('_i')
        day = np.timedelta64(1, 'D')
        team_rest = ((r['forecast_time'] - r['_t_team']) / day).to_numpy()
        pl_rest = ((r['forecast_time'] - r['_t_pl']) / day).to_numpy()
        out = rows.copy()
        out['rest_team'] = np.log1p(np.clip(team_rest, 0, None))
        out['rest_player'] = np.log1p(np.clip(pl_rest, 0, None))
        out['rest_excess'] = np.log1p(np.clip(pl_rest - team_rest, 0, None))
        out['season_opener'] = (team_rest > 40).astype(float)
        return out

    def _build_squads(self):
        # No debutants: a player becomes squad context from his first appearance.
        c = self.cal[self.cal['gw_gap_since_last_appearance'].notna()]
        c = c.sort_values('minutes_roll5', ascending=False, na_position='last')
        feats = np.column_stack([pd.to_numeric(c[k], errors='coerce').fillna(0).to_numpy(np.float32)
                                 for k in SQUAD_TOKENS])
        pos = np.argmax(np.nan_to_num(c[POSITIONS].to_numpy(float)), axis=1)
        pids = c['player_id'].to_numpy()
        order = {}
        for i, k in enumerate(zip(c['match_id'].to_numpy(), c['team'].to_numpy())):
            order.setdefault(k, []).append(i)
        self._squad_groups = {k: (pids[idx], feats[idx], pos[idx]) for k, idx in order.items()}

    def squad(self, rows, length):
        """Squad-mates eligible for the same fixture, most-used in the last slot.

        An unplayed fixture has no calendar rows, so its squad is the other
        forecast rows of the same club and fixture."""
        width = len(SQUAD_TOKENS) + 2
        tok = np.zeros((len(rows), length, width), np.float32)
        mask = np.ones((len(rows), length), bool)
        my_pos = self.positions.reindex(rows['player_id']).to_numpy(float)
        my_pos = np.where(np.isnan(my_pos).all(1), -1, np.argmax(np.nan_to_num(my_pos), axis=1))
        live = None
        for i, (m, t, pid) in enumerate(zip(rows['match_id'].to_numpy(), rows['team'].to_numpy(),
                                            rows['player_id'].to_numpy())):
            g = self._squad_groups.get((m, t))
            if g is None:
                live = live or self._live_groups(rows)
                g = live.get((m, t))
                if g is None:
                    continue
            keep = g[0] != pid
            f, ps = g[1][keep][:length], g[2][keep][:length]
            k = len(f)
            if k == 0:
                continue
            tok[i, -k:, :-2] = f[::-1]
            tok[i, -k:, -2] = (ps == my_pos[i])[::-1]
            tok[i, -k:, -1] = np.arange(k)[::-1] / length
            mask[i, -k:] = False
        return tok, mask

    @staticmethod
    def _live_groups(rows):
        r = rows[rows['gw_gap_since_last_appearance'].notna()]
        r = r.assign(_m5=pd.to_numeric(r['minutes_roll5'], errors='coerce').fillna(-1))
        r = r.sort_values('_m5', ascending=False, kind='stable')
        feats = np.column_stack([pd.to_numeric(r[k], errors='coerce').fillna(0).to_numpy(np.float32)
                                 if k in r else np.zeros(len(r), np.float32) for k in SQUAD_TOKENS])
        pos = np.argmax(r[POSITIONS].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(), axis=1)
        pids = r['player_id'].to_numpy()
        groups = {}
        for i, k in enumerate(zip(r['match_id'].to_numpy(), r['team'].to_numpy())):
            groups.setdefault(k, []).append(i)
        return {k: (pids[idx], feats[idx], pos[idx]) for k, idx in groups.items()}

    def augment_unused(self, rows):
        """Squad players with no appearance this season have no calendar rows (a spell
        starts at an appearance), so their history would jump from their last game to
        this fixture and read as ~90% likely to play. Give them their club's unused
        fixtures as history (never as squad context)."""
        cal = self.cal
        add = []
        for season, part in rows.groupby('season'):
            have = set(cal.loc[cal['season'].eq(season), 'player_id'])
            fixtures = cal[cal['season'].eq(season)].drop_duplicates(['match_id', 'team'])
            for pid, team, ft in part[['player_id', 'team', 'forecast_time']].drop_duplicates(
                    'player_id').itertuples(index=False):
                if pid in have or (pid, season) in self._augmented:
                    continue
                f = fixtures[fixtures['team'].eq(team) & (fixtures['result_time'] < ft)].copy()
                self._augmented.add((pid, season))
                if f.empty:
                    continue
                f['player_id'] = pid
                for c in ('minutes', 'appeared', 'started', 'full90'):
                    f[c] = 0.
                f['gw_gap_since_last_appearance'] = np.nan
                add.append(f)
        if add:
            self.cal = pd.concat([cal] + add, ignore_index=True)
            print(f'  neural history: added unused fixtures for {len(add)} squad players '
                  'with no appearance this season', flush=True)

    def player_seqs(self, rows, spec):
        rows = rows.assign(_team=rows['team'].map(normalize_team_name),
                           _opp=rows['opponent'].map(normalize_team_name))
        out = []
        if spec.get('app'):
            cols = APP_TOKENS_WIDE if spec.get('wide') else APP_TOKENS
            out.append(history(self.app, rows, cols, spec['app'], 'player_id', same='team'))
        if spec.get('cal'):
            out.append(history(self.cal, rows, CAL_TOKENS, spec['cal'], 'player_id', same='team'))
        if spec.get('squad'):
            out.append(self.squad(rows, spec['squad']))
        if spec.get('team'):
            out.append(history(self.team_pool, rows, TEAM_TOKENS, spec['team'], '_team'))
            out.append(history(self.team_pool, rows, TEAM_TOKENS, spec['team'], '_team', row_key='_opp'))
        return out


class Inputs:
    def __init__(self, data, static_cols, spec, kind='player'):
        self.data, self.cols, self.spec, self.kind = data, static_cols, spec, kind

    def seqs(self, rows):
        if self.kind == 'team':
            d, L = self.data, self.spec['team']
            return [history(d.team_pool, rows, TEAM_TOKENS, L, '_team'),
                    history(d.team_pool, rows, TEAM_TOKENS, L, '_team', row_key='_opp')]
        return self.data.player_seqs(rows, self.spec)

    def build(self, rows, fit=False):
        if self.spec.get('rest') and self.kind == 'player':
            rows = self.data.add_rest(rows)
        if self.spec.get('matchup') and self.kind == 'player':
            rows = self.data.add_matchup(rows)
        if fit:
            self.mgr = (ManagerFeatureMixin().fit_manager_features(rows)
                        if any(c.startswith('manager_raw_') for c in rows) else None)
        if getattr(self, 'mgr', None) is not None:
            rows = self.mgr.manager_features(rows)
        if fit:
            cols = (self.cols
                    + (REST if self.spec.get('rest') else [])
                    + (MATCHUP_STATIC if self.spec.get('matchup') else []))
            self.ss = StaticScaler(
                [c for c in cols if c in rows],
                self.spec.get('ple', 0),
                hi_pct=self.spec.get('hi_pct', 99.5),
            ).fit(rows)
        X = self.ss.transform(rows)
        raw = self.seqs(rows)
        if fit:
            self.ts = [TokenScaler().fit(t, m) for t, m in raw]
        return X, [(ts.transform(t, m), m) for ts, (t, m) in zip(self.ts, raw)]


# ---------------------------------------------------------------- components
class MinutesNet:
    """P(60+ | appears) classifier, then minutes-if-60+ and minutes-if-1-59 regressors."""

    def __init__(self, data, cfg, spec):
        self.cfg, self.inp = cfg, Inputs(data, PLAYER_STATIC, spec)

    @staticmethod
    def _decode(o):
        return torch.sigmoid(o[:, 0]), 60 + 30 * torch.sigmoid(o[:, 1]), 1 + 58 * torch.sigmoid(o[:, 2])

    def fit(self, train):
        # BCE only for P(60+): a loss on the mixture mean "wins" minutes Huber by
        # inflating P(60+), which wrecks points.
        self.nets_p = self._fit(train, (1., 0., 0.))
        self.nets = self._fit(train, (0., 1., 1.))
        return self

    def _fit(self, train, weights):
        train = train.sort_values('forecast_time', kind='stable')
        X, S = self.inp.build(train, fit=True)
        y = train['minutes'].to_numpy(np.float32)[:, None]
        wb, ws, wu = weights

        def loss(o, t):
            m = t[:, 0]
            p60, start, sub = self._decode(o)
            six = (m >= 60).float()
            return (wb * F.binary_cross_entropy(p60.clamp(1e-6, 1 - 1e-6), six)
                    + ws * huber(start, m, six) / 50 + wu * huber(sub, m, 1 - six) / 50)
        return train_net(X, S, y, loss, {**self.cfg, 'n_out': 3}, valid_split(train), 'minutes')[0]

    def predict(self, rows):
        X, S = self.inp.build(rows)
        o = torch.tensor(predict_nets(self.nets, X, S))
        start = torch.stack([self._decode(o[k])[1] for k in range(len(o))]).mean(0).numpy()
        sub = torch.stack([self._decode(o[k])[2] for k in range(len(o))]).mean(0).numpy()
        op = torch.tensor(predict_nets(self.nets_p, X, S))
        p60 = torch.stack([self._decode(op[k])[0] for k in range(len(op))]).mean(0).numpy()
        return p60, start, sub


class GridMinutesNet:
    """Softmax over {did not play, 1-59, 60+} on every eligible player-fixture."""

    def __init__(self, data, cfg, spec):
        self.cfg, self.data = cfg, data
        self.inp = Inputs(data, GRID_STATIC, spec)

    def fit(self, train):
        c = self.data.cal
        # Season openers stay in: the rest features tell them apart from injuries
        # (dropping each player's first fixture took 60+ log loss .4075 -> .4182).
        c = c[c['match_id'].isin(train['match_id']) & c['opponent'].notna()]
        c = c.sort_values('forecast_time', kind='stable')
        X, S = self.inp.build(c, fit=True)
        m = c['minutes'].to_numpy() * 90
        y = np.where(m <= 0, 0, np.where(m < 60, 1, 2)).astype(np.float32)[:, None]
        self.nets = train_net(X, S, y, lambda o, t: F.cross_entropy(o, t[:, 0].long()),
                              {**self.cfg, 'n_out': 3}, valid_split(c), 'grid3')[0]
        return self

    def predict(self, rows):
        X, S = self.inp.build(rows)
        return torch.softmax(torch.tensor(predict_nets(self.nets, X, S)), -1).mean(0).numpy()


EVENTS = ['goals', 'assists', 'defcon', 'saves', 'fouls', 'yellow', 'bps']
GOALS_XG_ALPHA = 0.75
_DEFAULT_GOAL_ELASTICITY = {'GK': 0.0, 'DEF': 0.50, 'MID': 0.70, 'FWD': 0.70}
_DEFAULT_ASSIST_ELASTICITY = {'GK': 0.0, 'DEF': 0.90, 'MID': 0.70, 'FWD': 0.70}


def _resolve_positions(frame: pd.DataFrame) -> np.ndarray:
    """Resolve player position preferring ``fpl_position`` with FotMob fallback.

    Historical pre-2025/26 training rows often lack ``fpl_position`` (~28k rows);
    falling back to FotMob ``is_gk/is_def/is_mid/is_fwd`` prevents those rows
    from silently receiving default 1.0 conversion or all-zero position flags.
    """
    fp = (frame['fpl_position'].astype('string').str.upper().fillna('')
          if 'fpl_position' in frame.columns else pd.Series('', index=frame.index, dtype='string'))
    valid = fp.isin(['GK', 'DEF', 'MID', 'FWD'])
    z = pd.Series(0, index=frame.index)
    is_gk = pd.to_numeric(frame.get('is_gk', z), errors='coerce').fillna(0).eq(1)
    is_def = pd.to_numeric(frame.get('is_def', z), errors='coerce').fillna(0).eq(1)
    is_mid = pd.to_numeric(frame.get('is_mid', z), errors='coerce').fillna(0).eq(1)
    is_fwd = pd.to_numeric(frame.get('is_fwd', z), errors='coerce').fillna(0).eq(1)
    fm = np.where(is_gk, 'GK', np.where(is_def, 'DEF', np.where(is_mid, 'MID', np.where(is_fwd, 'FWD', ''))))
    return np.where(valid.to_numpy(), fp.to_numpy(), fm)


def _fill_fpl_position_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Backfill ``fpl_is_def/mid/fwd`` on rows missing ``fpl_position`` via FotMob fallback."""
    f = frame.copy()
    pos = _resolve_positions(f)
    has_pos = np.isin(pos, ['GK', 'DEF', 'MID', 'FWD'])
    if has_pos.any():
        f['fpl_is_def'] = np.where(has_pos, (pos == 'DEF').astype(float), num(f, 'fpl_is_def', 0.0))
        f['fpl_is_mid'] = np.where(has_pos, (pos == 'MID').astype(float), num(f, 'fpl_is_mid', 0.0))
        f['fpl_is_fwd'] = np.where(has_pos, (pos == 'FWD').astype(float), num(f, 'fpl_is_fwd', 0.0))
    return f


def fit_causal_position_elasticity(
    train: pd.DataFrame,
    team_gf: np.ndarray,
    col: str = 'np_goals',
    min_pos_rows: int = 200,
    min_players: int = 20,
) -> dict[str, float]:
    """Strictly in-train conditional Poisson MLE of within-player fixture elasticity by position.

    Estimates ``beta[pos]`` in ``E[y_{p,t}] ~ minutes_{p,t} * (team_gf_t / 1.36) ** beta[pos]``
    using exact within-player fixed effects (eliminating player-quality confounding).
    Falls back cleanly to multi-season defaults on tiny/synthetic training frames.
    """
    defaults = _DEFAULT_ASSIST_ELASTICITY if col == 'assists' else _DEFAULT_GOAL_ELASTICITY
    out = dict(defaults)
    if col not in train.columns or 'player_id' not in train.columns or 'minutes' not in train.columns:
        return out
    pos = _resolve_positions(train)
    y_all = pd.to_numeric(train[col], errors='coerce').fillna(0.0).to_numpy(dtype=float)
    ex_all = np.clip(pd.to_numeric(train['minutes'], errors='coerce').fillna(0.0).to_numpy(dtype=float) / 90.0,
                     1.0 / 90.0, 1.0)
    x_all = np.log(np.clip(np.asarray(team_gf, dtype=float), 0.25, 4.5) / 1.36)
    pids_all = train['player_id'].to_numpy()
    for p in ('DEF', 'MID', 'FWD'):
        m = (pos == p) & np.isfinite(y_all) & (y_all >= 0.0) & np.isfinite(x_all)
        if int(m.sum()) < min_pos_rows:
            continue
        pids, y, x, ex = pids_all[m], y_all[m], x_all[m], ex_all[m]
        order = np.argsort(pids, kind='stable')
        pids, y, x, ex = pids[order], y[order], x[order], ex[order]
        edges = np.flatnonzero(np.r_[True, pids[1:] != pids[:-1], True])
        spans = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if (b - a) >= 3 and y[a:b].sum() > 0]
        if len(spans) < min_players:
            continue

        def fe_nll(b):
            beta = float(b[0])
            val = 0.0
            for a, b_idx in spans:
                ya, xa, exa = y[a:b_idx], x[a:b_idx], ex[a:b_idx]
                lp = beta * xa + np.log(exa)
                ml = lp.max()
                lse = ml + np.log(np.sum(np.exp(lp - ml)))
                val -= float(np.sum(ya * lp) - ya.sum() * lse)
            return val

        opt = minimize(fe_nll, [defaults[p]], method='BFGS')
        if np.isfinite(opt.x[0]):
            out[p] = float(np.clip(opt.x[0], 0.20, 1.20))
    return out


def compute_goal_xg_conversion(train: pd.DataFrame,
                               min_pos_rows: int = 50,
                               min_pos_xg: float = 5.0) -> dict[str, float]:
    """Strictly in-train positional goal/xG conversion ratios.

    Defenders convert ~0.87x their xG (contested headers/set pieces), whereas
    MIDs (~1.01x) and FWDs (~0.96x) finish much closer to parity. Scaling the
    xG component of the hybrid goals training target by these strictly in-train
    ratios removes positional xG over-prediction while preserving the massive
    variance reduction of training on xG + goals (validation still scores real
    goals only).
    """
    out = {'GK': 1.0, 'DEF': 1.0, 'MID': 1.0, 'FWD': 1.0}
    if 'goals' not in train or 'xg' not in train:
        return out
    g = pd.to_numeric(train['goals'], errors='coerce').fillna(0.0).to_numpy(float)
    xg = pd.to_numeric(train['xg'], errors='coerce').to_numpy(float)
    fin = np.isfinite(xg) & (xg >= 0.0)
    if not fin.any() or xg[fin].sum() < min_pos_xg:
        return out
    overall = float(np.clip(g[fin].sum() / xg[fin].sum(), 0.75, 1.25))
    pos = _resolve_positions(train)
    for p in ('GK', 'DEF', 'MID', 'FWD'):
        m = fin & (pos == p)
        if int(m.sum()) >= min_pos_rows and float(xg[m].sum()) >= min_pos_xg:
            out[p] = float(np.clip(g[m].sum() / xg[m].sum(), 0.70, 1.30))
        else:
            out[p] = 1.0 if p == 'GK' else overall
    return out


def compute_np_goal_xg_conversion(train: pd.DataFrame,
                                  min_pos_rows: int = 200,
                                  min_pos_xg: float = 20.0) -> dict[str, float]:
    """Strictly in-train positional non-penalty goal / npxG conversion ratios."""
    out = {'GK': 1.0, 'DEF': 1.0, 'MID': 1.0, 'FWD': 1.0}
    if 'np_goals' not in train or 'npxg' not in train:
        return out
    g = pd.to_numeric(train['np_goals'], errors='coerce').fillna(0.0).to_numpy(float)
    xg = pd.to_numeric(train['npxg'], errors='coerce').to_numpy(float)
    fin = np.isfinite(xg) & (xg >= 0.0)
    if not fin.any() or xg[fin].sum() < min_pos_xg:
        return out
    overall = float(np.clip(g[fin].sum() / xg[fin].sum(), 0.75, 1.25))
    pos = _resolve_positions(train)
    for p in ('GK', 'DEF', 'MID', 'FWD'):
        m = fin & (pos == p)
        if int(m.sum()) >= min_pos_rows and float(xg[m].sum()) >= min_pos_xg:
            out[p] = float(np.clip(g[m].sum() / xg[m].sum(), 0.65, 1.30))
        else:
            out[p] = 1.0 if p == 'GK' else overall
    return out


class EventNet:
    """Per-90 rates with log(actual minutes/90) and optional causal fixture offsets."""

    def __init__(self, data, cfg, spec, tasks=None, static_cols=None,
                 goals_xg_alpha=GOALS_XG_ALPHA, non_penalty_goals=False,
                 goal_fixture_offset=False, assist_fixture_offset=False):
        cols = static_cols if static_cols is not None else PLAYER_STATIC
        self.data = data
        self.cfg, self.inp = cfg, Inputs(data, cols, spec)
        self.tasks = tasks or EVENTS
        self.goals_xg_alpha = float(goals_xg_alpha)
        self.non_penalty_goals = bool(non_penalty_goals)
        self.goal_fixture_offset = bool(goal_fixture_offset)
        self.assist_fixture_offset = bool(assist_fixture_offset)
        self.beta_goals = {'GK': 0.0, 'DEF': 0.0, 'MID': 0.0, 'FWD': 0.0}
        self.beta_assists = {'GK': 0.0, 'DEF': 0.0, 'MID': 0.0, 'FWD': 0.0}

    @staticmethod
    def _fixture_offset(frame: pd.DataFrame, beta_map: dict[str, float],
                        team_gf: np.ndarray) -> np.ndarray:
        if not beta_map or all(abs(v) < 1e-8 for v in beta_map.values()):
            return np.zeros(len(frame), dtype=np.float32)
        pos = _resolve_positions(frame)
        b = np.array([beta_map.get(p, 0.0) for p in pos], dtype=np.float32)
        return (b * np.log(np.clip(np.asarray(team_gf, dtype=float), 0.25, 4.5) / 1.36)).astype(np.float32)

    @staticmethod
    def _targets(f, goals_xg_alpha: float = 0.0, goal_xg_conv: dict[str, float] | None = None,
                 non_penalty_goals: bool = False,
                 g_off: np.ndarray | None = None, a_off: np.ndarray | None = None):
        minutes = num(f, 'minutes').to_numpy()
        # Always compute baseline BPS with real total goals (never mutate goals).
        bps, auth = baseline_bps_target(f)
        yel = num(f, 'yellow_cards')
        carded = yel.groupby(f['season']).transform('sum').gt(0) & yel.notna()
        # Honor DefconModel's post-drift season cutoff (clearances up +40%,
        # recoveries down -20% from 2024+) with a fallback for tiny test frames.
        if 'season' in f:
            recent = f['season'].astype(str) >= DefconModel.TRAIN_FROM_SEASON
            defcon_recent = recent if recent.any() else pd.Series(True, index=f.index)
        else:
            defcon_recent = pd.Series(True, index=f.index)
        expo = minutes / 90
        use_np = bool(non_penalty_goals) and ('np_goals' in f)
        g_col = 'np_goals' if use_np else 'goals'
        xg_col = 'npxg' if use_np else 'xg'
        y_g = num(f, g_col).fillna(0).to_numpy(np.float32)
        if goals_xg_alpha > 0.0 and xg_col in f:
            xg = num(f, xg_col).to_numpy(np.float32)
            conv = goal_xg_conv or {}
            pos = _resolve_positions(f)
            c_arr = np.array([conv.get(p, 1.0) for p in pos], dtype=np.float32)
            fin = np.isfinite(xg) & (xg >= 0.0)
            y_xg_cal = np.where(fin, xg * c_arr, y_g)
            y_g_train = ((1.0 - goals_xg_alpha) * y_g + goals_xg_alpha * y_xg_cal).astype(np.float32)
        else:
            y_g_train = y_g
        g_off_arr = np.zeros(len(f), dtype=np.float32) if g_off is None else np.asarray(g_off, dtype=np.float32)
        a_off_arr = np.zeros(len(f), dtype=np.float32) if a_off is None else np.asarray(a_off, dtype=np.float32)
        return np.column_stack([
            expo, y_g, num(f, 'assists').fillna(0),
            num(f, 'defcon').fillna(0),
            (f['defcon_position'].isin(['DEF', 'MID']) & num(f, 'defcon').notna() & defcon_recent),
            num(f, 'saves').fillna(0), num(f, 'is_gk').fillna(0),
            num(f, 'fouls_committed').fillna(0), yel.clip(0, 1).fillna(0), carded,
            np.nan_to_num(bps.to_numpy() / np.maximum(expo, 1 / 90)),
            np.where(minutes >= 60, expo, 0) * np.where(auth, 5., 1.),
            y_g_train,
            g_off_arr,
            a_off_arr,
        ]).astype(np.float32)

    def fit(self, train):
        train = _fill_fpl_position_flags(train.sort_values('forecast_time', kind='stable'))
        X, S = self.inp.build(train, fit=True)
        self.valid = valid_split(train)
        tr_only = train.loc[~self.valid]
        # Compute positional goal/xG conversion strictly on the training fold
        # (excluding the validation slice during early stopping) to avoid leakage.
        if self.goals_xg_alpha > 0.0:
            conv_fn = compute_np_goal_xg_conversion if self.non_penalty_goals else compute_goal_xg_conversion
            conv_fit = conv_fn(tr_only)
        else:
            conv_fit = {}
        self.goal_xg_conv = conv_fit
        if self.goal_fixture_offset or self.assist_fixture_offset:
            gf_tr = self.data.causal_team_gf(train)
            if self.goal_fixture_offset:
                g_col = 'np_goals' if (self.non_penalty_goals and 'np_goals' in train) else 'goals'
                self.beta_goals = fit_causal_position_elasticity(tr_only, gf_tr[~self.valid], g_col)
            if self.assist_fixture_offset:
                self.beta_assists = fit_causal_position_elasticity(tr_only, gf_tr[~self.valid], 'assists')
            g_off = self._fixture_offset(train, self.beta_goals, gf_tr)
            a_off = self._fixture_offset(train, self.beta_assists, gf_tr)
        else:
            g_off = np.zeros(len(train), dtype=np.float32)
            a_off = np.zeros(len(train), dtype=np.float32)
        T = self._targets(
            train,
            goals_xg_alpha=self.goals_xg_alpha,
            goal_xg_conv=conv_fit,
            non_penalty_goals=self.non_penalty_goals,
            g_off=g_off,
            a_off=a_off,
        )
        tasks, ex = self.tasks, T[:, 0]
        idx = {t: i for i, t in enumerate(tasks)}
        # Start each head at its pooled per-90 rate (multi-task scaling otherwise
        # crushes defcon), then scale each task by that constant predictor's loss.
        rate = lambda y, w=1, off=0: np.log(max((y * w).sum() / (ex * np.exp(off) * w).sum(), 1e-4))
        init = {'goals': rate(T[:, 1], 1, T[:, 13]), 'assists': rate(T[:, 2], 1, T[:, 14]),
                'defcon': rate(T[:, 3], T[:, 4]), 'saves': rate(T[:, 5], T[:, 6]),
                'fouls': rate(T[:, 7]), 'yellow': rate(T[:, 8], T[:, 9]),
                'bps': float((T[:, 11] * T[:, 10] / 10).sum() / max(T[:, 11].sum(), 1.0))}
        cfg = {**self.cfg, 'bias_init': [init[t] for t in tasks], 'n_out': len(tasks)}
        state = {'scale': None}

        def loss(o, t):
            le = torch.log(t[:, 0])
            terms = []
            scale_terms = [] if state['scale'] is None else None
            for name in tasks:
                z = o[:, idx[name]]
                if name == 'goals':
                    # Train on conversion-calibrated hybrid (goals + xG) for lower
                    # gradient variance, but ALWAYS evaluate early stopping on real goals.
                    target = t[:, 12] if torch.is_grad_enabled() else t[:, 1]
                    term = poisson_dev(z + le + t[:, 13], target)
                    terms.append(term)
                    if scale_terms is not None:
                        scale_terms.append(poisson_dev(z + le + t[:, 13], t[:, 1]))
                elif name == 'assists':
                    term = poisson_dev(z + le + t[:, 14], t[:, 2])
                    terms.append(term)
                    if scale_terms is not None:
                        scale_terms.append(term)
                elif name == 'defcon':
                    term = poisson_dev(z + le, t[:, 3], t[:, 4])
                    terms.append(term)
                    if scale_terms is not None:
                        scale_terms.append(term)
                elif name == 'saves':
                    term = poisson_dev(z + le, t[:, 5], t[:, 6])
                    terms.append(term)
                    if scale_terms is not None:
                        scale_terms.append(term)
                elif name == 'fouls':
                    term = poisson_dev(z + le, t[:, 7])
                    terms.append(term)
                    if scale_terms is not None:
                        scale_terms.append(term)
                elif name == 'yellow':
                    py = (1 - torch.exp(-torch.exp(z) * t[:, 0])).clamp(1e-6, 1 - 1e-6)
                    term = ((F.binary_cross_entropy(py, t[:, 8], reduction='none') * t[:, 9]).sum()
                            / t[:, 9].sum().clamp(min=1))
                    terms.append(term)
                    if scale_terms is not None:
                        scale_terms.append(term)
                elif name == 'bps':
                    w = t[:, 11]
                    term = (w * (z - t[:, 10] / 10) ** 2).sum() / w.sum().clamp(min=1)
                    terms.append(term)
                    if scale_terms is not None:
                        scale_terms.append(term)
            st = torch.stack(terms)
            if state['scale'] is None:
                state['scale'] = torch.stack(scale_terms).detach().clamp(min=1e-3)
            return (st / state['scale']).sum()
        self.nets, self.early_nets = train_net(X, S, T, loss, cfg, self.valid,
                                               'events:' + ','.join(tasks))
        if 'defcon' in tasks:
            # Out-of-sample defcon rates on the validation slice, for the NB dispersion.
            v = self.valid
            nets = self.early_nets or self.nets
            o = predict_nets(nets, X[v], [(t[v], m[v]) for t, m in S])
            self.valid_defcon90 = pd.Series(np.exp(o[:, :, idx['defcon']]).mean(0), index=train.index[v])
        return self

    def predict(self, rows):
        r = _fill_fpl_position_flags(rows)
        X, S = self.inp.build(r)
        o = predict_nets(self.nets, X, S)
        use_g = bool(getattr(self, 'goal_fixture_offset', False))
        use_a = bool(getattr(self, 'assist_fixture_offset', False))
        if use_g or use_a:
            gf = self.data.causal_team_gf(r)
            g_off = self._fixture_offset(r, self.beta_goals, gf) if use_g else np.zeros(len(r), dtype=np.float32)
            a_off = self._fixture_offset(r, self.beta_assists, gf) if use_a else np.zeros(len(r), dtype=np.float32)
        else:
            g_off = np.zeros(len(r), dtype=np.float32)
            a_off = np.zeros(len(r), dtype=np.float32)
        out = pd.DataFrame(index=rows.index)
        for i, name in enumerate(self.tasks):
            if name == 'bps':
                out['bps90'] = o[:, :, i].mean(0) * 10
            elif name == 'goals':
                out['goals90'] = np.exp(o[:, :, i] + g_off[None, :]).mean(0)
            elif name == 'assists':
                out['assists90'] = np.exp(o[:, :, i] + a_off[None, :]).mean(0)
            else:
                out[f'{name}90'] = np.exp(o[:, :, i]).mean(0)
        return out


class TeamNet:
    def __init__(self, data, cfg, length=20):
        self.cfg, self.inp = cfg, Inputs(data, TEAM_STATIC, dict(team=length), kind='team')

    @staticmethod
    def _offset(frame):
        """Log matchup prior blending 30/90 strength and opponent-adjusted Elo."""
        p = pd.to_numeric(frame.get('prior_lambda', pd.Series(1.36, index=frame.index)),
                          errors='coerce').fillna(1.36).clip(0.3, 4.0)
        e = pd.to_numeric(frame.get('elo_lambda', p), errors='coerce').fillna(p).clip(0.3, 4.0)
        return (0.5 * np.log(p) + 0.5 * np.log(e)).to_numpy(np.float32)

    def fit(self, team_train):
        f = team_train[team_train['goals_conceded'].notna()].sort_values('forecast_time', kind='stable')
        X, S = self.inp.build(f, fit=True)
        T = np.column_stack([f['goals_conceded'].to_numpy(), self._offset(f)]).astype(np.float32)
        cfg = {'dropout': 0.3, 'wd': 1e-3, **self.cfg, 'n_out': 1, 'bias_init': [0.0]}
        self.nets = train_net(X, S, T, lambda o, t: poisson_dev(o[:, 0] + t[:, 1], t[:, 0]),
                              cfg, valid_split(f), 'team')[0]
        return self

    def predict(self, rows):
        X, S = self.inp.build(rows)
        pred = np.exp(predict_nets(self.nets, X, S)[:, :, 0] + self._offset(rows)).mean(0)
        return np.clip(pred, 0.2, 5.5)


DEFCON_REGIME_SEASON = '2025/2026'


def compute_defcon_regime_scale(train: pd.DataFrame,
                                regime_season: str = DEFCON_REGIME_SEASON,
                                min_total_rows: int = 400,
                                min_pos_rows: int = 150) -> dict[str, float]:
    """Strictly causal post-2025/26 DEF/MID DefCon counting-scale calibration.

    Opta/FotMob clearances jumped ~40% from 2025/26 (lifting DEF CBIT from
    6.53 in 2023/24 to 7.53-7.61) while MID recoveries fell ~17%. Keeping
    2023/24-2024/25 in EventNet preserves multi-season sample size for pattern
    learning, while scaling the refitted rate by the strictly in-train
    post-regime/all-window per-minute ratio eliminates the downward DEF bias
    without leaking holdout outcomes.
    """
    scales = {'DEF': 1.0, 'MID': 1.0}
    if 'season' not in train or 'defcon' not in train or 'minutes' not in train:
        return scales
    seasons = train['season'].astype(str)
    base_mask = (
        (seasons >= DefconModel.TRAIN_FROM_SEASON)
        & DefconModel._eligible(train)
        & train['defcon'].notna()
        & (pd.to_numeric(train['minutes'], errors='coerce').fillna(0) >= 60)
    )
    tr_all = train.loc[base_mask]
    tr_reg = tr_all[tr_all['season'].astype(str) >= regime_season]
    if len(tr_reg) < min_total_rows:
        return scales
    pos_all = tr_all['defcon_position'].astype('string').str.upper()
    pos_reg = tr_reg['defcon_position'].astype('string').str.upper()
    for pos in ('DEF', 'MID'):
        a_sub = tr_all[pos_all.eq(pos)]
        r_sub = tr_reg[pos_reg.eq(pos)]
        if len(r_sub) < min_pos_rows or len(a_sub) < min_pos_rows:
            continue
        r_mins = float(pd.to_numeric(r_sub['minutes'], errors='coerce').sum())
        a_mins = float(pd.to_numeric(a_sub['minutes'], errors='coerce').sum())
        if r_mins <= 0 or a_mins <= 0:
            continue
        rate_reg = float(pd.to_numeric(r_sub['defcon'], errors='coerce').sum()) / r_mins
        rate_all = float(pd.to_numeric(a_sub['defcon'], errors='coerce').sum()) / a_mins
        if rate_all > 0:
            scales[pos] = float(np.clip(rate_reg / rate_all, 0.85, 1.20))
    return scales


def defcon_r(defcon90, rows):
    """NB r by method of moments on 60+ minute DEF/MID rows, at actual minutes."""
    rows = rows[DefconModel._eligible(rows) & rows['defcon'].notna() & (rows['minutes'] >= 60)]
    if 'season' in rows:
        recent = rows[rows['season'].astype(str) >= DefconModel.TRAIN_FROM_SEASON]
        if len(recent) >= 2:
            rows = recent
    if len(rows) < 2:
        return None
    mu = np.maximum(defcon90.loc[rows.index].to_numpy() * rows['minutes'].to_numpy() / 90, .01)
    y = rows['defcon'].to_numpy()
    phi = np.sum((y - mu) ** 2 / mu) / (len(y) - 1)
    return float(mu.mean() / (phi - 1)) if phi > 1 else None


# ---------------------------------------------------------------- system
GRU = {'kind': 'gru', 'layers': 1}
MINUTES_CFG = {'seeds': 5, 'lr': 3e-4, 'dropout': 0.3, 'wd': 1e-3, 'refit': True, **GRU}
MINUTES_SPEC = {'app': 20, 'cal': 20, 'ple': 8, 'squad': 30, 'wide': True, 'rest': True, 'matchup': True}
GRID_CFG = {'seeds': 3, 'lr': 3e-4, 'dropout': 0.3, 'wd': 1e-3, 'refit': True}
GRID_SPEC = {'app': 20, 'cal': 20, 'squad': 30, 'ple': 8, 'rest': True}
EVENT_CFG = {'seeds': 3, 'lr': 3e-4, 'refit': True}
EVENT_PLE = {'app': 20, 'cal': 10, 'team': 10, 'ple': 16, 'matchup': True}
EVENT_RAW = {'app': 20, 'cal': 10, 'team': 10, 'matchup': True}
# Dedicated goals-head recipe: focused attacking features, longer 35-match
# appearance history, masked mean-pooling (avoids over-reacting to the single
# latest match), 99.9% upper clip (avoids capping elite outliers like Haaland's
# lifetime xG/90), stronger regularization, and 5 seeds.
EVENT_GOALS_CFG = {'seeds': 5, 'lr': 3e-4, 'dropout': 0.30, 'wd': 1e-3, 'refit': True, 'pool': 'mean'}
EVENT_GOALS_SPEC = {'app': 35, 'cal': 10, 'team': 10, 'ple': 8, 'matchup': True, 'hi_pct': 99.9}
# Short-horizon GRU recency head for open-play goals (captures role/form shifts
# without over-reacting, blended 0.20 alongside 0.40 e_goals + 0.40 e_single).
EVENT_GOALS_REC_CFG = {'seeds': 5, 'lr': 3e-4, 'dropout': 0.30, 'wd': 1e-3, 'refit': True, **GRU}
EVENT_GOALS_REC_SPEC = {'app': 15, 'cal': 10, 'team': 10, 'ple': 8, 'matchup': True, 'hi_pct': 99.9}
# Dedicated assists head (5 seeds, 25-match mean pool, ASSISTS_STATIC, 99.9% clip,
# blended 50/50 with e_multi, both using the causal fixture exposure offset).
EVENT_ASSISTS_CFG = {'seeds': 5, 'lr': 3e-4, 'dropout': 0.30, 'wd': 1e-3, 'refit': True, 'pool': 'mean'}
EVENT_ASSISTS_SPEC = {'app': 25, 'cal': 10, 'team': 10, 'ple': 8, 'matchup': True, 'hi_pct': 99.9}
# Dedicated baseline-BPS head (5 seeds, PLE=8, dropout=0.30, wd=1e-3):
# isolates BPS regression from goal/assist/defcon multi-task interference.
BPS_NET_CFG = {'seeds': 5, 'lr': 3e-4, 'dropout': 0.30, 'wd': 1e-3, 'refit': True}
BPS_NET_SPEC = {'app': 20, 'cal': 10, 'team': 10, 'ple': 8, 'matchup': True}


class _RowCache:
    """Memoises per-row network outputs keyed on the row's identity and inputs, so
    the many adapter calls per frame (and per row subset) run each net once."""

    def __init__(self, fn, cols):
        self.fn, self.cols, self.store = fn, cols, {}

    def __call__(self, frame):
        cols = [c for c in self.cols if c in frame]
        keys = pd.util.hash_pandas_object(frame[cols], index=False).to_numpy()
        todo = np.array([k not in self.store for k in keys])
        if todo.any():
            sub = frame[todo]
            out = self.fn(sub)
            for k, row in zip(keys[todo], out):
                self.store[k] = row
        return np.stack([self.store[k] for k in keys])


class NeuralSystem:
    def __init__(self, n_sims=5000, verbose=True):
        self.n_sims, self.verbose = n_sims, verbose

    def fit(self, df, train, teams):
        """``df`` is the full feature frame (history pools are cut at deadlines);
        ``train`` the appearance rows to fit on; ``teams`` the prepared team-sides,
        of which those with a match in ``train`` are fitted."""
        t0 = time.time()
        _device()
        d = self.data = Data(df, teams)
        self.minutes = MinutesNet(d, MINUTES_CFG, MINUTES_SPEC).fit(train)
        self.grid = GridMinutesNet(d, GRID_CFG, GRID_SPEC).fit(train)
        self.e_single = EventNet(d, EVENT_CFG, EVENT_PLE, non_penalty_goals=True,
                                 goal_fixture_offset=True).fit(train)
        self.e_multi = EventNet(d, EVENT_CFG, EVENT_RAW,
                                assist_fixture_offset=True).fit(train)
        self.e_goals = EventNet(d, EVENT_GOALS_CFG, EVENT_GOALS_SPEC, ['goals'],
                                static_cols=NP_GOALS_STATIC, non_penalty_goals=True,
                                goal_fixture_offset=True).fit(train)
        self.e_goals_rec = EventNet(d, EVENT_GOALS_REC_CFG, EVENT_GOALS_REC_SPEC, ['goals'],
                                    static_cols=NP_GOALS_STATIC, non_penalty_goals=True,
                                    goal_fixture_offset=True).fit(train)
        self.e_assists = EventNet(d, EVENT_ASSISTS_CFG, EVENT_ASSISTS_SPEC, ['assists'],
                                  static_cols=ASSISTS_STATIC, goals_xg_alpha=0.0,
                                  assist_fixture_offset=True).fit(train)
        self.e_bps = EventNet(d, BPS_NET_CFG, BPS_NET_SPEC, ['bps'],
                              goals_xg_alpha=0.0).fit(train)
        self.e_defcon = EventNet(d, EVENT_CFG, EVENT_PLE, ['defcon']).fit(train)
        self.e_saves = EventNet(d, {'seeds': 5, 'lr': 3e-4}, EVENT_RAW, ['saves']).fit(train)
        teams_train = d.teams[d.teams['match_id'].isin(train['match_id'])]
        self.team = TeamNet(d, {'seeds': 10, 'lr': 3e-4}, 20).fit(teams_train)
        self.penalty_model = fit_causal_penalty_model(train, teams_train)
        # Strictly causal post-2025/26 Opta counting-regime scale for DEF/MID
        self.defcon_regime_scale = compute_defcon_regime_scale(train)
        # Dispersion of the averaged defcon rate, from early-stopped nets only.
        rate = (self.e_defcon.valid_defcon90 + self.e_single.valid_defcon90) / 2
        self.dispersion_r = defcon_r(rate, train.loc[rate.index])
        self.p60_given_start = 0.90  # MinutesModel's value without a 'started' column
        self.training_rows = len(train)
        if self.verbose:
            print(f'Neural system trained in {time.time() - t0:.0f}s '
                  f'(defcon r {self.dispersion_r}, regime scale '
                  f'DEF={self.defcon_regime_scale["DEF"]:.3f} '
                  f'MID={self.defcon_regime_scale["MID"]:.3f}, '
                  f'beta_g FWD={self.e_goals.beta_goals["FWD"]:.2f} '
                  f'DEF={self.e_goals.beta_goals["DEF"]:.2f}, '
                  f'pen a0={self.penalty_model["a0"]:.4f} b1={self.penalty_model["b1"]:.2f})',
                  flush=True)
        keys = ['player_id', 'match_id', 'team', 'opponent', 'forecast_time',
                'fpl_position', 'defcon_position', 'pred_team_goals']
        self._heads = _RowCache(self._compute_heads,
                                list(dict.fromkeys(keys + PLAYER_STATIC + GOALS_STATIC
                                                   + NP_GOALS_STATIC + ASSISTS_STATIC)))
        self._mins = _RowCache(self._compute_minutes, keys + list(dict.fromkeys(PLAYER_STATIC + GRID_STATIC)))
        return self

    def _compute_heads(self, frame):
        self.data.augment_unused(frame)
        s, m, g, dc, sv = (e.predict(frame) for e in
                           (self.e_single, self.e_multi, self.e_goals, self.e_defcon, self.e_saves))
        bps90 = self.e_bps.predict(frame)['bps90'] if hasattr(self, 'e_bps') else m['bps90']
        if hasattr(self, 'e_goals_rec'):
            gr = self.e_goals_rec.predict(frame)['goals90']
            np_goals90 = 0.40 * g['goals90'] + 0.40 * s['goals90'] + 0.20 * gr
        else:
            np_goals90 = 0.50 * (g['goals90'] + s['goals90'])
        if hasattr(self, 'e_assists'):
            ast = self.e_assists.predict(frame)['assists90']
            assists90 = 0.50 * m['assists90'] + 0.50 * ast
        else:
            assists90 = m['assists90']
        defcon90 = (dc['defcon90'] + s['defcon90']) / 2
        scales = getattr(self, 'defcon_regime_scale', None)
        if scales and (scales.get('DEF', 1.0) != 1.0 or scales.get('MID', 1.0) != 1.0):
            dc_pos = frame.get(
                'defcon_position', pd.Series('', index=frame.index, dtype='string')
            ).astype('string').str.upper().fillna('').to_numpy()
            mult = np.where(
                dc_pos == 'DEF', scales.get('DEF', 1.0),
                np.where(dc_pos == 'MID', scales.get('MID', 1.0), 1.0),
            )
            defcon90 = defcon90 * mult
        return np.column_stack([np_goals90, assists90,
                                defcon90, sv['saves90'],
                                m['fouls90'], m['yellow90'], bps90])

    def _compute_minutes(self, frame):
        self.data.augment_unused(frame)
        p60, start, sub = self.minutes.predict(frame)
        pr = self.grid.predict(frame)
        p60_grid = pr[:, 2] / np.maximum(pr[:, 1] + pr[:, 2], 1e-6)
        return np.column_stack([(p60 + p60_grid) / 2, start, sub, 1 - pr[:, 0]])

    def heads(self, frame, name):
        return self._heads(frame)[:, ['goals', 'assists', 'defcon', 'saves', 'fouls',
                                      'yellow', 'bps'].index(name)]

    def minutes_part(self, frame, name):
        return self._mins(frame)[:, ['p60', 'start', 'sub', 'appear'].index(name)]

    def models(self):
        """Adapters with the interfaces the pipeline calls on its fitted models."""
        return {'minutes': NeuralMinutes(self), 'goals': NeuralCount(self, 'goals'),
                'assists': NeuralCount(self, 'assists'), 'defcon': NeuralDefcon(self),
                'saves': NeuralSaves(self), 'cards': NeuralCards(self),
                'bonus': NeuralBonus(self), 'clean_sheet': NeuralTeam(self)}


class _Part:
    def __init__(self, fn):
        self.fn = fn

    def predict(self, df):
        return self.fn(df)

    predict_proba = predict


class NeuralMinutes(MinutesModel):
    """MinutesModel's lineup blending, availability and keeper cap, over neural parts."""

    def __init__(self, system):
        self.system = system
        self.is_fitted = self.appear_is_fitted = True
        self.p60_given_start = system.p60_given_start
        self.selected_features = None
        part = lambda name: _Part(lambda df: system.minutes_part(df, name))
        self.classifier, self.starter_model = part('p60'), part('start')
        self.sub_model, self.appear_model = part('sub'), part('appear')
        self.appearance_training_rows = None


class NeuralCount:
    is_fitted = True

    def __init__(self, system, name):
        self.system, self.name, self.TARGET = system, name, name
        self.penalty_model = getattr(system, 'penalty_model', None) if name == 'goals' else None
        self.is_non_penalty_goals = (name == 'goals') and (self.penalty_model is not None)

    def predict_per90(self, df):
        return self.system.heads(df, self.name)

    def predict(self, df):
        out = self.system.heads(df, self.name) * df['pred_minutes'].to_numpy() / 90
        if self.name == 'defcon':
            out = np.where(DefconModel._eligible(df).to_numpy(), out, 0.)
        return out


class NeuralDefcon(NeuralCount):
    predict_threshold_prob = DefconModel.predict_threshold_prob

    def __init__(self, system):
        super().__init__(system, 'defcon')
        self.dispersion_r = system.dispersion_r


class NeuralSaves:
    is_fitted, TARGET = True, 'saves_per90'

    def __init__(self, system):
        self.system = system

    def predict_per90(self, df):
        return np.clip(self.system.heads(df, 'saves'), 0, 12.)

    def predict_expected_saves(self, df, pred_minutes):
        return self.predict_per90(df) * np.asarray(pred_minutes) / 90


class NeuralCards:
    is_fitted, TARGET = True, 'yellow_cards'

    def __init__(self, system):
        self.system = system

    def predict_yellow_prob(self, df, pred_minutes):
        return 1 - np.exp(-self.system.heads(df, 'yellow') * np.asarray(pred_minutes) / 90)

    def predict_red_prob(self, df, pred_minutes):
        fouls = np.clip(self.system.heads(df, 'fouls'), 0, 6)
        return fouls * np.asarray(pred_minutes) / 90 * RED_PER_FOUL


class NeuralBonus(BonusModel):
    def __init__(self, system):
        super().__init__(n_simulations=system.n_sims)
        self.baseline_model = _Part(lambda df: system.heads(df, 'bps'))
        self.is_fitted = True


class NeuralTeam:
    is_fitted = True

    def __init__(self, system):
        self.system = system

    def prepare_team_features(self, *a, **k):
        return CleanSheetModel().prepare_team_features(*a, **k)

    def predict_goals_against(self, rows):
        rows = rows.assign(_team=rows['team'].map(normalize_team_name),
                           _opp=rows['opponent'].map(normalize_team_name))
        self.system.data.register_teams(rows)
        return self.system.team.predict(rows)
