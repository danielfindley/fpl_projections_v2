"""Goals Against model (team-level) - predicts expected goals conceded per match.
Uses Poisson distribution to derive clean sheet probability and 2+ conceded probability.
"""
from ..features import ManagerFeatureMixin, chronological_frame, prior_stat
import pandas as pd
import numpy as np
import xgboost as xgb
from scipy.stats import poisson
from sklearn.metrics import mean_absolute_error

from ..features import (TEAM_NAME_MAP, TEAM_ROLL_MIN_PERIODS, SEASON_STAT_WINDOW,
                        SEASON_STAT_MIN_GAMES, promoted_team_seasons)


class CleanSheetModel(ManagerFeatureMixin):
    """Predicts expected goals against per match, then derives:
    - P(clean sheet) = P(goals_against = 0) via Poisson
    - P(2+ conceded) = 1 - P(goals_against <= 1) via Poisson

    Uses raw Poisson probabilities (no calibration needed since
    the count:poisson objective directly predicts lambda).
    """

    FEATURES = [
        # Interaction features
        'xga_x_opp_xg_roll1', 'xga_x_opp_xg_roll2', 'xga_x_opp_xg_roll3',
        'xga_x_opp_xg_roll5', 'xga_x_opp_xg_roll7', 'xga_x_opp_xg_roll10',
        'def_actions_x_opp_shots_roll1', 'def_actions_x_opp_shots_roll2', 'def_actions_x_opp_shots_roll3',
        'def_actions_x_opp_shots_roll5', 'def_actions_x_opp_shots_roll7', 'def_actions_x_opp_shots_roll10',

        # Ratio features (team defensive strength relative to opponent)
        'xga_div_opp_xg_roll1', 'xga_div_opp_xg_roll2', 'xga_div_opp_xg_roll3',
        'xga_div_opp_xg_roll5', 'xga_div_opp_xg_roll7', 'xga_div_opp_xg_roll10',

        # Team defensive history
        'team_xga_roll1', 'team_xga_roll2', 'team_xga_roll3', 'team_xga_roll5', 'team_xga_roll7', 'team_xga_roll10', 'team_xga_roll30',
        'team_conceded_roll1', 'team_conceded_roll2', 'team_conceded_roll3', 'team_conceded_roll5', 'team_conceded_roll7', 'team_conceded_roll10', 'team_conceded_roll30',
        'team_cs_roll1', 'team_cs_roll2', 'team_cs_roll3', 'team_cs_roll5', 'team_cs_roll7', 'team_cs_roll10', 'team_cs_roll30',
        'team_xga_ewm',

        # Team identity proxy (season-to-date defensive level)
        'season_cs_rate', 'season_xga_per_game',

        # Home/away split season stats (stronger team identity)
        'ha_season_xga', 'ha_season_cs_rate',

        # Team defensive quality aggregates
        'team_def_actions_roll1', 'team_def_actions_roll2', 'team_def_actions_roll3', 'team_def_actions_roll5', 'team_def_actions_roll7', 'team_def_actions_roll10',
        'team_clearances_roll1', 'team_clearances_roll2', 'team_clearances_roll3', 'team_clearances_roll5', 'team_clearances_roll7', 'team_clearances_roll10',
        'team_shots_faced_roll1', 'team_shots_faced_roll2', 'team_shots_faced_roll3', 'team_shots_faced_roll5', 'team_shots_faced_roll7', 'team_shots_faced_roll10',

        # Team possession proxy
        'team_passes_roll1', 'team_passes_roll2', 'team_passes_roll3', 'team_passes_roll5', 'team_passes_roll7', 'team_passes_roll10',
        'team_touches_roll1', 'team_touches_roll2', 'team_touches_roll3', 'team_touches_roll5', 'team_touches_roll7', 'team_touches_roll10',

        # Opponent attacking quality
        'opp_xg_roll1', 'opp_xg_roll2', 'opp_xg_roll3', 'opp_xg_roll5', 'opp_xg_roll7', 'opp_xg_roll10',
        'opp_key_passes_roll1', 'opp_key_passes_roll2', 'opp_key_passes_roll3', 'opp_key_passes_roll5', 'opp_key_passes_roll7', 'opp_key_passes_roll10',
        'opp_shots_ot_roll1', 'opp_shots_ot_roll2', 'opp_shots_ot_roll3', 'opp_shots_ot_roll5', 'opp_shots_ot_roll7', 'opp_shots_ot_roll10',

        # Opponent identity proxy (season-to-date attacking level)
        'opp_season_goals_per_game', 'opp_season_xg_per_game',

        # Opponent home/away split (away teams score differently)
        'opp_ha_season_goals', 'opp_ha_season_xg',

        # Home advantage interaction
        'home_x_team_xga_roll10',
        'home_x_season_cs_rate',

        # Match context
        'is_home',

        # Manager embeddings (8-dim PCA over rolling-20-prior manager stats)
        'manager_emb_0', 'manager_emb_1', 'manager_emb_2', 'manager_emb_3',
        'manager_emb_4', 'manager_emb_5', 'manager_emb_6', 'manager_emb_7',
    ]

    TARGET = 'goals_conceded'

    # Blend promoted-club priors into the first five completed matches, then
    # rely entirely on the club's own Premier League evidence. This is separate
    # from TEAM_ROLL_MIN_PERIODS: rolling features can be numerically available
    # after three matches without yet being a stable team identity.
    PROMOTED_PRIOR_GAMES = 5
    GOALS_ATTACK_WEIGHT = 0.5
    PRIOR_MATCH_WINDOW = 30
    LONG_TERM_PRIOR_WINDOW = 90
    RECENT_PRIOR_WEIGHT = 0.5
    LEAGUE_VENUE_WINDOW = 380
    LEAGUE_HOME_XG_FALLBACK = 1.50
    LEAGUE_AWAY_XG_FALLBACK = 1.15
    PRIOR_LAMBDA_MIN = 0.3
    PRIOR_LAMBDA_MAX = 4.0

    def __init__(self, **xgb_params):
        # Extract selected_features if provided (from tuning)
        self.selected_features = xgb_params.pop('selected_features', None)

        default_params = {
            'n_estimators': 300,
            'max_depth': 3,
            'learning_rate': 0.02,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.7,
            'reg_alpha': 2.0,
            'reg_lambda': 5.0,
            'random_state': 42,
            'objective': 'count:poisson',
        }
        default_params.update(xgb_params)
        self.model = xgb.XGBRegressor(**default_params)
        self.is_fitted = False

    @property
    def features_to_use(self):
        """Return selected features if available, otherwise all FEATURES."""
        return self.selected_features if self.selected_features else self.FEATURES

    @staticmethod
    def _normalize_name(name):
        """Normalize team name for consistent matching."""
        if pd.isna(name):
            return ''
        # 'team' comes from player_stats, 'opponent' from fixtures, and the two
        # spell Bournemouth and Brighton differently.
        name = TEAM_NAME_MAP.get(str(name).strip(), name)
        return str(name).lower().replace(' ', '_').replace("'", "").strip()

    def prepare_team_features(self, df: pd.DataFrame,
                              prediction_fixtures: pd.DataFrame = None) -> pd.DataFrame:
        """Aggregate player data to team-match level and compute team features.

        ``prediction_fixtures`` optionally adds empty future team-match rows before
        rolling features are calculated. Because every rolling calculation shifts
        by one match, those rows provide the true pre-fixture feature state and
        include the most recently completed match without leaking future results.
        """
        df = chronological_frame(df)
        if 'match_id' not in df:
            pair = df.apply(lambda r: '|'.join(sorted([str(r['team']), str(r['opponent'])])), axis=1)
            df['match_id'] = df['season'].astype(str) + ':' + df['gameweek'].astype(str) + ':' + pair
        df['team_norm'] = df['team'].apply(self._normalize_name)
        df['opponent_norm'] = df['opponent'].apply(self._normalize_name)

        # Ensure numeric for aggregate columns
        for col in ['tackles', 'interceptions', 'clearances', 'blocks',
                     'saves', 'xgot_faced', 'accurate_passes', 'touches',
                     'key_passes', 'shots_on_target']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            else:
                df[col] = 0

        # Ensure own_goal column exists
        if 'own_goal' not in df.columns:
            df['own_goal'] = 0

        # Manager embedding columns: constant per team-match, take first
        _mgr_emb_cols = [f'manager_emb_{i}' for i in range(8)] + [c for c in df if c.startswith('manager_raw_') or c == 'manager_prior_games']
        for c in _mgr_emb_cols:
            if c not in df.columns:
                df[c] = 0.0

        # Aggregate to team-match level
        agg_kwargs = dict(
            goals=('goals', 'sum'),
            own_goals=('own_goal', 'sum'),
            xg=('xg', 'sum'),
            team=('team', 'first'),
            opponent=('opponent', 'first'),
            tackles=('tackles', 'sum'),
            interceptions=('interceptions', 'sum'),
            clearances=('clearances', 'sum'),
            blocks=('blocks', 'sum'),
            saves=('saves', 'sum'),
            xgot_faced=('xgot_faced', 'sum'),
            accurate_passes=('accurate_passes', 'sum'),
            touches=('touches', 'sum'),
            key_passes=('key_passes', 'sum'),
            shots_on_target=('shots_on_target', 'sum'),
        )
        for c in ['match_date', 'forecast_time', 'result_time']:
            agg_kwargs[c] = (c, 'min')
        for c in _mgr_emb_cols:
            agg_kwargs[c] = (c, 'first')
        team_match = df.groupby(['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id', 'is_home']).agg(
            **agg_kwargs
        ).reset_index()
        team_match['_is_prediction'] = False

        if prediction_fixtures is not None and len(prediction_fixtures) > 0:
            required = ['team', 'opponent', 'season', 'gameweek', 'is_home']
            missing = [c for c in required if c not in prediction_fixtures.columns]
            if missing:
                raise ValueError(f"prediction_fixtures missing columns: {missing}")

            future = chronological_frame(prediction_fixtures)
            if 'match_id' not in future:
                pair = future.apply(lambda r: '|'.join(sorted([str(r['team']), str(r['opponent'])])), axis=1)
                future['match_id'] = future['season'].astype(str) + ':' + future['gameweek'].astype(str) + ':' + pair
            future['team_norm'] = future['team'].apply(self._normalize_name)
            future['opponent_norm'] = future['opponent'].apply(self._normalize_name)
            fixture_key = ['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id', 'is_home']
            future = future.drop_duplicates(subset=fixture_key, keep='first')

            # Do not duplicate a fixture if this method is deliberately used on a
            # gameweek that has already been added to the results data.
            existing_keys = pd.MultiIndex.from_frame(team_match[fixture_key])
            future_keys = pd.MultiIndex.from_frame(future[fixture_key])
            future = future.loc[~future_keys.isin(existing_keys)].copy()

            if len(future) > 0:
                future_team_match = future[fixture_key + ['team', 'opponent', 'match_date', 'forecast_time', 'result_time']].copy()
                for c in ['goals', 'xg', 'tackles', 'interceptions', 'clearances',
                          'blocks', 'saves', 'xgot_faced', 'accurate_passes',
                          'touches', 'key_passes', 'shots_on_target']:
                    future_team_match[c] = np.nan
                future_team_match['own_goals'] = 0.0
                for c in _mgr_emb_cols:
                    future_team_match[c] = pd.to_numeric(
                        future[c], errors='coerce'
                    ) if c in future.columns else 0.0
                future_team_match['_is_prediction'] = True
                team_match = pd.concat(
                    [team_match, future_team_match], ignore_index=True, sort=False
                )

        # Goals conceded = opponent's player goals + this team's own goals
        # Match on both sides of the fixture so DGWs cannot create a cartesian join.
        opp_goals = team_match[[
            'team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id', 'goals', 'xg'
        ]].copy()
        opp_goals = opp_goals.rename(columns={
            'team_norm': 'opponent_norm',
            'opponent_norm': 'team_norm',
            'goals': 'opp_goals',
            'xg': 'xga'
        })
        team_match = team_match.merge(
            opp_goals,
            on=['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id'],
            how='left'
        )
        team_match['goals_conceded'] = team_match['opp_goals'] + team_match['own_goals']

        team_match['clean_sheet'] = (team_match['goals_conceded'] == 0).astype(int)
        team_match.loc[team_match['_is_prediction'], 'clean_sheet'] = np.nan
        team_match['def_actions'] = (team_match['tackles'] + team_match['interceptions']
                                     + team_match['clearances'] + team_match['blocks'])
        team_match['gk_workload'] = team_match['saves'] + team_match['goals_conceded'].fillna(0)
        team_match = team_match.sort_values(['team_norm', 'match_date'], kind='stable').reset_index(drop=True)

        # --- Rolling features ---
        _TEAM_WINDOWS = [1, 2, 3, 5, 7, 10, 30]
        _PLAYER_WINDOWS = [1, 2, 3, 5, 7, 10]

        def _roll(source_col, prefix, windows):
            for w in windows:
                team_match[f'{prefix}_roll{w}'] = prior_stat(team_match, 'team_norm', source_col, w, min_periods=min(TEAM_ROLL_MIN_PERIODS, w))

        # Team defensive
        _roll('goals_conceded', 'team_conceded', _TEAM_WINDOWS)
        _roll('xga', 'team_xga', _TEAM_WINDOWS)
        _roll('xga', 'team_xga', [self.LONG_TERM_PRIOR_WINDOW])
        _roll('clean_sheet', 'team_cs', _TEAM_WINDOWS)

        # Team offensive (needed for opponent lookup at prediction time)
        _roll('goals', 'team_scored', _PLAYER_WINDOWS)
        _roll('xg', 'team_xg_scored', _PLAYER_WINDOWS)
        _roll('goals', 'team_scored', [
            self.PRIOR_MATCH_WINDOW, self.LONG_TERM_PRIOR_WINDOW])
        _roll('xg', 'team_xg_scored', [
            self.PRIOR_MATCH_WINDOW, self.LONG_TERM_PRIOR_WINDOW])

        # EWMA for xGA (reacts faster to form changes than rolling mean)
        team_match['team_xga_ewm'] = prior_stat(team_match, 'team_norm', 'xga', span=5)

        # Defensive quality aggregates
        _roll('def_actions', 'team_def_actions', _PLAYER_WINDOWS)
        _roll('clearances', 'team_clearances', _PLAYER_WINDOWS)
        _roll('gk_workload', 'team_shots_faced', _PLAYER_WINDOWS)

        # Possession proxy
        _roll('accurate_passes', 'team_passes', _PLAYER_WINDOWS)
        _roll('touches', 'team_touches', _PLAYER_WINDOWS)

        # --- Team identity features: rolling ACROSS seasons, not season-to-date ---
        # Carrying last season's form is the point: in August a season-to-date mean
        # is a single match. Promoted clubs are masked below and never reach here
        # with real values.
        _n_season = prior_stat(team_match.assign(_one=1), ['team_norm', 'season'], '_one', aggregation='sum').fillna(0)
        _use_std = (_n_season >= SEASON_STAT_MIN_GAMES).values

        def _identity(frame, col, n_season):
            """Season-to-date once the club has enough games this season, else a
            cross-season rolling window so last season's form carries in August."""
            std = prior_stat(frame, ['team_norm', 'season'], col)
            roll = prior_stat(frame, 'team_norm', col, SEASON_STAT_WINDOW, min_periods=TEAM_ROLL_MIN_PERIODS)
            return np.where((n_season >= SEASON_STAT_MIN_GAMES).values, std, roll)

        team_match['season_cs_rate'] = _identity(team_match, 'clean_sheet', _n_season)
        team_match['season_xga_per_game'] = _identity(team_match, 'xga', _n_season)

        # --- Opponent attacking stats (looked up via team_norm -> opponent_norm) ---
        opp_offense = team_match[['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id',
                                   'goals', 'xg', 'key_passes', 'shots_on_target', 'match_date', 'forecast_time', 'result_time']].copy()
        for col, pfx in [('goals', 'opp_scored'), ('xg', 'opp_xg'),
                          ('key_passes', 'opp_key_passes'), ('shots_on_target', 'opp_shots_ot')]:
            windows = list(_PLAYER_WINDOWS)
            if col in ('goals', 'xg'):
                windows.extend([
                    self.PRIOR_MATCH_WINDOW, self.LONG_TERM_PRIOR_WINDOW])
            for w in windows:
                opp_offense[f'{pfx}_roll{w}'] = prior_stat(opp_offense, 'team_norm', col, w, min_periods=min(TEAM_ROLL_MIN_PERIODS, w))

        # Opponent scoring identity, rolling across seasons. This is the term that
        # zeroes prior_lambda when a club blanks, so it must not be a one-match mean.
        _opp_n_season = prior_stat(opp_offense.assign(_one=1), ['team_norm', 'season'], '_one', aggregation='sum').fillna(0)
        opp_offense['opp_season_goals_per_game'] = _identity(opp_offense, 'goals', _opp_n_season)
        opp_offense['opp_season_xg_per_game'] = _identity(opp_offense, 'xg', _opp_n_season)
        # Promoted-team blending needs genuine current-season evidence from the
        # first match; the general identity feature deliberately waits longer.
        for _source in ('goals', 'xg'):
            opp_offense[f'_opp_current_season_{_source}'] = prior_stat(opp_offense, ['team_norm', 'season'], _source)

        opp_roll_cols = [c for c in opp_offense.columns
                         if any(c.startswith(p) for p in ['opp_scored_roll', 'opp_xg_roll',
                                                          'opp_key_passes_roll', 'opp_shots_ot_roll',
                                                          'opp_season_'])]
        opp_current_cols = [
            '_opp_current_season_goals', '_opp_current_season_xg'
        ]
        opp_lookup = opp_offense[[
            'team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id'
        ] + opp_roll_cols + opp_current_cols].copy()
        opp_lookup = opp_lookup.rename(columns={
            'team_norm': 'opponent_norm', 'opponent_norm': 'team_norm'
        })
        team_match = team_match.merge(
            opp_lookup,
            on=['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id'],
            how='left'
        )

        # --- League-average fallbacks for unknown teams ---
        # Aggregates are NaN until a club has TEAM_ROLL_MIN_PERIODS games (and for
        # newly promoted clubs with no PL history at all). _prepare_X ends in a
        # blanket fillna(0), which would read as "concedes 0.0 per game" -- better
        # than any real defence. Anchor the unknowns to league average instead.
        _observed = ~team_match['_is_prediction'].fillna(False).astype(bool)
        # Fixed cold-start defaults contain no future league outcomes.
        _lg_conceded, _lg_cs, _lg_xg = 1.3, 0.25, 1.3

        # Newly promoted clubs need a real prior while their current-season sample
        # is still small. Blend continuously over five completed matches instead
        # of switching abruptly as soon as rolling features become available.
        # Priors use early-season promoted clubs from PRIOR seasons, so every
        # training row remains leakage-safe.
        _promoted = promoted_team_seasons(team_match)
        team_match['_prior_games'] = prior_stat(team_match.assign(_one=1), ['team_norm', 'season'], '_one', aggregation='sum').fillna(0)
        team_match['_promoted_prior_weight'] = pd.Series([
            max(0.0, 1.0 - float(g) / self.PROMOTED_PRIOR_GAMES)
            if (t, sn) in _promoted else 0.0
            for t, sn, g in zip(team_match['team_norm'], team_match['season'],
                                team_match['_prior_games'])
        ], index=team_match.index)
        _opp_prior_lookup = team_match[[
            'team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id',
            '_promoted_prior_weight'
        ]].rename(columns={
            'team_norm': 'opponent_norm', 'opponent_norm': 'team_norm',
            '_promoted_prior_weight': '_opp_promoted_prior_weight'
        })
        team_match = team_match.merge(
            _opp_prior_lookup,
            on=['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id'],
            how='left'
        )
        _prior_weight = team_match['_promoted_prior_weight'].fillna(0.0).clip(0.0, 1.0)
        _opp_prior_weight = team_match['_opp_promoted_prior_weight'].fillna(0.0).clip(0.0, 1.0)
        _cold = _prior_weight.gt(0.0)
        _opp_cold = _opp_prior_weight.gt(0.0)

        _source_defaults = {
            'goals_conceded': 1.3, 'xga': 1.3, 'clean_sheet': 0.25,
            'goals': 1.3, 'xg': 1.3, 'def_actions': 50.0,
            'clearances': 20.0, 'gk_workload': 5.0,
            'accurate_passes': 350.0, 'touches': 600.0,
            'key_passes': 9.0, 'shots_on_target': 4.0,
        }
        _gw_num = pd.to_numeric(team_match['gameweek'], errors='coerce')
        _is_promoted = pd.Series(
            list(zip(team_match['team_norm'], team_match['season'])),
            index=team_match.index
        ).isin(_promoted)
        _cohort_base = _observed & _is_promoted & (_gw_num <= 10)
        _prior_cache = {}

        def _promoted_prior(source_col):
            """Return row-aligned priors based only on earlier seasons."""
            cache_key = source_col
            if cache_key in _prior_cache:
                return _prior_cache[cache_key]
            result = pd.Series(index=team_match.index, dtype=float)
            for _season in sorted(team_match['season'].dropna().unique()):
                hist = _cohort_base & (team_match['season'] < _season)
                values = pd.to_numeric(
                    team_match.loc[hist, source_col], errors='coerce'
                ).dropna()
                if values.empty:
                    hist = _observed & (team_match['season'] < _season)
                    values = pd.to_numeric(
                        team_match.loc[hist, source_col], errors='coerce'
                    ).dropna()
                value = (values.mean() if not values.empty
                         else _source_defaults[source_col])
                result.loc[team_match['season'].eq(_season)] = value
            result = result.fillna(_source_defaults[source_col])
            _prior_cache[cache_key] = result
            return result

        def _blend_promoted(column, source_col, weight, current=None):
            """Blend observed values with a leakage-safe promoted-team prior."""
            prior = _promoted_prior(source_col)
            observed = pd.to_numeric(
                team_match[column] if current is None else current,
                errors='coerce'
            )
            # If a wider rolling feature is not available yet, the promoted prior
            # remains the best estimate regardless of the nominal blend weight.
            observed = observed.fillna(prior)
            blended = weight * prior + (1.0 - weight) * observed
            mask = weight.gt(0.0)
            team_match.loc[mask, column] = blended.loc[mask]

        _team_sources = {
            'team_conceded_roll': 'goals_conceded',
            'team_xga_roll': 'xga',
            'team_cs_roll': 'clean_sheet',
            'team_scored_roll': 'goals',
            'team_xg_scored_roll': 'xg',
            'team_def_actions_roll': 'def_actions',
            'team_clearances_roll': 'clearances',
            'team_shots_faced_roll': 'gk_workload',
            'team_passes_roll': 'accurate_passes',
            'team_touches_roll': 'touches',
        }
        _opp_sources = {
            'opp_scored_roll': 'goals',
            'opp_xg_roll': 'xg',
            'opp_key_passes_roll': 'key_passes',
            'opp_shots_ot_roll': 'shots_on_target',
        }

        for _prefix, _source in _team_sources.items():
            for _c in [c for c in team_match.columns if c.startswith(_prefix)]:
                _blend_promoted(_c, _source, _prior_weight)
                team_match[_c] = team_match[_c].fillna(_source_defaults[_source])
        for _prefix, _source in _opp_sources.items():
            for _c in [c for c in team_match.columns if c.startswith(_prefix)]:
                _blend_promoted(_c, _source, _opp_prior_weight)
                team_match[_c] = team_match[_c].fillna(_source_defaults[_source])

        _blend_promoted('team_xga_ewm', 'xga', _prior_weight)
        team_match['team_xga_ewm'] = team_match['team_xga_ewm'].fillna(_lg_xg)
        _current_team_xga = prior_stat(team_match, ['team_norm', 'season'], 'xga')
        _current_team_cs = prior_stat(team_match, ['team_norm', 'season'], 'clean_sheet')
        _blend_promoted(
            'season_xga_per_game', 'xga', _prior_weight, _current_team_xga
        )
        _blend_promoted(
            'season_cs_rate', 'clean_sheet', _prior_weight, _current_team_cs
        )
        _blend_promoted(
            'opp_season_goals_per_game', 'goals', _opp_prior_weight,
            team_match['_opp_current_season_goals']
        )
        _blend_promoted(
            'opp_season_xg_per_game', 'xg', _opp_prior_weight,
            team_match['_opp_current_season_xg']
        )

        # Keep the flags and weights: venue splits below use the same transition.
        team_match = team_match.copy()
        team_match['_is_cold'] = _cold.values
        team_match['_is_opp_cold'] = _opp_cold.values
        team_match = team_match.drop(
            columns=['_prior_games'], errors='ignore')
        # Season-to-date is empty for the first TEAM_ROLL_MIN_PERIODS games of every
        # season, so cascade to the club's CROSS-SEASON rolling value before the
        # league mean -- otherwise Arsenal enters every August indistinguishable
        # from a promoted side. For a genuinely new club the rolling value is
        # itself the prior, so it still lands at league average.
        team_match['season_xga_per_game'] = (team_match['season_xga_per_game']
                                             .fillna(team_match['team_xga_roll5'])
                                             .fillna(_lg_conceded))
        team_match['season_cs_rate'] = (team_match['season_cs_rate']
                                        .fillna(team_match['team_cs_roll5'])
                                        .fillna(_lg_cs))
        team_match['opp_season_goals_per_game'] = team_match['opp_season_goals_per_game'].fillna(_lg_conceded)
        team_match['opp_season_xg_per_game'] = team_match['opp_season_xg_per_game'].fillna(_lg_xg)

        team_match = team_match.copy()  # consolidate before adding interaction columns
        # --- Interaction and ratio features (computed for all standard windows) ---
        for w in _PLAYER_WINDOWS:
            team_match[f'xga_x_opp_xg_roll{w}'] = (team_match[f'team_xga_roll{w}'].fillna(0)
                                                     * team_match[f'opp_xg_roll{w}'].fillna(0))
            team_match[f'def_actions_x_opp_shots_roll{w}'] = (team_match[f'team_def_actions_roll{w}'].fillna(0)
                                                               * team_match[f'opp_shots_ot_roll{w}'].fillna(0))
            team_match[f'xga_div_opp_xg_roll{w}'] = (team_match[f'team_xga_roll{w}'].fillna(1.0)
                                                       / (team_match[f'opp_xg_roll{w}'].fillna(1.0) + 0.01))

        # --- Home/away split season stats ---
        # Arsenal's home xGA is much lower than overall; this captures venue-specific identity
        for venue, venue_val in [('home', 1), ('away', 0)]:
            venue_mask = team_match['is_home'] == venue_val
            # Season xGA for this venue only
            team_match[f'{venue}_season_xga'] = np.nan
            team_match[f'{venue}_season_cs_rate'] = np.nan
            for tn, grp in team_match[venue_mask].groupby('team_norm'):
                idx = grp.index
                _vn = prior_stat(grp.assign(_one=1), 'season', '_one', aggregation='sum').fillna(0)
                for _sfx, _src in (('xga', 'xga'), ('cs_rate', 'clean_sheet')):
                    _r = prior_stat(grp, 'team_norm', _src, SEASON_STAT_WINDOW, min_periods=TEAM_ROLL_MIN_PERIODS)
                    _sd = prior_stat(grp, 'season', _src)
                    team_match.loc[idx, f'{venue}_season_{_sfx}'] = np.where(
                        (_vn >= SEASON_STAT_MIN_GAMES).values, _sd, _r)

        # ha_season_xga/cs_rate = the relevant venue's season stat (home stat for home games, away for away)
        team_match['ha_season_xga'] = np.where(
            team_match['is_home'] == 1,
            team_match['home_season_xga'],
            team_match['away_season_xga']
        )
        team_match['ha_season_cs_rate'] = np.where(
            team_match['is_home'] == 1,
            team_match['home_season_cs_rate'],
            team_match['away_season_cs_rate']
        )
        # During the five-match ramp, use the already blended overall identity.
        # Venue splits are too sparse this early (often only one or two matches).
        _cold_rows = team_match['_is_cold'].fillna(False).astype(bool)
        team_match.loc[_cold_rows, 'ha_season_xga'] = team_match.loc[
            _cold_rows, 'season_xga_per_game']
        team_match.loc[_cold_rows, 'ha_season_cs_rate'] = team_match.loc[
            _cold_rows, 'season_cs_rate']

        team_match['ha_season_xga'] = team_match['ha_season_xga'].fillna(team_match['season_xga_per_game'])
        team_match['ha_season_cs_rate'] = team_match['ha_season_cs_rate'].fillna(team_match['season_cs_rate'])
        # Forward-fill venue-specific stats so latest row has both home and away values
        # (otherwise only the venue of the last game has a value)
        for col in ['home_season_xga', 'away_season_xga', 'home_season_cs_rate', 'away_season_cs_rate']:
            team_match[col] = team_match.groupby('team_norm')[col].ffill()

        # --- Opponent home/away split season stats ---
        # How does the opponent perform when they are at the OTHER venue (away goals for our home games)
        for venue, venue_val in [('home', 1), ('away', 0)]:
            venue_mask = team_match['is_home'] == venue_val
            team_match[f'{venue}_season_goals'] = np.nan
            team_match[f'{venue}_season_xg'] = np.nan
            for tn, grp in team_match[venue_mask].groupby('team_norm'):
                idx = grp.index
                _vn = prior_stat(grp.assign(_one=1), 'season', '_one', aggregation='sum').fillna(0)
                for _sfx, _src in (('goals', 'goals'), ('xg', 'xg')):
                    _r = prior_stat(grp, 'team_norm', _src, SEASON_STAT_WINDOW, min_periods=TEAM_ROLL_MIN_PERIODS)
                    _sd = prior_stat(grp, 'season', _src)
                    team_match.loc[idx, f'{venue}_season_{_sfx}'] = np.where(
                        (_vn >= SEASON_STAT_MIN_GAMES).values, _sd, _r)

        # When we're home, use the opponent's away scoring rate and vice versa.
        opp_ha_lookup2 = team_match[['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id',
                                      'away_season_goals', 'away_season_xg',
                                      'home_season_goals', 'home_season_xg']].copy()
        opp_ha_lookup2 = opp_ha_lookup2.rename(columns={
            'team_norm': 'opponent_norm', 'opponent_norm': 'team_norm'
        })
        # When our is_home=1, opponent is away, so use opponent's away_season_goals
        # When our is_home=0, opponent is home, so use opponent's home_season_goals
        team_match = team_match.merge(
            opp_ha_lookup2[['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id',
                            'away_season_goals', 'away_season_xg',
                            'home_season_goals', 'home_season_xg']],
            on=['team_norm', 'opponent_norm', 'season', 'gameweek', 'match_id'], how='left',
            suffixes=('', '_opp')
        )
        team_match['opp_ha_season_goals'] = np.where(
            team_match['is_home'] == 1,
            team_match['away_season_goals_opp'],   # opponent's away scoring
            team_match['home_season_goals_opp']    # opponent's home scoring
        )
        team_match['opp_ha_season_xg'] = np.where(
            team_match['is_home'] == 1,
            team_match['away_season_xg_opp'],
            team_match['home_season_xg_opp']
        )
        _opp_cold_rows = team_match['_is_opp_cold'].fillna(False).astype(bool)
        team_match.loc[_opp_cold_rows, 'opp_ha_season_goals'] = team_match.loc[
            _opp_cold_rows, 'opp_season_goals_per_game']
        team_match.loc[_opp_cold_rows, 'opp_ha_season_xg'] = team_match.loc[
            _opp_cold_rows, 'opp_season_xg_per_game']
        team_match['opp_ha_season_goals'] = team_match['opp_ha_season_goals'].fillna(
            team_match['opp_season_goals_per_game'])
        team_match['opp_ha_season_xg'] = team_match['opp_ha_season_xg'].fillna(
            team_match['opp_season_xg_per_game'])

        # Drop intermediate columns
        team_match = team_match.drop(columns=[
            'home_season_goals', 'away_season_goals', 'home_season_xg', 'away_season_xg',
            'away_season_goals_opp', 'home_season_goals_opp',
            'away_season_xg_opp', 'home_season_xg_opp',
        ], errors='ignore')

        # --- Prior lambda (30/90 strength + league-wide home advantage) ---
        # Team-specific venue splits contain only a small sample and can overwhelm
        # established overall strength. Blend recent 30-match form with a stable
        # 90-match identity, then apply one causal league-wide home/away xG baseline.
        def _league_venue_xg(venue_value, fallback):
            history = team_match[
                team_match['is_home'].eq(venue_value) & team_match['xg'].notna()
            ].sort_values('result_time', kind='stable')
            result = pd.Series(fallback, index=team_match.index, dtype=float)
            if history.empty:
                return result
            state = pd.to_numeric(history['xg'], errors='coerce').rolling(
                self.LEAGUE_VENUE_WINDOW,
                min_periods=TEAM_ROLL_MIN_PERIODS,
            ).mean()
            times = history['result_time'].astype('int64').to_numpy()
            cutoffs = team_match['forecast_time'].astype('int64').to_numpy()
            previous = np.searchsorted(times, cutoffs, side='left') - 1
            available = previous >= 0
            result.loc[available] = state.iloc[previous[available]].to_numpy()
            return result.fillna(fallback)

        team_match['league_home_xg'] = _league_venue_xg(
            1, self.LEAGUE_HOME_XG_FALLBACK)
        team_match['league_away_xg'] = _league_venue_xg(
            0, self.LEAGUE_AWAY_XG_FALLBACK)
        team_match['league_avg_xg'] = (
            team_match['league_home_xg'] + team_match['league_away_xg']) / 2.0
        league_avg_goals = team_match['league_avg_xg'].clip(lower=0.5)

        # A defending home team faces the league's away scoring environment;
        # a defending away team faces the league's home environment.
        venue_attack_baseline = pd.Series(np.where(
            team_match['is_home'].eq(1),
            team_match['league_away_xg'],
            team_match['league_home_xg'],
        ), index=team_match.index)
        team_match['venue_attack_baseline'] = venue_attack_baseline

        def _multi_horizon(short_col, long_col, fallback):
            short = pd.to_numeric(
                team_match[short_col], errors='coerce').fillna(fallback)
            long = pd.to_numeric(
                team_match[long_col], errors='coerce').fillna(short)
            return (self.RECENT_PRIOR_WEIGHT * short
                    + (1.0 - self.RECENT_PRIOR_WEIGHT) * long)

        team_xga = _multi_horizon(
            'team_xga_roll30', 'team_xga_roll90',
            team_match['season_xga_per_game'].fillna(league_avg_goals))
        opp_goals = _multi_horizon(
            'opp_scored_roll30', 'opp_scored_roll90',
            team_match['opp_season_goals_per_game'].fillna(league_avg_goals))
        opp_xg = _multi_horizon(
            'opp_xg_roll30', 'opp_xg_roll90',
            team_match['opp_season_xg_per_game'].fillna(league_avg_goals))
        team_match['prior_team_xga'] = team_xga
        team_match['prior_opp_goals'] = opp_goals
        team_match['prior_opp_xg'] = opp_xg
        # Goals and xG contribute equally, so a short finishing drought cannot
        # imply a zero-strength attack while chance quality remains non-zero.
        opp_attack = (self.GOALS_ATTACK_WEIGHT * opp_goals
                      + (1.0 - self.GOALS_ATTACK_WEIGHT) * opp_xg)

        raw_prior_lambda = (
            venue_attack_baseline
            * (team_xga / league_avg_goals)
            * (opp_attack / league_avg_goals)
        )
        team_match['prior_lambda'] = raw_prior_lambda.clip(
            self.PRIOR_LAMBDA_MIN, self.PRIOR_LAMBDA_MAX)

        # Naive CS probability: direct Poisson anchor from prior_lambda
        team_match['naive_cs_prob'] = np.exp(-team_match['prior_lambda'])

        # --- Home advantage interactions ---
        team_match['home_x_team_xga_roll10'] = (team_match['is_home'].fillna(0)
                                                  * team_match['team_xga_roll10'].fillna(1.0))
        team_match['home_x_season_cs_rate'] = (team_match['is_home'].fillna(0)
                                                 * team_match['season_cs_rate'].fillna(0.25))

        # --- Causal opponent-adjusted log-Poisson attack/defense ratings ---
        team_match = self._add_opponent_adjusted_ratings(team_match, _promoted)

        # Drop temp columns
        team_match = team_match.drop(
            columns=['team_norm', 'opponent_norm', '_is_cold', '_is_opp_cold',
                     '_promoted_prior_weight', '_opp_promoted_prior_weight',
                     '_opp_current_season_goals', '_opp_current_season_xg'],
            errors='ignore'
        )

        return team_match

    @classmethod
    def _add_opponent_adjusted_ratings(cls, team_match: pd.DataFrame,
                                       promoted_pairs: set) -> pd.DataFrame:
        """Strictly causal opponent-adjusted log-Poisson attack/defense ratings.

        Every row sees only matches whose ``result_time`` precedes that row's
        ``forecast_time``. Goals and xGA update both the defending side's
        conceded rating (``elo_team_def``) and the attacking opponent's
        scoring rating (``elo_opp_att``), with season-break regression and
        promoted-club priors. Also records each club's mean opponent defense
        and attack ratings over its last 5 completed matches so downstream
        models can separate true form from soft schedules.
        """
        mu0 = float(np.log(1.36))
        home_att_shift, away_att_shift = 0.16, -0.11
        lr_g, lr_xg, decay = 0.035, 0.065, 0.992
        offseason_keep = 0.72
        prom_att, prom_def = -0.22, 0.20
        cap = 0.85

        out = team_match.copy()
        n = len(out)
        elo_team_att = np.zeros(n, dtype=float)
        elo_team_def = np.zeros(n, dtype=float)
        elo_opp_att = np.zeros(n, dtype=float)
        elo_opp_def = np.zeros(n, dtype=float)
        elo_lambda = np.full(n, 1.36, dtype=float)
        elo_recent5_opp_def = np.zeros(n, dtype=float)
        elo_recent5_opp_att = np.zeros(n, dtype=float)

        obs_mask = (~out['_is_prediction'].fillna(False).astype(bool)) & out['goals_conceded'].notna()
        obs = out.loc[obs_mask, [
            'match_id', 'season', 'team_norm', 'opponent_norm', 'is_home',
            'result_time', 'goals_conceded', 'xga'
        ]].sort_values(['result_time', 'match_id', 'team_norm'], kind='stable')

        obs_times = pd.to_datetime(obs['result_time'], utc=True).astype('int64').to_numpy()
        obs_records = list(obs.itertuples(index=False))

        att, dfn = {}, {}
        hist_opp_def, hist_opp_att = {}, {}
        seen_seasons = set()

        def _ensure(club, season):
            if club not in att:
                if (club, season) in promoted_pairs:
                    att[club], dfn[club] = prom_att, prom_def
                else:
                    att[club], dfn[club] = 0.0, 0.0

        def _advance_season(season):
            if pd.isna(season) or season in seen_seasons:
                return
            if seen_seasons:
                for k in list(att):
                    att[k] *= offseason_keep
                    dfn[k] *= offseason_keep
                for club, s in promoted_pairs:
                    if s == season:
                        att[club], dfn[club] = prom_att, prom_def
            seen_seasons.add(season)

        ft_all = pd.to_datetime(out['forecast_time'], utc=True).astype('int64').to_numpy()
        order = np.argsort(ft_all, kind='mergesort')
        p, n_obs = 0, len(obs_records)

        i = 0
        while i < n:
            ft = ft_all[order[i]]
            # Ingest all completed results strictly prior to this forecast cutoff,
            # batching simultaneous completions so both sides update symmetrically.
            while p < n_obs and obs_times[p] < ft:
                t_batch = obs_times[p]
                batch = []
                while p < n_obs and obs_times[p] == t_batch:
                    batch.append(obs_records[p])
                    p += 1
                for r in batch:
                    _advance_season(r.season)
                    _ensure(r.team_norm, r.season)
                    _ensure(r.opponent_norm, r.season)
                delta_att, delta_dfn = {}, {}
                opp_snap = {}
                for r in batch:
                    t, o, h = r.team_norm, r.opponent_norm, int(r.is_home)
                    opp_snap[(t, o)] = (dfn[o], att[o])
                    v_shift = away_att_shift if h == 1 else home_att_shift
                    lam_hat = float(np.clip(np.exp(mu0 + v_shift + att[o] + dfn[t]),
                                            cls.PRIOR_LAMBDA_MIN, cls.PRIOR_LAMBDA_MAX))
                    ga = float(np.clip(r.goals_conceded, 0.0, 6.0))
                    xga_val = float(np.clip(r.xga, 0.0, 5.0)) if pd.notna(r.xga) else ga
                    step = lr_g * (ga - lam_hat) + lr_xg * (xga_val - lam_hat)
                    delta_att[o] = delta_att.get(o, 0.0) + step
                    delta_dfn[t] = delta_dfn.get(t, 0.0) + step
                for (t, o), (od, oa) in opp_snap.items():
                    hist_opp_def.setdefault(t, []).append(od)
                    hist_opp_att.setdefault(t, []).append(oa)
                for k, dv in delta_att.items():
                    att[k] = float(np.clip(att[k] * decay + dv, -cap, cap))
                for k, dv in delta_dfn.items():
                    dfn[k] = float(np.clip(dfn[k] * decay + dv, -cap, cap))

            # Score every row sharing this forecast deadline before advancing.
            j = i
            while j < n and ft_all[order[j]] == ft:
                idx = order[j]
                season = out['season'].iat[idx]
                t = out['team_norm'].iat[idx]
                o = out['opponent_norm'].iat[idx]
                h = int(out['is_home'].iat[idx])
                _advance_season(season)
                _ensure(t, season)
                _ensure(o, season)
                elo_team_att[idx] = att[t]
                elo_team_def[idx] = dfn[t]
                elo_opp_att[idx] = att[o]
                elo_opp_def[idx] = dfn[o]
                v_shift = away_att_shift if h == 1 else home_att_shift
                elo_lambda[idx] = float(np.clip(
                    np.exp(mu0 + v_shift + att[o] + dfn[t]),
                    cls.PRIOR_LAMBDA_MIN, cls.PRIOR_LAMBDA_MAX))
                hd = hist_opp_def.get(t)
                ha = hist_opp_att.get(t)
                if hd:
                    elo_recent5_opp_def[idx] = float(np.mean(hd[-5:]))
                if ha:
                    elo_recent5_opp_att[idx] = float(np.mean(ha[-5:]))
                j += 1
            i = j

        out['elo_team_att'] = elo_team_att
        out['elo_team_def'] = elo_team_def
        out['elo_opp_att'] = elo_opp_att
        out['elo_opp_def'] = elo_opp_def
        out['elo_lambda'] = elo_lambda
        out['elo_recent5_opp_def'] = elo_recent5_opp_def
        out['elo_recent5_opp_att'] = elo_recent5_opp_att
        return out

    def _prepare_X(self, df: pd.DataFrame):
        df = self.manager_features(df)
        features = self.features_to_use
        for feat in features:
            if feat not in df.columns:
                df[feat] = 0
        return df[features].fillna(0).astype(float)

    @staticmethod
    def _get_base_margin(df: pd.DataFrame) -> np.ndarray:
        """Compute base_margin = log(prior_lambda) for offset-based Poisson regression.

        This tells XGBoost: "start from the naive matchup estimate and learn corrections."
        Without this, the model regresses everything toward the global mean.
        """
        prior = df['prior_lambda'].values if 'prior_lambda' in df.columns else None
        if prior is None:
            return None
        prior = np.clip(
            prior,
            CleanSheetModel.PRIOR_LAMBDA_MIN,
            CleanSheetModel.PRIOR_LAMBDA_MAX,
        )
        # Replace NaN with log of league average (~1.38)
        prior = np.where(np.isnan(prior), 1.38, prior)
        return np.log(prior)

    def fit(self, df: pd.DataFrame, verbose: bool = True):
        """Train on team-match data to predict goals conceded."""
        return self.fit_prepared(self.prepare_team_features(df), verbose)

    def fit_prepared(self, team_df: pd.DataFrame, verbose: bool = True):
        """Shared fitting path for final training, temporal CV, and evaluation."""
        team_df = team_df.dropna(subset=['goals_conceded']).copy()
        self.fit_manager_features(team_df)
        X = self._prepare_X(team_df)
        y = team_df['goals_conceded'].fillna(0).values
        base_margin = self._get_base_margin(team_df)

        if verbose:
            n_features = len(self.features_to_use)
            feature_info = f"({n_features} features"
            if self.selected_features:
                feature_info += ", tuned selection)"
            else:
                feature_info += ")"
            print(f"Training CleanSheetModel (Goals Against) on {len(X):,} team-matches {feature_info}...")
            print(f"  Avg goals conceded: {y.mean():.3f}")
            print(f"  Actual CS rate: {(y == 0).mean():.1%}")
            if base_margin is not None:
                naive_lambda = np.exp(base_margin)
                print(f"  Prior lambda range: {naive_lambda.min():.2f} - {naive_lambda.max():.2f}")

        X_vals = X.values if hasattr(X, 'values') else X
        if base_margin is not None:
            self.model.fit(X_vals, y, base_margin=base_margin)
        else:
            self.model.fit(X_vals, y)
        self.is_fitted = True

        if verbose:
            y_pred = self.predict_goals_against(team_df)
            cs_probs = self.predict_cs_prob(team_df)
            two_plus_probs = self.predict_2plus_conceded_prob(team_df)
            print(f"  MAE (goals against): {mean_absolute_error(y, y_pred):.3f}")
            print(f"  Predicted CS prob (mean): {cs_probs.mean():.1%}")
            print(f"  Predicted 2+ conceded prob (mean): {two_plus_probs.mean():.1%}")
            print(f"  Predicted CS prob range: {cs_probs.min():.1%} - {cs_probs.max():.1%}")

        return self

    def predict_goals_against(self, df: pd.DataFrame) -> np.ndarray:
        """Predict expected goals against (lambda for Poisson).

        ``prior_lambda`` is used only as XGBoost's base margin. The booster
        prediction already includes that starting margin, so no second blend
        with the prior is applied here.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        X = self._prepare_X(df)
        base_margin = self._get_base_margin(df)

        X_vals = X.values if hasattr(X, 'values') else X
        if base_margin is not None:
            dmat = xgb.DMatrix(X_vals, feature_names=list(X.columns) if hasattr(X, 'columns') else None)
            dmat.set_base_margin(base_margin)
            raw_pred = self.model.get_booster().predict(dmat)
        else:
            raw_pred = self.model.predict(X_vals)

        return np.clip(raw_pred, 1e-6, 10.0)

    def predict_cs_prob(self, df: pd.DataFrame) -> np.ndarray:
        """Predict clean sheet probability: P(goals_against = 0) = e^(-lambda)."""
        lambda_pred = self.predict_goals_against(df)
        return poisson.pmf(0, lambda_pred)

    def predict_2plus_conceded_prob(self, df: pd.DataFrame) -> np.ndarray:
        """Predict probability of conceding 2+ goals: 1 - P(0) - P(1)."""
        lambda_pred = self.predict_goals_against(df)
        return 1.0 - poisson.cdf(1, lambda_pred)

    def feature_importance(self) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return pd.DataFrame({
            'feature': self.features_to_use,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
