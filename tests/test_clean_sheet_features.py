import unittest

import numpy as np
import pandas as pd
import pytest

from src.models.clean_sheet import CleanSheetModel


def _team_row(team, opponent, season, gameweek, is_home, goals, xg,
              key_passes=8, shots_on_target=4):
    return {
        'team': team,
        'opponent': opponent,
        'season': season,
        'gameweek': gameweek,
        'is_home': is_home,
        'goals': goals,
        'own_goal': 0,
        'xg': xg,
        'key_passes': key_passes,
        'shots_on_target': shots_on_target,
        'tackles': 10,
        'interceptions': 8,
        'clearances': 12,
        'blocks': 3,
        'saves': 2,
        'xgot_faced': xg,
        'accurate_passes': 350,
        'touches': 550,
    }


class CleanSheetFeatureTests(unittest.TestCase):
    def _history(self):
        rows = []
        # Opening baseline season: Alpha and Beta are established clubs.
        for gw in range(1, 5):
            rows += [
                _team_row('Alpha', 'Beta', '2020/2021', gw, gw % 2, 2, 1.8),
                _team_row('Beta', 'Alpha', '2020/2021', gw, 1 - gw % 2, 1, 1.1),
            ]

        # Cohort is promoted in 2021/22 and supplies the next promoted prior.
        for gw in range(1, 5):
            rows += [
                _team_row('Alpha', 'Cohort', '2021/2022', gw, gw % 2, 2, 1.8),
                _team_row('Cohort', 'Alpha', '2021/2022', gw, 1 - gw % 2,
                          1, 1.0, key_passes=6, shots_on_target=3),
            ]

        # Newcomer has two volatile results; its target-GW features should still
        # use Cohort's prior rather than these one/two-match samples.
        for gw, newcomer_xg in [(1, 0.4), (2, 0.2)]:
            rows += [
                _team_row('Alpha', 'Newcomer', '2022/2023', gw, gw % 2,
                          2, 1.8),
                _team_row('Newcomer', 'Alpha', '2022/2023', gw, 1 - gw % 2,
                          0, newcomer_xg, key_passes=2, shots_on_target=1),
            ]
        return pd.DataFrame(rows)

    def test_future_row_advances_form_and_uses_prior_promoted_cohort(self):
        history = self._history()
        fixtures = pd.DataFrame([
            {'team': 'Alpha', 'opponent': 'Newcomer', 'season': '2022/2023',
             'gameweek': 3, 'is_home': 1},
            {'team': 'Newcomer', 'opponent': 'Alpha', 'season': '2022/2023',
             'gameweek': 3, 'is_home': 0},
        ])

        features = CleanSheetModel().prepare_team_features(
            history, prediction_fixtures=fixtures
        )
        target = features[features['_is_prediction']]
        self.assertEqual(len(target), 2)

        alpha = target[target['team'] == 'Alpha'].iloc[0]
        # Target row includes GW2. Reusing the GW2 pre-match row would return 0.4.
        self.assertAlmostEqual(alpha['team_xga_roll1'], 0.2)

        # After two matches the ramp is 60% prior / 40% current evidence. The
        # earlier promoted cohort scored exactly 1.0 goal/xG per match.
        self.assertAlmostEqual(alpha['opp_season_goals_per_game'], 0.6)
        self.assertAlmostEqual(alpha['opp_season_xg_per_game'], 0.72)
        self.assertAlmostEqual(alpha['opp_ha_season_goals'], 0.6)
        self.assertAlmostEqual(alpha['opp_ha_season_xg'], 0.72)
        self.assertAlmostEqual(alpha['opp_xg_roll1'], 0.68)
        self.assertAlmostEqual(alpha['opp_xg_roll2'], 0.72)
        self.assertAlmostEqual(alpha['opp_key_passes_roll1'], 4.4)
        self.assertAlmostEqual(alpha['opp_key_passes_roll2'], 4.4)
        self.assertAlmostEqual(alpha['opp_shots_ot_roll1'], 2.2)
        self.assertAlmostEqual(alpha['opp_shots_ot_roll2'], 2.2)
        # Wider windows do not yet have enough observations, so they stay at
        # the promoted prior rather than falling through to league average.
        for window in [3, 5, 7, 10]:
            self.assertAlmostEqual(alpha[f'opp_xg_roll{window}'], 1.0)
            self.assertAlmostEqual(alpha[f'opp_key_passes_roll{window}'], 6.0)
            self.assertAlmostEqual(alpha[f'opp_shots_ot_roll{window}'], 3.0)

        model_features = target[CleanSheetModel.FEATURES].astype(float).to_numpy()
        self.assertTrue(np.isfinite(model_features).all())

    def test_goals_conceded_join_uses_both_fixture_sides(self):
        history = self._history()
        features = CleanSheetModel().prepare_team_features(history)
        actual = features[
            (features['season'] == '2022/2023')
            & (features['gameweek'] == 2)
        ]
        alpha = actual[actual['team'] == 'Alpha'].iloc[0]
        newcomer = actual[actual['team'] == 'Newcomer'].iloc[0]
        self.assertEqual(alpha['goals_conceded'], 0)
        self.assertEqual(newcomer['goals_conceded'], 2)

    def test_promoted_attack_transitions_over_five_matches_without_zero_lambda(self):
        history = self._history()

        # Give the promoted club a third goalless match with meaningful xG. The
        # GW4 prediction is the boundary that previously dropped the prior and
        # collapsed prior_lambda to zero.
        history = pd.concat([
            history,
            pd.DataFrame([
                _team_row('Alpha', 'Newcomer', '2022/2023', 3, 0, 2, 1.8),
                _team_row('Newcomer', 'Alpha', '2022/2023', 3, 1,
                          0, 1.2, key_passes=7, shots_on_target=3),
            ]),
        ], ignore_index=True)
        fixtures = pd.DataFrame([
            {'team': 'Alpha', 'opponent': 'Newcomer', 'season': '2022/2023',
             'gameweek': 4, 'is_home': 0},
            {'team': 'Newcomer', 'opponent': 'Alpha', 'season': '2022/2023',
             'gameweek': 4, 'is_home': 1},
        ])

        features = CleanSheetModel().prepare_team_features(
            history, prediction_fixtures=fixtures
        )
        alpha = features[
            features['_is_prediction'] & features['team'].eq('Alpha')
        ].iloc[0]

        # Three completed matches leave 40% promoted prior / 60% current form.
        self.assertAlmostEqual(alpha['opp_season_goals_per_game'], 0.4)
        self.assertAlmostEqual(alpha['opp_season_xg_per_game'], 0.76)
        self.assertAlmostEqual(alpha['opp_ha_season_goals'], 0.4)
        self.assertAlmostEqual(alpha['opp_ha_season_xg'], 0.76)
        self.assertGreaterEqual(
            alpha['prior_lambda'], CleanSheetModel.PRIOR_LAMBDA_MIN
        )
        self.assertLess(alpha['naive_cs_prob'], 1.0)

        # The lambda anchor is exactly the value seen by the model's base margin.
        base_lambda = np.exp(CleanSheetModel._get_base_margin(
            pd.DataFrame([alpha])
        ))[0]
        self.assertAlmostEqual(base_lambda, alpha['prior_lambda'])

    def test_promoted_prior_is_fully_removed_after_five_matches(self):
        history = self._history()
        extra_matches = [
            (3, 1, 1.2),
            (4, 0, 0.8),
            (5, 1, 1.0),
        ]
        rows = []
        for gw, newcomer_is_home, newcomer_xg in extra_matches:
            rows += [
                _team_row('Alpha', 'Newcomer', '2022/2023', gw,
                          1 - newcomer_is_home, 2, 1.8),
                _team_row('Newcomer', 'Alpha', '2022/2023', gw,
                          newcomer_is_home, 0, newcomer_xg,
                          key_passes=7, shots_on_target=3),
            ]
        history = pd.concat([history, pd.DataFrame(rows)], ignore_index=True)
        fixtures = pd.DataFrame([
            {'team': 'Alpha', 'opponent': 'Newcomer', 'season': '2022/2023',
             'gameweek': 6, 'is_home': 0},
            {'team': 'Newcomer', 'opponent': 'Alpha', 'season': '2022/2023',
             'gameweek': 6, 'is_home': 1},
        ])

        features = CleanSheetModel().prepare_team_features(
            history, prediction_fixtures=fixtures
        )
        alpha = features[
            features['_is_prediction'] & features['team'].eq('Alpha')
        ].iloc[0]

        # At five completed matches, the promoted prior has zero weight. The
        # opponent identity is Newcomer's actual 0 goals and 0.72 xG per game.
        self.assertAlmostEqual(alpha['opp_season_goals_per_game'], 0.0)
        self.assertAlmostEqual(alpha['opp_season_xg_per_game'], 0.72)
        self.assertGreaterEqual(
            alpha['prior_lambda'], CleanSheetModel.PRIOR_LAMBDA_MIN
        )

    def test_prior_blends_thirty_and_ninety_matches_with_league_home_advantage(self):
        rows = []
        for gw in range(1, 36):
            alpha_home = gw % 2
            beta_xg = 3.0 if gw > 25 else 1.0
            rows += [
                _team_row('Alpha', 'Beta', '2024/2025', gw, alpha_home,
                          2, 2.0),
                _team_row('Beta', 'Alpha', '2024/2025', gw, 1 - alpha_home,
                          1, beta_xg),
            ]
        fixtures = pd.DataFrame([
            {'team': 'Alpha', 'opponent': 'Beta', 'season': '2024/2025',
             'gameweek': 36, 'is_home': 1},
            {'team': 'Beta', 'opponent': 'Alpha', 'season': '2024/2025',
             'gameweek': 36, 'is_home': 0},
        ])

        features = CleanSheetModel().prepare_team_features(
            pd.DataFrame(rows), prediction_fixtures=fixtures)
        alpha = features[
            features['_is_prediction'] & features['team'].eq('Alpha')
        ].iloc[0]

        # Alpha faced 20 matches of 1.0 xGA followed by 10 of 3.0 xGA.
        self.assertAlmostEqual(alpha['team_xga_roll30'], 5 / 3)
        self.assertAlmostEqual(alpha['team_xga_roll90'], 11 / 7)
        self.assertAlmostEqual(
            alpha['venue_attack_baseline'], alpha['league_away_xg'])
        attack = (
            CleanSheetModel.GOALS_ATTACK_WEIGHT * alpha['prior_opp_goals']
            + (1 - CleanSheetModel.GOALS_ATTACK_WEIGHT) * alpha['prior_opp_xg']
        )
        expected = (
            alpha['venue_attack_baseline']
            * alpha['prior_team_xga'] / alpha['league_avg_xg']
            * attack / alpha['league_avg_xg']
        )
        self.assertAlmostEqual(alpha['prior_lambda'], expected)


if __name__ == '__main__':
    unittest.main()



def _dated_history(weeks=9):
    rows = []
    for gw in range(1, weeks + 1):
        for team, opponent, home, offset in [('Alpha', 'Beta', 1, 0), ('Beta', 'Alpha', 0, 2)]:
            for position in (0, 2):
                row = _team_row(team, opponent, '2024/2025', gw, home,
                                int(position == 2 and gw % 3 == 0), .2 + position / 4)
                row.update(player_id=offset + position // 2, player_name=f'{team} {position}',
                           position=position, fpl_position='GK' if position == 0 else 'MID',
                           minutes=90 if position == 0 or gw % 2 else 20,
                           match_id=gw, match_date=pd.Timestamp('2024-08-01', tz='UTC') + pd.Timedelta(days=gw * 7),
                           assists=int(position == 2 and gw % 4 == 0), shots=2, xa=.1,
                           recoveries=3, fouls_committed=1, yellow_cards=int(gw % 3 == 0),
                           red_cards=0, bonus=0)
                rows.append(row)
    return pd.DataFrame(rows)


def test_rolling_per90_pools_minutes_exposure_and_remains_deadline_safe():
    from src.features import chronological_frame, prior_exposure_rate
    frame = pd.DataFrame({
        'player_id': [1, 1, 1],
        'season': ['2024/2025'] * 3,
        'gameweek': [1, 2, 3],
        'minutes': [6, 90, 1],
        'tackles': [1, 2, 999],
        'match_date': pd.to_datetime(['2024-08-01', '2024-08-08', '2024-08-15'], utc=True),
    })
    frame = chronological_frame(frame)
    result = prior_exposure_rate(frame, 'player_id', 'tackles', window=5)
    assert result.iloc[2] == pytest.approx(90 * 3 / 96)

    changed = frame.copy()
    changed.loc[2, 'tackles'] = 1_000_000
    changed_result = prior_exposure_rate(changed, 'player_id', 'tackles', window=5)
    assert changed_result.iloc[2] == result.iloc[2]


def test_npxg_and_roll30_features_exclude_penalties(tmp_path):
    from src.features import compute_rolling_features
    raw = _dated_history(5)
    raw['npxg'] = raw['xg'] - 0.1
    raw['penalty_goals'] = raw['goals'].clip(upper=1)
    raw.attrs['data_dir'] = str(tmp_path)
    features = compute_rolling_features(raw, verbose=False)
    row = features[features['player_id'].eq(1) & features['gameweek'].eq(5)].iloc[0]
    prior = raw[raw['player_id'].eq(1) & raw['gameweek'].lt(5)]
    minutes = prior['minutes'].sum()

    assert row['xg_per90_roll30'] == pytest.approx(90 * prior['xg'].sum() / minutes)
    assert row['npxg_per90_roll30'] == pytest.approx(90 * prior['npxg'].sum() / minutes)
    np_goals = (prior['goals'] - prior['penalty_goals']).sum()
    assert row['lifetime_np_goals_per90'] == pytest.approx(90 * np_goals / minutes)
    assert row['lifetime_npxg_overperformance'] == pytest.approx(
        row['lifetime_np_goals_per90'] - row['lifetime_npxg_per90'])


def test_defcon_prefers_fpl_position_then_falls_back_to_fotmob(tmp_path):
    from src.features import compute_rolling_features
    raw = _dated_history(3)
    outfield = raw['position'].eq(2)
    raw.loc[outfield, ['tackles', 'interceptions', 'clearances', 'blocks', 'recoveries']] = [1, 2, 3, 4, 20]
    # Both are FotMob midfielders. The authoritative FPL DEF uses CBIT, while
    # the row without an FPL classification falls back to FotMob MID/CBIRT.
    raw.loc[raw['player_id'].eq(1), 'fpl_position'] = 'DEF'
    raw.loc[raw['player_id'].eq(3), 'fpl_position'] = pd.NA
    raw.attrs['data_dir'] = str(tmp_path)
    features = compute_rolling_features(raw, verbose=False)

    fantasy_def = features[features['player_id'].eq(1)]
    fantasy_mid = features[features['player_id'].eq(3)]
    assert fantasy_def['is_mid'].eq(1).all()
    assert fantasy_def['defcon_is_def'].eq(1).all()
    assert fantasy_def['defcon_position_source'].eq('FPL').all()
    assert fantasy_def['defcon'].eq(10).all()
    assert fantasy_def['defcon_threshold'].eq(10).all()
    assert fantasy_mid['defcon_is_mid'].eq(1).all()
    assert fantasy_mid['defcon_position_source'].eq('FotMob').all()
    assert fantasy_mid['defcon'].eq(30).all()
    assert fantasy_mid['defcon_threshold'].eq(12).all()


def test_defcon_probability_uses_fpl_position_and_excludes_other_roles():
    from scipy.stats import poisson
    from src.models.defcon import DefconModel
    model = DefconModel(n_estimators=1)
    model.predict = lambda frame: np.full(len(frame), 11.0)
    frame = pd.DataFrame({
        'defcon_position': ['DEF', 'MID', 'FWD', pd.NA],
        # Deliberately contradictory FotMob flags must have no effect.
        'is_def': [0, 1, 1, 1],
    })
    probability = model.predict_threshold_prob(frame)
    assert probability[0] == pytest.approx(1 - poisson.cdf(9, 11))
    assert probability[1] == pytest.approx(1 - poisson.cdf(11, 11))
    np.testing.assert_array_equal(probability[2:], [0.0, 0.0])


def test_defcon_dispersion_is_scored_at_minutes_played_not_predicted():
    from src.models.defcon import DefconModel
    model = DefconModel(n_estimators=1)
    # Offset model: expected count is a 10-per-90 rate times the exposure.
    model.predict = lambda frame: 10.0 * frame['pred_minutes'].to_numpy() / 90
    rng = np.random.default_rng(0)
    minutes = rng.choice([60, 75, 90], size=4000)
    frame = pd.DataFrame({'minutes': minutes, 'pred_minutes': 30.0,
                          'defcon': rng.poisson(10.0 * minutes / 90)})
    # Cameos whose counts don't scale with minutes must not widen the fit.
    cameos = pd.DataFrame({'minutes': 10, 'pred_minutes': 30.0,
                           'defcon': rng.choice([0, 8], size=2000)})
    model._estimate_dispersion(pd.concat([frame, cameos], ignore_index=True))
    # Pure Poisson counts given minutes played; minutes misses are not dispersion.
    assert model.dispersion_r is None or model.dispersion_r > 20


def test_shared_scoring_handles_missing_fpl_positions_and_uses_defcon_fallback():
    from src.models.bonus import score_simulations
    from src.pipeline import FPL_POINTS
    frame = pd.DataFrame({
        'fpl_position': [pd.NA, pd.NA, 'FWD', pd.NA],
        'defcon_position': ['DEF', 'MID', 'FWD', pd.NA],
    })
    zeros = np.zeros((1, len(frame)), dtype=int)
    simulations = {
        'minutes': np.full_like(zeros, 90),
        'goals': zeros.copy(),
        'assists': zeros.copy(),
        'cs': zeros.copy(),
        'goals_against': zeros.copy(),
        'saves': zeros.copy(),
        'defcon': np.array([[11, 12, 99, 99]]),
        'bonus': zeros.copy(),
        'yellows': zeros.copy(),
        'reds': zeros.copy(),
    }
    scored = score_simulations(frame, simulations, FPL_POINTS)
    np.testing.assert_array_equal(scored['exp_defcon_pts'], [[2, 2, 0, 0]])


def test_deadline_features_do_not_see_first_dgw_result_or_postponed_result(tmp_path):
    from src.features import chronological_frame, prior_stat, compute_rolling_features
    frame = _dated_history(5)
    # GW2 is delayed beyond GW4; GW3 has two fixtures whose features must agree.
    frame.loc[frame['gameweek'].eq(2), 'match_date'] = pd.Timestamp('2024-09-15', tz='UTC')
    extra = frame[frame['gameweek'].eq(3)].copy()
    extra['match_id'] = 33
    extra['match_date'] += pd.Timedelta(days=2)
    frame = pd.concat([frame, extra], ignore_index=True)
    frame.attrs['data_dir'] = str(tmp_path)
    features = compute_rolling_features(frame, verbose=False)
    selected = features[features['player_id'].eq(1) & features['gameweek'].eq(3)]
    assert len(selected) == 2
    assert selected['goals_last1'].eq(0).all()  # only GW1 has completed
    assert selected['current_season_apps'].eq(1).all()
    assert selected['last_minutes'].eq(90).all()

    changed = frame.copy()
    changed.loc[changed['gameweek'].ge(3), ['goals', 'xg', 'minutes']] = [8, 7., 1]
    changed.loc[changed['gameweek'].ge(3), [
        'accurate_passes', 'passes_attempted', 'saves_inside_box',
        'penalty_goals',
    ]] = [999, 1000, 20, 4]
    changed.attrs['data_dir'] = str(tmp_path)
    changed_features = compute_rolling_features(changed, verbose=False)
    columns = [c for c in features if '_roll' in c or c.startswith('lifetime_')]
    before = features[features['gameweek'].eq(3)].sort_values(['player_id', 'match_id'])
    after = changed_features[changed_features['gameweek'].eq(3)].sort_values(['player_id', 'match_id'])
    np.testing.assert_allclose(before[columns], after[columns], equal_nan=True)


def test_deadline_splits_keep_matches_whole_and_purge_late_results():
    from src.features import chronological_frame, deadline_splits
    frame = chronological_frame(_dated_history())
    frame.loc[frame['match_id'].eq(1), 'result_time'] = pd.Timestamp('2025-01-01', tz='UTC')
    folds = list(deadline_splits(frame, n_splits=3))
    assert len(folds) == 3
    for ti, vi in folds:
        train, valid = frame.iloc[ti], frame.iloc[vi]
        assert set(train['match_id']).isdisjoint(valid['match_id'])
        assert (train['result_time'] < valid['forecast_time'].min()).all()
        for match in valid['match_id'].unique():
            assert valid['match_id'].eq(match).sum() == frame['match_id'].eq(match).sum()
        assert not train['match_id'].eq(1).any()


def test_fixture_grid_retains_terminal_absence_but_not_blank_week():
    from src.features import build_appearance_grid
    frame = _dated_history(5)
    frame = frame[~frame['gameweek'].eq(3)]  # club has no match that GW
    frame = frame[~(frame['player_id'].eq(1) & frame['gameweek'].ge(4))]
    grid = build_appearance_grid(frame, verbose=False)
    player = grid[grid['player_id'].eq(1)]
    assert not player['gameweek'].eq(3).any()
    assert set(player['gameweek']) == {2, 4, 5}
    assert player.loc[player['gameweek'].ge(4), 'appeared'].eq(0).all()


def test_manager_basis_is_fitted_on_training_only_and_reused():
    from src.features import ManagerFeatureMixin, MANAGER_EMB_COLS
    rng = np.random.default_rng(8)
    columns = [f'manager_raw_{i}' for i in range(10)]
    train = pd.DataFrame(rng.normal(size=(30, 10)), columns=columns)
    train['manager_prior_games'] = 20
    model = ManagerFeatureMixin().fit_manager_features(train)
    original = model.manager_features(train)[MANAGER_EMB_COLS].to_numpy()
    scaler_mean = model.manager_basis[1].mean_.copy()
    future = train.copy()
    future[columns] += 10000
    model.manager_features(future)
    np.testing.assert_array_equal(scaler_mean, model.manager_basis[1].mean_)
    np.testing.assert_allclose(original, model.manager_features(train)[MANAGER_EMB_COLS])


def test_shared_clean_sheet_fit_matches_production_wrapper(tmp_path):
    import xgboost as xgb
    from src.features import compute_rolling_features
    from src.pipeline import FPLPipeline
    raw = _dated_history()
    raw.attrs['data_dir'] = str(tmp_path)
    frame = compute_rolling_features(raw, verbose=False)
    params = {'n_estimators': 4, 'max_depth': 2, 'n_jobs': 1,
              'selected_features': ['team_xga_roll30', 'is_home']}
    teams = CleanSheetModel().prepare_team_features(frame)
    production = CleanSheetModel(**params).fit(frame, verbose=False)
    evaluation = FPLPipeline._fit_model('clean_sheet', teams, params)
    np.testing.assert_allclose(production.predict_goals_against(teams),
                               evaluation.predict_goals_against(teams))
    assert evaluation.selected_features == params['selected_features']

    # The matchup prior has one role only: XGBoost's base margin. It must not
    # also be a selectable feature or receive a second post-model blend.
    assert 'prior_lambda' not in CleanSheetModel.FEATURES
    assert 'naive_cs_prob' not in CleanSheetModel.FEATURES
    X = production._prepare_X(teams)
    matrix = xgb.DMatrix(X.values, feature_names=list(X.columns))
    matrix.set_base_margin(production._get_base_margin(teams))
    raw_booster_prediction = production.model.get_booster().predict(matrix)
    np.testing.assert_allclose(
        production.predict_goals_against(teams),
        np.clip(raw_booster_prediction, 1e-6, 10.0),
    )


def test_oof_cold_start_never_uses_actual_minutes_and_fold_fits_are_past(monkeypatch):
    from src.pipeline import FPLPipeline
    from src.features import chronological_frame
    frame = chronological_frame(_dated_history())
    frame['minutes_roll5'] = 42.
    seen = []
    class Probe:
        def predict(self, valid):
            assert seen[-1] < valid['forecast_time'].min()
            return np.full(len(valid), 37.)
    def fit(name, training, params):
        seen.append(training['result_time'].max())
        return Probe()
    monkeypatch.setattr(FPLPipeline, '_fit_model', staticmethod(fit))
    result = FPLPipeline()._generate_oof_minutes(frame, {})
    assert seen
    assert set(result) == {42., 37.}
    assert not np.isin(result, frame['minutes'].unique()).any()


def test_train_predict_holdout_use_shared_wrappers_without_production_files(tmp_path, monkeypatch):
    from src.features import compute_rolling_features, chronological_frame
    from src.pipeline import FPLPipeline
    import src.pipeline as pipeline_module
    raw = _dated_history(9)
    raw.attrs['data_dir'] = str(tmp_path)
    pipeline = FPLPipeline(str(tmp_path), n_sims=40)
    pipeline.model_backend = 'xgboost'
    pipeline.raw_df = chronological_frame(raw)
    pipeline.df = compute_rolling_features(raw, verbose=False)
    pipeline.current_season_players = set(raw['player_id'])
    pipeline.tuned_params = {
        name: {'n_estimators': 3, 'max_depth': 2, 'n_jobs': 1}
        for name in ('minutes', 'goals', 'assists', 'clean_sheet', 'defcon', 'saves')}
    pipeline.tuned_params['minutes']['appear_params'] = {'n_estimators': 3, 'n_jobs': 1}
    pipeline.train(verbose=False)
    assert not np.array_equal(pipeline.df['pred_minutes'], pipeline.df['minutes'])
    assert pipeline.models['minutes'].appear_is_fitted

    monkeypatch.setattr(pipeline_module, 'get_fpl_positions', lambda: {})
    monkeypatch.setattr(pipeline_module, 'get_fpl_availability', lambda: {})
    monkeypatch.setattr(pipeline_module, 'get_fpl_current_squads', lambda: ({}, {}))
    monkeypatch.setattr(pipeline, '_get_gw_fixtures', lambda *args: pd.DataFrame([{
        'home_team': 'Alpha', 'away_team': 'Beta', 'match_id': 99,
        'match_date': pd.Timestamp('2024-10-12', tz='UTC')}]))
    forecast = pipeline.predict(10, '2024/2025', verbose=False)
    assert len(forecast) == 4
    assert forecast['match_id'].nunique() == 1
    np.testing.assert_allclose(forecast['exp_total_pts'],
                               pipeline.last_simulations['total_points'].mean(axis=0))
    assert forecast['exp_total_pts_uncond'].equals(forecast['exp_total_pts'])
    frame = pipeline.df
    metrics = pipeline._evaluate_on_test_set(
        ['minutes', 'clean_sheet', 'goals', 'assists', 'defcon', 'saves'],
        frame[frame['gameweek'] <= 6], frame[frame['gameweek'] > 6], verbose=False)
    assert np.isfinite(metrics['_fpl_points_mae']['mae_ex_bonus'])
    assert all(np.isfinite(metrics[name]['primary']) for name in
               ('minutes', 'clean_sheet', 'goals', 'assists', 'defcon', 'saves'))


def test_neural_backend_drives_train_predict_and_holdout(tmp_path, monkeypatch):
    """The neural adapters must satisfy every interface train/predict/holdout call."""
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('neural backend needs a CUDA GPU')
    from src.features import compute_rolling_features, chronological_frame
    from src.pipeline import FPLPipeline
    import src.pipeline as pipeline_module
    import src.models.neural as neural
    original = neural.train_net
    monkeypatch.setattr(neural, 'train_net', lambda X, S, T, loss, cfg, valid, label='', verbose=True:
                        original(X, S, T, loss, {**cfg, 'seeds': 1, 'epochs': 2}, valid, label, False))
    raw = _dated_history(9)
    raw.attrs['data_dir'] = str(tmp_path)
    pipeline = FPLPipeline(str(tmp_path), n_sims=40)
    assert pipeline.model_backend == 'neural'
    pipeline.raw_df = chronological_frame(raw)
    pipeline.df = compute_rolling_features(raw, verbose=False)
    pipeline.current_season_players = set(raw['player_id'])
    pipeline.train(verbose=False)
    assert isinstance(pipeline.models['minutes'], neural.NeuralMinutes)

    monkeypatch.setattr(pipeline_module, 'get_fpl_positions', lambda: {})
    monkeypatch.setattr(pipeline_module, 'get_fpl_availability', lambda: {})
    monkeypatch.setattr(pipeline_module, 'get_fpl_current_squads', lambda: ({}, {}))
    monkeypatch.setattr(pipeline, '_get_gw_fixtures', lambda *args: pd.DataFrame([{
        'home_team': 'Alpha', 'away_team': 'Beta', 'match_id': 99,
        'match_date': pd.Timestamp('2024-10-12', tz='UTC')}]))
    forecast = pipeline.predict(10, '2024/2025', verbose=False)
    assert len(forecast) == 4 and np.isfinite(forecast['exp_total_pts']).all()
    frame = pipeline.df
    metrics = pipeline._evaluate_on_test_set(
        None, frame[frame['gameweek'] <= 6], frame[frame['gameweek'] > 6], verbose=False)
    assert metrics['_backend'] == 'neural'
    assert np.isfinite(metrics['_fpl_points_mae']['mae_ex_bonus'])
    assert all(np.isfinite(metrics[name]['primary']) for name in
               ('minutes', 'clean_sheet', 'goals', 'assists', 'defcon', 'saves'))
    # Metrics from the other backend are refused, never shown under this one.
    pipeline.last_test_metrics = {**metrics, '_backend': 'xgboost'}
    with pytest.raises(ValueError, match='backend'):
        pipeline.get_viz_metrics()


def test_fast_tuning_keeps_oof_dependencies_causal(tmp_path, monkeypatch):
    from src.features import compute_rolling_features
    from src.pipeline import FPLPipeline
    raw = _dated_history(7)
    raw.attrs['data_dir'] = str(tmp_path)
    frame = compute_rolling_features(raw, verbose=False)
    pipeline = FPLPipeline(str(tmp_path), n_sims=10)
    original = FPLPipeline._fit_model
    training_deadlines = []
    def fit(name, rows, params=None):
        training_deadlines.append(rows['forecast_time'].max())
        return original(name, rows, {**(params or {}), 'n_estimators': 2, 'n_jobs': 1})
    monkeypatch.setattr(FPLPipeline, '_fit_model', staticmethod(fit))
    params, scores = pipeline._tune_in_process(['clean_sheet'], 1, False, frame)
    assert len(set(training_deadlines)) > 1
    assert max(training_deadlines) < frame['forecast_time'].max()
    assert np.isfinite(scores['clean_sheet'])
    assert params['clean_sheet']['selected_features']


def test_tuning_holdout_uses_last_ten_gameweeks_across_seasons(tmp_path, monkeypatch):
    from src.pipeline import FPLPipeline
    import src.pipeline as pipeline_module

    rows = []
    sequence = (
        [('2025/2026', gw) for gw in range(31, 39)]
        + [('2026/2027', gw) for gw in range(1, 5)]
    )
    for i, (season, gameweek) in enumerate(sequence):
        deadline = pd.Timestamp('2026-03-01', tz='UTC') + pd.Timedelta(days=7 * i)
        rows.append({
            'season': season,
            'gameweek': gameweek,
            'minutes': 90,
            'forecast_time': deadline,
            'result_time': deadline + pd.Timedelta(days=1),
            'match_date': deadline + pd.Timedelta(hours=3),
        })

    pipeline = FPLPipeline(str(tmp_path))
    pipeline.df = pd.DataFrame(rows)
    captured = {}

    monkeypatch.setattr(
        pipeline, '_tune_in_process', lambda *args: ({}, {}))

    def evaluate(_models, train, test, _verbose):
        captured['train'] = train[['season', 'gameweek']].copy()
        captured['test'] = test[['season', 'gameweek']].copy()
        return {'_fpl_points_mae': {'mae_ex_bonus': 0.0}}

    monkeypatch.setattr(pipeline, '_evaluate_on_test_set', evaluate)
    monkeypatch.setattr(pipeline_module, 'log_experiment', lambda **kwargs: 'test-run')

    pipeline.tune(
        models=[], n_iter=1, test_last_n_gameweeks=10,
        use_subprocess=False, verbose=False, description='split test',
    )

    held_out = list(captured['test'].itertuples(index=False, name=None))
    assert held_out == (
        [('2025/2026', gw) for gw in range(33, 39)]
        + [('2026/2027', gw) for gw in range(1, 5)]
    )
    assert list(captured['train'].itertuples(index=False, name=None)) == [
        ('2025/2026', 31), ('2025/2026', 32)
    ]


def test_spawned_tuning_matches_in_process(tmp_path):
    from src.pipeline import FPLPipeline
    raw = _dated_history(5)
    in_process = FPLPipeline(str(tmp_path))
    spawned = FPLPipeline(str(tmp_path))
    expected_params, expected_scores = in_process._tune_in_process(['clean_sheet'], 1, False, raw)
    actual_params, actual_scores = spawned._tune_with_subprocess(['clean_sheet'], 1, False, raw)
    assert expected_params == actual_params
    np.testing.assert_allclose(expected_scores['clean_sheet'], actual_scores['clean_sheet'])


def test_manager_missing_historical_cache_never_uses_future_coach(tmp_path):
    from src.features import add_manager_embeddings, chronological_frame
    raw = chronological_frame(_dated_history(6))
    metadata = raw[['match_id', 'match_date']].drop_duplicates()
    (tmp_path / 'matches').mkdir()
    metadata.to_csv(tmp_path / 'matches' / 'match_details.csv', index=False)
    managers = pd.DataFrame({
        'match_id': [1, 3, 4, 5, 6], 'home_team': ['Alpha'] * 5, 'away_team': ['Beta'] * 5,
        'home_manager_id': [1, 1, 2, 2, 2], 'home_manager_name': ['old', 'old', 'new', 'new', 'new'],
        'away_manager_id': [3] * 5, 'away_manager_name': ['other'] * 5,
        'home_formation': ['4-3-3'] * 5, 'away_formation': ['4-4-2'] * 5})
    managers.to_csv(tmp_path / 'match_managers.csv', index=False)
    initial = add_manager_embeddings(raw, str(tmp_path), verbose=False)
    altered = raw.copy()
    altered.loc[altered['gameweek'].ge(3), ['goals', 'minutes']] = [7, 1]
    revised = add_manager_embeddings(altered, str(tmp_path), verbose=False)
    cols = [c for c in initial if c.startswith('manager_raw_')] + ['manager_prior_games']
    first = initial[initial['gameweek'].eq(2)].sort_values('player_id')
    second = revised[revised['gameweek'].eq(2)].sort_values('player_id')
    np.testing.assert_allclose(first[cols], second[cols])
    assert first['manager_prior_games'].eq(1).all()


def test_explicit_registration_includes_predebut_and_excludes_departure():
    from src.features import build_appearance_grid
    raw = _dated_history(5)
    raw = raw[~(raw['player_id'].eq(1) & raw['gameweek'].eq(1))].copy()
    raw.attrs['roster_spells'] = pd.DataFrame([{
        'player_id': 1, 'team': 'Alpha', 'season': '2024/2025',
        'start_date': '2024-08-01', 'end_date': '2024-08-30'}])
    grid = build_appearance_grid(raw, verbose=False)
    assert set(grid['gameweek']) == {1, 2, 3, 4}
    assert grid.loc[grid['gameweek'].eq(1), 'appeared'].eq(0).all()
    assert not grid['gameweek'].eq(5).any()


def test_returning_player_spell_starts_at_club_first_fixture():
    """An unused backup must carry this season's DNPs, not last season's minutes."""
    from src.features import _compute_calendar_minutes_features
    last = _dated_history(3)
    this = _dated_history(5)
    this['season'] = '2025/2026'
    this['match_id'] += 100
    this['match_date'] += pd.Timedelta(days=365)
    # Player 1 (Alpha) sits out GW1-4, then appears in GW5. Player 3 (Beta) is new
    # this season, so nothing places him at the club before his debut.
    this = this[~(this['player_id'].eq(1) & this['gameweek'].le(4))]
    last = last[~last['player_id'].eq(3)]
    grid = _compute_calendar_minutes_features(pd.concat([last, this], ignore_index=True),
                                              include_appeared=True, per_fixture=True)
    returning = grid[grid['player_id'].eq(1) & grid['season'].eq('2025/2026')]
    assert set(returning['gameweek']) == {1, 2, 3, 4, 5}
    assert returning.loc[returning['gameweek'].le(4), 'appeared'].eq(0).all()
    debut = returning[returning['gameweek'].eq(5)].iloc[0]
    assert debut['last_minutes'] == 0 and debut['minutes_roll3'] == 0
    newcomer = grid[grid['player_id'].eq(3) & grid['season'].eq('2025/2026')]
    assert set(newcomer['gameweek']) == {1, 2, 3, 4, 5}  # appeared from GW1, unaffected


def test_rate_models_scale_with_predicted_minutes_and_tune_with_the_same_offset():
    from src.models import GoalsModel
    from src.models.base import ExposureXGBRegressor, log_exposure
    rng = np.random.default_rng(0)
    n = 4000
    minutes = rng.choice([15, 30, 60, 90], n)
    skill = rng.uniform(.1, .8, n)
    frame = pd.DataFrame({'minutes': minutes, 'pred_minutes': minutes, 'xg_per90_roll10': skill,
                          'goals': rng.poisson(skill * minutes / 90)})
    model = GoalsModel(selected_features=['xg_per90_roll10'], n_estimators=60, max_depth=2,
                       n_jobs=1).fit(frame, verbose=False)

    probe = pd.DataFrame({'xg_per90_roll10': [.5] * 3, 'pred_minutes': [90., 45., 15.]})
    expected = model.predict(probe)
    # A rate: halving predicted minutes halves expected goals.
    np.testing.assert_allclose(expected[1] / expected[0], .5, rtol=1e-6)
    np.testing.assert_allclose(expected[2] / expected[0], 1 / 6, rtol=1e-6)
    np.testing.assert_allclose(expected[0], .5, atol=.08)

    # The tuning twin fits on actual minutes and predicts on pred_minutes.
    X = np.column_stack([frame[['xg_per90_roll10']].to_numpy(), log_exposure(frame['minutes']),
                         log_exposure(frame['pred_minutes'])])
    twin = ExposureXGBRegressor(objective='count:poisson', n_estimators=60, max_depth=2,
                                learning_rate=.08, min_child_weight=3, random_state=42,
                                n_jobs=1).fit(X, frame['goals'])
    probe_X = np.column_stack([[.5] * 3, log_exposure([90] * 3), log_exposure([90, 45, 15])])
    np.testing.assert_allclose(twin.predict(probe_X), expected, rtol=1e-5)


def test_opponent_adjusted_ratings_are_strictly_causal():
    raw = _dated_history(6)
    raw.loc[raw['team'].eq('Alpha'), ['goals', 'xg']] = [2, 2.2]
    raw.loc[raw['team'].eq('Beta'), ['goals', 'xg']] = [0, 0.4]
    base = CleanSheetModel().prepare_team_features(raw)
    altered = raw.copy()
    altered.loc[altered['gameweek'].ge(4), ['goals', 'xg']] = [6, 5.0]
    revised = CleanSheetModel().prepare_team_features(altered)
    elo_cols = ['elo_team_att', 'elo_team_def', 'elo_opp_att', 'elo_opp_def',
                'elo_lambda', 'elo_recent5_opp_def', 'elo_recent5_opp_att']
    b4 = base[base['gameweek'].eq(4)].sort_values(['team', 'match_id'])[elo_cols]
    r4 = revised[revised['gameweek'].eq(4)].sort_values(['team', 'match_id'])[elo_cols]
    np.testing.assert_allclose(b4, r4)
    # After Alpha outscores Beta in GW1-5, Alpha's attack rating exceeds Beta's.
    gw6 = base[base['gameweek'].eq(6)].set_index('team')
    assert gw6.loc['Alpha', 'elo_team_att'] > gw6.loc['Beta', 'elo_team_att']


def test_neural_inputs_populate_manager_embeddings_and_matchup_priors(tmp_path):
    pytest.importorskip('torch')
    from src.features import compute_rolling_features, MANAGER_EMB_COLS
    from src.models.neural import Data, Inputs, PLAYER_STATIC
    raw = _dated_history(8)
    raw.attrs['data_dir'] = str(tmp_path)
    df = compute_rolling_features(raw, verbose=False)
    rng = np.random.default_rng(4)
    extra = {f'manager_raw_{k}': rng.normal(size=len(df)) for k in range(10)}
    extra['manager_prior_games'] = 20
    df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    teams = CleanSheetModel().prepare_team_features(df)
    data = Data(df, teams)
    inp = Inputs(data, PLAYER_STATIC, {'app': 5, 'cal': 5, 'team': 5, 'matchup': True})
    X, _ = inp.build(df[df['minutes'] >= 1], fit=True)
    # Manager embeddings must no longer be dead zeros inside neural Inputs.
    mgr_idx = [inp.ss.cols.index(c) for c in MANAGER_EMB_COLS]
    assert np.abs(X[:, mgr_idx]).max() > 0.1
    assert 'match_elo_gf' in inp.ss.cols and 'match_prior_gf' in inp.ss.cols
