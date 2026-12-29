import numpy as np
import pandas as pd
import pytest

from src.five_week import (
    WeekForecast,
    apply_live_availability,
    build_horizon_training_frame,
    cap_keeper_share,
    current_durability,
)
from src.five_week_viz import build_report_payload, render_five_week_html


def _history():
    return pd.DataFrame({
        "player_id": [7] * 6,
        "season": ["2024/2025"] * 6,
        "gameweek": [1, 2, 3, 4, 5, 6],
        "minutes": [90, 0, 20, 70, 88, 0],
        "is_gk": [0] * 6,
        "is_def": [0] * 6,
        "is_mid": [1] * 6,
        "is_fwd": [0] * 6,
    })


def test_direct_horizon_target_is_future_week_and_features_are_shifted():
    frame, _ = build_horizon_training_frame(_history())
    row = frame[(frame["gameweek"] == 2) & (frame["horizon"] == 3)].iloc[0]

    assert row["target_gameweek"] == 4
    assert row["target_minutes"] == 70
    assert row["role_state"] == 2
    assert row["last_minutes"] == 90
    # Conditioned on the anchor week's own outcome (GW2: 0 min -> absent); unknown at horizon 1.
    assert row["next_state"] == 0
    first = frame[(frame["gameweek"] == 2) & (frame["horizon"] == 1)].iloc[0]
    assert first["next_state"] == 3


def test_current_durability_includes_latest_observed_week():
    _, grid = build_horizon_training_frame(_history())
    durability = current_durability(grid).iloc[0]

    assert durability["career_appear_rate"] == 4 / 6
    assert durability["appear_rate_roll20"] == 4 / 6


def test_live_zero_chance_recovers_across_horizons():
    probability = np.array([[0.1, 0.2, 0.3, 0.4]])
    h1 = apply_live_availability(probability, pd.Series([0]), horizon=1)
    h5 = apply_live_availability(probability, pd.Series([0]), horizon=5)

    np.testing.assert_allclose(h1, [[1.0, 0.0, 0.0, 0.0]], atol=1e-8)
    assert h5[0, 0] < 0.2
    np.testing.assert_allclose(h5.sum(axis=1), [1.0])


def test_backup_keepers_share_what_the_first_choice_leaves():
    probability = np.array([[.1, .0, .1, .8], [.5, .0, .1, .4], [.7, .1, .1, .1],
                            [.4, .2, .2, .2], [.2, .0, .0, .8], [.9, .0, .0, .1]])
    frame = pd.DataFrame({"is_gk": [1, 1, 1, 0, 1, 1], "team": ["A", "A", "A", "A", "B", "B"],
                          "match_id": [1, 1, 1, 1, 2, 2]})

    capped = cap_keeper_share(probability, frame)

    np.testing.assert_allclose(1 - capped[:3, 0], [.9, .1 * .5 / .8, .1 * .3 / .8])
    np.testing.assert_allclose(capped[3:], probability[3:])
    np.testing.assert_allclose(capped.sum(axis=1), 1.0)


def test_report_is_standalone_sortable_and_has_distribution_modal(tmp_path):
    forecasts = {}
    for gameweek in range(3, 8):
        frame = pd.DataFrame([{
            "player_id": 7,
            "player_name": "Example Player",
            "team": "Example FC",
            "fpl_position": "MID",
            "opponent": "Opponent FC",
            "is_home": gameweek % 2,
            "pred_appear_prob": 0.9,
            "pred_minutes_uncond": 72,
            "pred_minutes": 80,
            "pred_exp_goals": 0.2,
            "pred_exp_assists": 0.15,
            "pred_cs_prob": 0.3,
            "role_prob_0": 0.1,
            "role_prob_1": 0.1,
            "role_prob_2": 0.2,
            "role_prob_3": 0.6,
        }])
        forecasts[gameweek] = WeekForecast(frame, {0: np.array([0, 2, 4, 8, 10], dtype=float)})

    metrics = {
        "selected": "durability",
        "durability": {"multiclass_log_loss": 0.9},
    }
    payload = build_report_payload(forecasts, "2026/2027", metrics)
    output = render_five_week_html(payload, tmp_path / "report.html")
    html = output.read_text(encoding="utf-8")

    assert "fixtureFilter" in html
    assert "data-scope=\"average\"" in html
    assert "distributionModal" in html
    assert "Example Player" in html
    assert payload["players"][0]["five_week_total"] == 24.0



def _match_forecast():
    return pd.DataFrame({
        "player_id": range(4), "player_name": ["A forward", "A defender", "B forward", "B defender"],
        "team": ["Alpha", "Alpha", "Beta", "Beta"], "opponent": ["Beta", "Beta", "Alpha", "Alpha"],
        "match_id": [1] * 4, "season": ["2024/2025"] * 4, "gameweek": [1] * 4,
        "is_home": [1, 1, 0, 0],
        "fpl_position": ["FWD", "DEF", "FWD", "DEF"],
        "pred_minutes": [90.] * 4, "pred_appear_prob": [1.] * 4,
        "pred_team_goals": [1.5, 1.5, .8, .8], "pred_goals_against": [.8, .8, 1.5, 1.5],
        "pred_cs_prob": [.45, .45, .25, .25],
        "pred_exp_goals": [1.5, 0, .8, 0], "pred_exp_assists": [1., 1., .5, .5],
        "pred_exp_defcon": [3., 12., 3., 12.], "pred_yellow_prob": [.1] * 4,
        "pred_red_prob": [.01] * 4, "pred_exp_saves": [0.] * 4, "minutes_roll5": [90.] * 4,
    })


def _bonus_model(n=4000):
    from src.models.bonus import BonusModel
    model = BonusModel(n_simulations=n)
    class Baseline:
        def predict(self, frame):
            return np.full(len(frame), 15.)
    model.baseline_model = Baseline()
    model.is_fitted = True
    return model


def test_bonus_ties_skip_occupied_ranks_and_absent_players():
    from src.models.bonus import BonusModel
    bps = np.array([[30, 30, 20, 10], [30, 20, 20, 10], [30, 30, 30, 20], [-1, -2, -3, 100]])
    playing = np.ones(bps.shape, dtype=bool)
    playing[-1, -1] = False
    np.testing.assert_array_equal(BonusModel.award_bonus(bps, playing),
                                  [[3, 3, 1, 0], [3, 2, 2, 0], [3, 3, 3, 0], [3, 2, 1, 0]])


def test_match_events_conserve_goals_share_clean_sheets_and_reproduce():
    frame, model = _match_forecast(), _bonus_model()
    probability = np.tile([0., 0., 1.], (4, 1))
    minutes = np.tile([0., 20., 90.], (4, 1))
    draws = model.simulate(frame, probability, minutes, seed=7, defcon_r=4)
    for a, b in [(0, 1), (2, 3)]:
        np.testing.assert_array_equal(draws['goals_against'][:, a], draws['goals_against'][:, b])
        np.testing.assert_array_equal(draws['cs'][:, a], draws['cs'][:, b])
        np.testing.assert_array_equal(draws['goals'][:, [a, b]].sum(axis=1), draws['team_goals'][:, a])
        assert (draws['assists'][:, [a, b]].sum(axis=1) <= draws['team_goals'][:, a]).all()
        # All team's goals belong to its only scorer: that player cannot self-assist.
        assert not draws['assists'][:, a].any()
    np.testing.assert_array_equal(draws['goals_against'][:, 0], draws['team_goals'][:, 2])
    assert (draws['cs'][draws['goals_against'] > 0] == 0).all()
    again = model.simulate(frame, probability, minutes, seed=7, defcon_r=4)
    for key in draws:
        np.testing.assert_array_equal(draws[key], again[key])


def test_absent_players_have_zero_events_and_points():
    from src.models.bonus import score_simulations
    from src.pipeline import FPL_POINTS
    frame, model = _match_forecast(), _bonus_model(200)
    probability = np.tile([1., 0., 0.], (4, 1))
    draws = model.simulate(frame, probability, [0., 20., 90.])
    score_simulations(frame, draws, FPL_POINTS)
    for key in ('minutes', 'goals', 'assists', 'cs', 'yellows', 'reds', 'saves', 'defcon', 'bonus', 'total_points'):
        assert not draws[key].any()


def test_minutes_mixture_has_no_sixty_minute_expectation_cliff():
    from src.models.minutes import MinutesModel
    from src.pipeline import FPLPipeline
    from types import SimpleNamespace
    model = MinutesModel()
    model.is_fitted = True
    model.classifier = SimpleNamespace(predict_proba=lambda frame: np.full(len(frame), .5))
    model.starter_model = SimpleNamespace(predict=lambda frame: np.full(len(frame), 90.))
    model.sub_model = SimpleNamespace(predict=lambda frame: np.full(len(frame), 20.))
    frame = _match_forecast()
    frame['pred_minutes'] = model.predict(frame)
    assert frame['pred_minutes'].eq(55.).all()
    probability, states = model.predict_distribution(frame)
    pipeline = FPLPipeline(n_sims=12000)
    pipeline.models = {'bonus': _bonus_model(12000), 'defcon': SimpleNamespace(dispersion_r=4.)}
    scored, draws = pipeline._simulate_points(frame, probability, states)
    np.testing.assert_allclose(scored['exp_appearance_pts'], 1.5, atol=.02)
    assert (scored.loc[[1, 3], 'exp_cs_pts'] > 0).all()
    np.testing.assert_allclose(scored['exp_total_pts'], draws['total_points'].mean(axis=0))
    probability, _ = model.predict_distribution(frame, lineup_p_start=np.ones(4), lineup_weight=1.)
    # _match_forecast has [FWD, DEF, FWD, DEF]: DEF starters hit 60+ more often than FWD.
    np.testing.assert_allclose(probability[:, 2], [.9, .94, .9, .94])


def test_chart_consumes_saved_totals_and_dgw_sum_without_resampling(tmp_path):
    from src.viz import _build_player_data, generate_distribution_html
    frame = _match_forecast().iloc[:2].copy()
    frame['player_id'] = 1
    frame['player_name'] = 'Same player'
    frame['fpl_position'] = 'DEF'
    frame['fixture_num'] = [1, 2]
    frame['_sim_idx'] = [0, 1]
    totals = np.array([[0., 2.], [2., 4.], [8., 0.], [3., 2.]])
    prediction = frame.iloc[:1].copy()
    prediction['exp_total_pts'] = totals.sum(axis=1).mean()
    sims = {key: np.zeros((4, 2)) for key in ('goals', 'assists', 'cs', 'bonus')}
    sims['total_points'] = totals
    state = np.random.get_state()
    players, distributions = _build_player_data(prediction, sims, 10, frame)
    np.testing.assert_array_equal(distributions[0], totals.sum(axis=1))
    assert players[0]['exp_pts'] == prediction['exp_total_pts'].iloc[0]
    np.testing.assert_array_equal(state[1], np.random.get_state()[1])
    output = tmp_path / 'distributions.html'
    generate_distribution_html(prediction, sims, output_path=output,
                               gameweek=4, predictions_per_fixture=frame,
                               squad={'sentinel': 'must be ignored'})
    html = output.read_text(encoding='utf-8')
    assert '4 Monte Carlo simulations' in html
    assert '__N_SIMS__' not in html
    assert 'including non-appearances' in html
    assert 'P10-P90 range' in html
    assert 'const stats = `E[pts]=' not in html
    assert '.text(stats)' not in html
    assert '90% CI' not in html
    assert 'Optimal Squad' not in html
    assert '__SQUAD__' not in html
    assert 'sq-wrap' not in html


def test_distribution_support_panels_show_samples_review_and_fixtures():
    from src.viz import (
        _build_fixture_forecasts_html,
        _build_last_gw_html,
        _build_metrics_html,
    )

    frame = _match_forecast()
    fixture_html = _build_fixture_forecasts_html(frame, gameweek=2)
    assert 'GW2 Fixture Forecasts' in fixture_html
    assert 'Alpha' in fixture_html and 'Beta' in fixture_html
    assert '1.50 &ndash; 0.80' in fixture_html
    assert 'CS 45%' in fixture_html and 'CS 25%' in fixture_html
    assert 'before player-minute risk' in fixture_html

    metrics = {
        'sections': [{
            'title': 'Sub-Models (Holdout Test Set)',
            'rows': [
                {'model': 'Minutes', 'metric': 'Huber Loss', 'score': '121.1772'},
                {'model': 'Goals', 'metric': 'Poisson Dev', 'score': '0.4000'},
            ],
        }],
        'calibration': None,
        'sample_info': {
            'evaluation': {
                'train_player_rows': 66797,
                'train_team_sides': 4616,
                'train_span': '2020/2021 through 2026/2027 GW3',
                'test_player_rows': 307,
                'test_team_sides': 20,
                'test_span': '2026/2027 GW4',
            },
            'models': {
                'goals': {'train': 66797, 'test': 307, 'unit': 'player apps'},
                'minutes': {
                    'train': 66797, 'test': 307, 'unit': 'played apps',
                    'detail': 'appearance grid: 106,087 (42,802 DNP)',
                },
            },
            'final_training': {
                'player_rows': 67104,
                'team_sides': 4636,
                'span': '2020/2021 through 2026/2027 GW4',
                'appearance_grid_rows': 106474,
                'appearance_grid_nonappearances': 42901,
            },
        },
    }
    metrics_html = _build_metrics_html(
        metrics, predictions=frame, predictions_per_fixture=frame, gameweek=2)
    assert 'Evaluation &amp; Training Samples' in metrics_html
    assert '66,797 &rarr; 307' in metrics_html
    assert 'appearance grid: 106,087 (42,802 DNP)' in metrics_html
    assert '67,104 appearances' in metrics_html
    assert '106,474 eligible player-fixture rows' in metrics_html
    assert '4 current players across 1 fixtures' in metrics_html

    review_html = _build_last_gw_html({
        'gameweek': 1,
        'rows': [{
            'player_name': 'Previous Star', 'team': 'Alpha', 'position': 'MID',
            'predicted': 6.2, 'actual': 8.0, 'minutes': 90,
        }],
        'mean_predicted': 6.2,
        'mean_actual': 8.0,
    })
    assert 'GW1 Top 10' in review_html
    assert 'Previous Star' in review_html


def test_five_week_calls_same_simulator():
    from src.five_week import FiveWeekForecaster
    from src.pipeline import FPLPipeline
    from types import SimpleNamespace
    frame = _match_forecast()
    probability = np.tile([.1, .1, .2, .6], (4, 1))
    states = np.array([0., 20., 70., 88.])
    pipeline = FPLPipeline(n_sims=100)
    pipeline.models = {'bonus': _bonus_model(100), 'defcon': SimpleNamespace(dispersion_r=4.)}
    forecaster = object.__new__(FiveWeekForecaster)
    forecaster.pipeline, forecaster.n_sims, forecaster.seed = pipeline, 100, 42
    forecaster.role_model = SimpleNamespace(state_minutes=states)
    horizon_draws = forecaster._simulate(frame, probability, 5)
    _, weekly_draws = pipeline._simulate_points(frame, probability, states,
                                                n_simulations=100, seed=42 + 5 * 1009)
    for i in range(4):
        np.testing.assert_array_equal(horizon_draws[i], weekly_draws['total_points'][:, i])


def test_saved_dgw_arrays_sum_by_player_id_without_fixture_frame():
    from src.viz import _build_player_data
    frame = _match_forecast().iloc[:1].copy()
    frame['exp_total_pts'] = 4.
    draws = np.array([[0., 2.], [2., 4.]])
    sims = {key: np.zeros((2, 2)) for key in ('goals', 'assists', 'cs', 'bonus')}
    sims.update(total_points=draws, player_names=[frame.iloc[0]['player_name']] * 2,
                player_ids=[frame.iloc[0]['player_id']] * 2)
    players, totals = _build_player_data(frame, sims, 10)
    np.testing.assert_array_equal(totals[0], [2., 6.])
    assert players[0]['exp_pts'] == 4.


def test_optimizer_does_not_discount_new_points_twice():
    from src.optimizer import optimize_squad
    rows = []
    for position, count in [('GK', 2), ('DEF', 5), ('MID', 5), ('FWD', 3)]:
        for i in range(count):
            rows.append({'player_id': len(rows), 'player_name': f'{position}{i}',
                         'fpl_position': position, 'team': f'Club{len(rows) // 3}',
                         'price': 4., 'pred_appear_prob': .5,
                         'exp_total_pts': 4., 'exp_total_pts_uncond': 4.})
    frame = pd.DataFrame(rows)
    result = optimize_squad(frame, verbose=False)
    assert result['squad']['exp_pts_uncond'].eq(4.).all()
    legacy = optimize_squad(frame.drop(columns='exp_total_pts_uncond'), verbose=False)
    assert legacy['squad']['exp_pts_uncond'].eq(2.).all()


def test_lineup_probability_is_joint_and_availability_is_applied_once():
    from src.models.minutes import MinutesModel
    from types import SimpleNamespace
    model = MinutesModel()
    model.is_fitted = True
    model.classifier = SimpleNamespace(predict_proba=lambda frame: np.full(len(frame), .5))
    model.starter_model = SimpleNamespace(predict=lambda frame: np.full(len(frame), 90.))
    model.sub_model = SimpleNamespace(predict=lambda frame: np.full(len(frame), 20.))
    frame = _match_forecast()
    probability, _ = model.predict_distribution(
        frame, appear_prob=np.full(4, .2), lineup_p_start=np.ones(4),
        lineup_weight=1., availability=np.array([1., .5, 0., 1.]))
    np.testing.assert_allclose(probability[0], [.05, .05, .9])
    np.testing.assert_allclose(probability[1], [.525, .005, .47])
    np.testing.assert_allclose(probability[2], [1., 0., 0.])
    np.testing.assert_allclose(probability.sum(axis=1), 1.)
    # The weight hedges who starts, not whether a listed starter plays.
    hedged, _ = model.predict_distribution(
        frame, appear_prob=np.full(4, .2), lineup_p_start=np.ones(4), lineup_weight=.7)
    np.testing.assert_allclose(1 - hedged[:, 0], .95)
    np.testing.assert_allclose(hedged[:, 2], .3 * .2 * .5 + .7 * np.array([.9, .94, .9, .94]))


def test_bonus_baseline_removes_shared_penalties_before_simulation():
    from src.models.bonus import BaselineBPSModel
    frame = pd.DataFrame({
        'position': [1], 'minutes': [90], 'goals': [1], 'assists': [0],
        'opponent_goals': [2], 'yellow_cards': [1], 'red_cards': [0], 'bps': [10.]})
    # DEF goal +12, conceded -8, yellow -3: events contribute +1, baseline is 9.
    np.testing.assert_allclose(BaselineBPSModel()._compute_baseline_bps(frame), [9.])


def test_bonus_baseline_uses_2026_penalty_and_goalkeeper_save_rules():
    from src.models.bonus import BaselineBPSModel
    frame = pd.DataFrame({
        'season': ['2026/2027', '2026/2027'],
        'fpl_position': ['FWD', 'GK'],
        'minutes': [90, 90], 'goals': [1, 0], 'penalty_goals': [1, 0],
        'assists': [0, 0], 'opponent_goals': [1, 1],
        'yellow_cards': [0, 0], 'red_cards': [0, 0],
        'saves': [0, 4], 'saves_inside_box': [0, 3],
        'saved_penalties': [0, 0], 'bps': [8., 5.],
    })
    # Penalty goal is +12 for a forward. GK events are -4 conceded +8 saves
    # +3 inside-box saves, so both residual baselines are allowed to be -4/-2.
    np.testing.assert_allclose(
        BaselineBPSModel()._compute_baseline_bps(frame), [-4., -2.])


def test_bonus_simulation_scores_penalties_and_goalkeeper_saves_in_bps():
    frame, model = _match_forecast(), _bonus_model(300)
    frame['season'] = '2026/2027'
    frame['penalty_goal_share_roll10'] = [1., 0., 0., 0.]
    frame['inside_box_save_share_roll5'] = [0., 1., 0., 0.]
    frame.loc[0, 'fpl_position'] = 'FWD'
    frame.loc[1, 'fpl_position'] = 'GK'
    frame.loc[1, 'pred_exp_saves'] = 5.
    probability = np.tile([0., 0., 1.], (4, 1))
    states = np.tile([0., 20., 90.], (4, 1))

    draws = model.simulate(frame, probability, states, seed=19)

    np.testing.assert_array_equal(draws['penalty_goals'][:, 0], draws['goals'][:, 0])
    np.testing.assert_array_equal(draws['saves_inside_box'][:, 1], draws['saves'][:, 1])
    np.testing.assert_array_equal(draws['save_bps'][:, 1], 3 * draws['saves'][:, 1])


def test_lineup_surname_fallback_matches_our_surname_only():
    from src.lineups import match_lineups, build_overrides
    predictions = pd.DataFrame({
        'player_name': ['Bradley Barcola', 'Virgil van Dijk'],
        'team': ['Liverpool', 'Liverpool'],
    })
    lineups = pd.DataFrame({
        'team': ['Liverpool', 'Liverpool', 'Liverpool'],
        'player_name': ['Bradley Barcola', 'Conor Bradley', 'Virgil van Dijk'],
        'status': [np.nan, 'OUT', np.nan],
        'is_predicted_starter': [True, False, True],
    })
    matched = match_lineups(lineups, predictions, verbose=False)
    assert matched['matched_name'].tolist() == ['Bradley Barcola', None, 'Virgil van Dijk']
    overrides = build_overrides(matched, predictions, verbose=False)
    assert overrides['lineup_available'].isna().all()
    assert overrides['lineup_p_start'].tolist() == [1.0, 1.0]


def test_gw1_display_roles_keep_weekly_mass_and_split_sixty_plus_by_horizon():
    from src.five_week import weekly_display_roles
    weekly = np.array([[.1, .2, .7], [1., 0., 0.]])
    horizon = np.array([[.3, .1, .15, .45], [.5, .2, 0., 0.3]])
    roles = weekly_display_roles(weekly, horizon)
    np.testing.assert_allclose(roles.sum(axis=1), 1.)
    np.testing.assert_allclose(roles[:, :2], weekly[:, :2])
    np.testing.assert_allclose(roles[0, 2:], [.7 * .25, .7 * .75])
    np.testing.assert_allclose(roles[1, 2:], [0., 0.])


def test_review_grades_the_last_pre_deadline_run_and_matches_names_unambiguously(tmp_path):
    import json
    from datetime import datetime, timezone
    from src.pipeline import FPLPipeline

    pipeline = FPLPipeline(str(tmp_path))
    deadline = datetime(2026, 10, 17, 10, 0, tzinfo=timezone.utc)
    for name, saved in (('gw7_a', deadline.replace(day=15)), ('gw7_b', deadline.replace(day=16)),
                        ('gw7_c', deadline.replace(day=18))):
        run = tmp_path / 'runs' / name
        run.mkdir(parents=True)
        (run / 'predictions.csv').write_text('player_name\n')
        local = saved.astimezone().replace(tzinfo=None).isoformat()
        (run / 'meta.json').write_text(json.dumps({'season': '2026/2027', 'timestamp': local}))
    assert pipeline._pre_deadline_run(7, '2026/2027', deadline).name == 'gw7_b'
    assert pipeline._pre_deadline_run(7, '2025/2026', deadline) is None

    act = pd.DataFrame({
        'player_name': ['Gabriel Martinelli Silva',
                        'António João Pereira de Albuquerque Tavares da Silva', 'Bruno Borges Fernandes'],
        'web_name': ['Martinelli', 'Silva', 'B.Fernandes'],
    })
    hits = FPLPipeline._match_fpl_actuals(['António Silva', 'Bruno Fernandes', 'Silva Junior'], act)
    assert hits == [1, 2, None]


def test_simulation_conserves_team_goals_and_adds_baseline_bps_noise():
    from src.models.bonus import BonusModel
    n_players = 14
    frame = pd.DataFrame({
        'player_id': range(n_players),
        'player_name': [f'P{i}' for i in range(n_players)],
        'team': ['Alpha'] * n_players,
        'opponent': ['Beta'] * n_players,
        'match_id': [1] * n_players,
        'season': ['2026/2027'] * n_players,
        'gameweek': [15] * n_players,
        'is_home': [1] * n_players,
        'fpl_position': ['FWD'] * 2 + ['MID'] * 6 + ['DEF'] * 5 + ['GK'],
        'pred_minutes': [80.] * n_players,
        'pred_appear_prob': [0.85] * n_players,
        'pred_team_goals': [1.8] * n_players,
        'pred_goals_against': [1.0] * n_players,
        'pred_cs_prob': [np.exp(-1.0)] * n_players,
        # Unconditional player goal means sum to ~1.9 (> lam=1.8).
        'pred_exp_goals': [0.55, 0.40] + [0.16] * 6 + [0.05] * 5 + [0.0],
        'pred_exp_assists': [0.15] * 8 + [0.05] * 5 + [0.0],
        'pred_exp_defcon': [0.] * n_players,
        'pred_yellow_prob': [0.] * n_players,
        'pred_red_prob': [0.] * n_players,
        'pred_exp_saves': [0.] * n_players,
        'minutes_roll5': [80.] * n_players,
        'lifetime_appearances': [20.] * n_players,
    })
    model = BonusModel(n_simulations=6000)

    class Baseline:
        def predict(self, df):
            # Player 0 has 16 BPS, Player 1 has 15 BPS; others 10.
            out = np.full(len(df), 10.)
            out[0], out[1] = 16., 15.
            return out

    model.baseline_model = Baseline()
    model.is_fitted = True
    prob = np.tile([0.15, 0.10, 0.75], (n_players, 1))
    states = np.tile([0., 25., 85.], (n_players, 1))
    draws = model.simulate(frame, prob, states, seed=11)
    # Without Jensen clipping, simulated team player goals conserve lam (~1.8).
    assert draws['goals'].sum(axis=1).mean() == pytest.approx(1.8, abs=0.06)

    # Zero-goal match: stochastic baseline BPS noise prevents P0 from sweeping 100%.
    quiet = frame.iloc[:4].copy()
    quiet['pred_team_goals'] = 0.001
    quiet['pred_goals_against'] = 0.001
    quiet['pred_exp_goals'] = 0.0
    quiet['pred_exp_assists'] = 0.0
    quiet['fpl_position'] = 'MID'
    q_draws = model.simulate(quiet, np.tile([0., 0., 1.], (4, 1)),
                             np.tile([0., 20., 90.], (4, 1)), seed=12)
    p0_top = (q_draws['bonus'][:, 0] == 3).mean()
    p1_top = (q_draws['bonus'][:, 1] == 3).mean()
    assert 0.30 < p0_top < 0.70
    assert 0.25 < p1_top < 0.65


def test_lineup_matcher_drops_non_target_fixtures():
    from src.lineups import match_lineups
    predictions = pd.DataFrame({
        'player_name': ['Bryan Mbeumo', 'Jordan Pickford'],
        'team': ['Brentford', 'Everton'],
        'opponent': ['Manchester United', 'Liverpool'],
    })
    lineups = pd.DataFrame({
        'fixture': [0, 0, 1, 2],
        'team': ['Brentford', 'Everton', 'Brentford', 'Everton'],
        'player_name': ['Bryan Mbeumo', 'Jordan Pickford', 'Bryan Mbeumo', 'Jordan Pickford'],
        'is_predicted_starter': [True, True, True, True],
    })
    out = match_lineups(lineups, predictions, verbose=False)
    # Fixture 0 (stale Brentford vs Everton) must be dropped; fixtures 1 & 2 kept.
    assert set(out['fixture']) == {1, 2}
    assert out['matched_name'].tolist() == ['Bryan Mbeumo', 'Jordan Pickford']


def test_sync_gw1_from_weekly_run_aligns_xpts_and_recomputes_totals(tmp_path):
    import json
    from src.five_week_viz import sync_gw1_from_weekly_run

    forecasts = {}
    for gw in (18, 19, 20):
        frame = pd.DataFrame([{
            "player_id": 101,
            "player_name": "Erling Haaland",
            "team": "Manchester City",
            "fpl_position": "FWD",
            "opponent": "Everton",
            "is_home": 0,
            "pred_appear_prob": 0.95,
            "pred_minutes_uncond": 80.0,
            "pred_minutes": 84.0,
            "pred_exp_goals": 0.50,
            "pred_exp_assists": 0.10,
            "pred_cs_prob": 0.40,
            "role_prob_0": 0.05,
            "role_prob_1": 0.05,
            "role_prob_2": 0.15,
            "role_prob_3": 0.75,
        }])
        forecasts[gw] = WeekForecast(frame, {0: np.array([2.0, 2.0, 6.0, 10.0], dtype=float)})
    payload = build_report_payload(forecasts, "2026/2027", {"selected": "durability"})
    assert payload["players"][0]["weeks"]["18"]["xpts"] == 5.0
    assert payload["players"][0]["five_week_total"] == 15.0

    # Create a canonical GW18 weekly run where ATGS boosted Haaland to 5.82 xPts
    run_dir = tmp_path / "gw18_run"
    sim_dir = run_dir / "simulations"
    sim_dir.mkdir(parents=True)
    pd.DataFrame([{
        "player_id": 101,
        "player_name": "Erling Haaland",
        "team": "Manchester City",
        "exp_total_pts": 5.82,
        "pred_appear_prob": 0.95,
        "pred_minutes_uncond": 82.0,
        "pred_minutes": 86.0,
        "pred_exp_goals": 0.68,
        "pred_exp_assists": 0.11,
        "pred_cs_prob": 0.42,
    }]).to_csv(run_dir / "predictions.csv", index=False)
    draws = np.array([2.0, 2.0, 6.0, 9.0, 10.1], dtype=float).reshape(-1, 1)
    np.save(sim_dir / "total_points.npy", draws)
    (sim_dir / "player_ids.json").write_text(json.dumps([101]), encoding="utf-8")
    (sim_dir / "player_names.json").write_text(json.dumps(["Erling Haaland"]), encoding="utf-8")

    synced = sync_gw1_from_weekly_run(payload, run_dir)
    assert synced == 1
    p = payload["players"][0]
    assert p["weeks"]["18"]["xpts"] == 5.82
    assert p["weeks"]["18"]["xg"] == 0.68
    assert p["weeks"]["18"]["distribution"]["mean"] == 5.82
    assert p["five_week_total"] == pytest.approx(5.82 + 5.0 + 5.0, abs=1e-2)
    assert p["total"]["mean"] == p["five_week_total"]
    assert p["average"]["mean"] == pytest.approx(p["five_week_total"] / 3, abs=1e-2)


def test_upcoming_odds_snapshot_saves_multi_gw_and_overlays_fresher_gw1(tmp_path):
    from unittest.mock import MagicMock, patch
    from src.odds import (
        attach_market_odds,
        blend_with_market,
        fetch_live_odds,
        load_latest_upcoming_odds,
    )

    api_events = [
        {
            "home_team": "Arsenal",
            "away_team": "Fulham",
            "commence_time": "2026-12-30T19:30:00Z",
            "bookmakers": [{
                "key": "pinnacle",
                "markets": [
                    {"key": "h2h", "outcomes": [
                        {"name": "Arsenal", "price": 1.45},
                        {"name": "Draw", "price": 4.50},
                        {"name": "Fulham", "price": 7.50},
                    ]},
                    {"key": "totals", "outcomes": [
                        {"name": "Over", "point": 2.5, "price": 1.75},
                        {"name": "Under", "point": 2.5, "price": 2.15},
                    ]},
                ],
            }],
        },
        {
            "home_team": "Liverpool",
            "away_team": "Coventry City",
            "commence_time": "2027-01-02T15:00:00Z",
            "bookmakers": [{
                "key": "pinnacle",
                "markets": [
                    {"key": "h2h", "outcomes": [
                        {"name": "Liverpool", "price": 1.25},
                        {"name": "Draw", "price": 6.20},
                        {"name": "Coventry City", "price": 11.0},
                    ]},
                    {"key": "totals", "outcomes": [
                        {"name": "Over", "point": 2.5, "price": 1.50},
                        {"name": "Under", "point": 2.5, "price": 2.60},
                    ]},
                ],
            }],
        },
    ]
    fake_resp = MagicMock()
    fake_resp.json.return_value = api_events
    fake_resp.headers = {"x-requests-remaining": "377"}
    fake_resp.raise_for_status.return_value = None

    gw18_fixtures = pd.DataFrame([{"home_team": "Arsenal", "away_team": "Fulham"}])
    with patch("requests.get", return_value=fake_resp):
        gw18_only = fetch_live_odds(
            fixtures=gw18_fixtures, gameweek=18, season="2026/2027",
            data_dir=tmp_path, api_key="test-key", snapshot=True, verbose=False,
        )

    # Target-GW return is still filtered to GW18 (1 match), while upcoming_*.csv preserves BOTH GW18 & GW19!
    assert len(gw18_only) == 1
    assert len(list((tmp_path / "odds").glob("upcoming_*.csv"))) == 1
    assert len(list((tmp_path / "odds").glob("gw18_*.csv"))) == 1

    upcoming = load_latest_upcoming_odds("2026/2027", data_dir=tmp_path, fallback_gameweek=18)
    assert len(upcoming) == 2
    assert set(upcoming["home_norm"]) == {"arsenal", "liverpool"}

    # Attaching multi-GW odds matches GW18 & GW19 and leaves GW20 (unposted) NaN -> pure model
    team_rows = pd.DataFrame([
        {"season": "2026/2027", "team": "Arsenal", "opponent": "Fulham", "is_home": 1},
        {"season": "2026/2027", "team": "Liverpool", "opponent": "Coventry City", "is_home": 1},
        {"season": "2026/2027", "team": "Chelsea", "opponent": "Everton", "is_home": 1},
    ])
    attached = attach_market_odds(team_rows, upcoming)
    assert np.isfinite(attached["mkt_goals_against"].iloc[0])
    assert np.isfinite(attached["mkt_goals_against"].iloc[1])
    assert np.isnan(attached["mkt_goals_against"].iloc[2])
    blended = blend_with_market(np.array([1.2, 1.2, 1.2]), attached["mkt_goals_against"].to_numpy(), weight=0.65)
    assert blended[0] != pytest.approx(1.2)
    assert blended[1] != pytest.approx(1.2)
    assert blended[2] == pytest.approx(1.2)


