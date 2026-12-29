from src.viz import _build_metrics_html


def test_clean_sheet_display_name_resolves_team_side_sample_counts():
    metrics = {
        'sections': [{
            'title': 'Sub-Models (Holdout Test Set)',
            'rows': [{'model': 'Clean Sheet', 'metric': 'Poisson Dev', 'score': '1.1098'}],
        }],
        'sample_info': {
            'models': {'clean_sheet': {'train': 4454, 'test': 200, 'unit': 'team-sides'}},
        },
    }

    html = _build_metrics_html(metrics)

    assert '4,454 &rarr; 200' in html
    assert 'team-sides' in html


def _free_hit_inputs():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    teams = [{'id': i, 'short_name': f'T{i:02d}'} for i in range(1, 11)]
    elements, rows = [], []
    for i in range(1, 121):
        typ = (1, 2, 2, 3, 3, 4)[i % 6]
        elements.append({'id': i, 'now_cost': int(rng.integers(40, 110)),
                         'element_type': typ, 'team': 1 + i % 10})
        rows.append({'fpl_id': i, 'web_name': f'P{i}', 'team': f'Team {1 + i % 10}',
                     'position': typ, 'expected_points': float(rng.uniform(0, 7))})
    fixtures = [{'team_h': h, 'team_a': h + 1} for h in range(1, 11, 2)]
    return pd.DataFrame(rows), {'teams': teams, 'elements': elements}, fixtures


def test_free_hit_pick_is_a_legal_squad():
    from src.optimizer import pick_free_hit
    export, bootstrap, fixtures = _free_hit_inputs()
    squad = pick_free_hit(export, 13, bootstrap=bootstrap, fixtures=fixtures)
    assert len(squad) == 15 and squad['price'].sum() <= 100.0
    assert squad['element_type'].value_counts().to_dict() == {1: 2, 2: 5, 3: 5, 4: 3}
    assert squad['team_id'].value_counts().max() <= 3
    xi = squad[squad['start'] == 1]
    assert len(xi) == 11 and (xi['element_type'] == 1).sum() == 1
    assert xi['captain'].sum() == 1 and xi['vice'].sum() == 1
    assert not (xi['captain'] & xi['vice']).any()
    # Backup keeper is 0, outfield bench is ordered 1-3, starters are -1.
    assert sorted(squad.loc[squad['start'] == 0, 'bench']) == [0, 1, 2, 3]
    assert (xi['bench'] == -1).all()
    assert squad['fixture'].str.match(r'T\d\d \((H|A)\)').all()


def test_distribution_page_has_four_tabs_with_free_hit_pitch(tmp_path):
    import numpy as np
    from src.optimizer import pick_free_hit
    from src.viz import generate_distribution_html
    from tests.test_five_week import _match_forecast
    export, bootstrap, fixtures = _free_hit_inputs()
    free_hit = pick_free_hit(export, 13, bootstrap=bootstrap, fixtures=fixtures)
    frame = _match_forecast()
    frame['fpl_position'] = 'MID'
    frame['_sim_idx'] = np.arange(len(frame))
    frame['exp_total_pts'] = 1.5
    sims = {key: np.zeros((4, len(frame))) for key in ('goals', 'assists', 'cs', 'bonus')}
    sims['total_points'] = np.tile(np.arange(4.)[:, None], (1, len(frame)))
    output = tmp_path / 'distributions.html'
    generate_distribution_html(frame, sims, output_path=output, gameweek=13,
                               predictions_per_fixture=frame, free_hit=free_hit)
    html = output.read_text(encoding='utf-8')
    for tab in ('players', 'teams', 'free-hit', 'performance', 'architecture'):
        assert f'data-tab="{tab}"' in html and f'id="tab-{tab}"' in html
    assert '<title>GW13 FPL Projections</title>' in html
    assert 'GW13 Free Hit Squad' in html
    assert html.count('class="fh-p"') == 15
    assert html.count('class="fh-badge">C<') == 1
    assert 'GW13 Fixture Forecasts' in html
    assert 'Model Architecture' in html
    for sub in ('goals', 'assists', 'minutes', 'defcon', 'team', 'bps', 'saves_cards'):
        assert f'data-arch-tab="{sub}"' in html and f'id="arch-sub-{sub}"' in html
    assert 'BonusModel.simulate()' in html
    assert 'Team G/A Reconciliation' in html
    assert 'Causal Penalty Allocation' in html
    assert '<!--__' not in html and '/*__ARCH' not in html and 'side-col' not in html

    # Guardrail: production reports (metrics + gameweek) must fail loudly if free_hit is omitted.
    import pytest
    with pytest.raises(ValueError, match="free_hit squad is required"):
        generate_distribution_html(
            frame, sims, output_path=output, gameweek=13,
            metrics={'sections': []}, predictions_per_fixture=frame,
        )


def test_architecture_tab_specs_stay_in_sync_with_neural_constants():
    from src.models import neural as n
    from src.viz_architecture import MODEL_ARCH_SPECS, build_architecture_html

    by_id = {s['id']: s for s in MODEL_ARCH_SPECS}
    assert set(by_id) == {'goals', 'assists', 'minutes', 'defcon', 'team', 'bps', 'saves_cards'}
    assert f"NP_GOALS_STATIC ({len(n.NP_GOALS_STATIC)})" in by_id['goals']['static_box']['dim_badge']
    assert f"ASSISTS_STATIC ({len(n.ASSISTS_STATIC)})" in by_id['assists']['static_box']['dim_badge']
    assert f"PLAYER_STATIC ({len(n.PLAYER_STATIC)})" in by_id['minutes']['static_box']['dim_badge']
    assert f"{len(n.TEAM_STATIC)} cols" in by_id['team']['static_box']['count']
    html = build_architecture_html("20,000")
    assert html.count('<svg ') == len(MODEL_ARCH_SPECS) + 1
    assert '20,000 Correlated Match Trials' in html


def test_architecture_svgs_are_valid_xml_and_jump_targets_resolve():
    import xml.etree.ElementTree as ET
    from src.viz_architecture import MODEL_ARCH_SPECS, _build_nn_svg, _build_pipeline_svg

    spec_ids = {s['id'] for s in MODEL_ARCH_SPECS}
    for spec in MODEL_ARCH_SPECS:
        root = ET.fromstring(_build_nn_svg(spec))
        assert root.tag.endswith('svg')

    pipe_root = ET.fromstring(_build_pipeline_svg())
    assert pipe_root.tag.endswith('svg')
    jumps = {el.attrib['data-jump'] for el in pipe_root.iter() if 'data-jump' in el.attrib}
    assert jumps == spec_ids
