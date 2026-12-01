# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FPL prediction pipeline: predicts Fantasy Premier League player points using FotMob match data. The production backend is a pure deep-learning system; the XGBoost models with Optuna tuning remain selectable.

## Model backend (`MODEL_BACKEND` in src/pipeline.py)

`'neural'` (default since GW11 2026/27) or `'xgboost'`. It decides what `train()`, `tune()`'s holdout and `predict()` use; everything downstream (lineup blending, availability, simulation, report, optimizer, five-week) runs unchanged on either backend. **There is no automatic fallback.** A neural failure (no CUDA GPU, a training error) raises. Holdout metrics are tagged `_backend`, and `get_viz_metrics()` refuses metrics from the other backend (untagged old runs count as XGBoost), so the first deploy after a switch must re-score the holdout.

**Neural system (`src/models/neural.py`, `NeuralSystem`).** No XGBoost output is used anywhere. Every network takes the row's engineered features (quantile-clipped, NaN flags, piecewise-linear encoding) plus history sequences. The sequences are the player's last 20 raw appearances, his club's last fixtures including weeks he didn't play, up to 30 squad-mates for the fixture, and both teams' last 10 matches, all cut at the row's deadline. Each sequence is encoded by a transformer or GRU, attention-pooled by the static features, and joined with its last token. The components:
- **Minutes:** a split P(60+|appears) BCE classifier plus start/sub minute regressors. P(60+) is averaged with a 3-class grid net (DNP / 1-59 / 60+ over every eligible fixture), which also gives P(appear).
- **Events:** per-90 Poisson rates on a log-minutes offset. Goals and defcon average single- and multi-task nets; assists, fouls, yellows and baseline BPS come from a multi-task net; saves is single-task.
- **Defcon dispersion:** the NB `r` comes from early-stopped nets on their own validation slice.
- **Goals conceded:** a no-offset team net.

`tune()` runs no Optuna search on this backend. It fits the fixed recipe on the training window and scores the holdout (~25 min). `train()` takes ~20 min on the GPU. `tuned_params` are carried but unused.

The recipe was frozen on two 10-GW windows (2025/26 GW29-38 and 2026/27 GW1-10). On the official window it beat XGBoost on minutes Huber (122.7 vs 126.0, z +4.2), saves MAE (1.354 vs 1.420, z +3.7) and defcon (2.273 vs 2.310). Points Poisson deviance (1.785 vs 1.806) and Spearman (.435 vs .426) were better, within noise. Goals and assists were tied. The neural system loses played-only points MAE by ~0.013, but MAE rewards predicting low and a constant 2 beats both models on it, so deviance and Spearman are the headline. Giving XGBoost the transferable ideas (rest-day and squad features, out-of-sample `r`, seed averaging) moved nothing, so the edge comes from the sequence formulation.

What mattered: training P(60+) with BCE only (a mixture-mean loss inflates it and wrecks points). The club-rest vs player-rest features, without which a season opener reads as a 90-day injury. Head biases initialised at the pooled rates. Refitting on all data for the early-stopped epoch count. Squad players with no appearance this season get their club's unused fixtures as calendar history (`Data.augment_unused`), or they read as ~90% likely to play. Encoder choice, bigger nets and player-id embeddings made no difference.

## Setup & Running

```bash
pip install pandas numpy xgboost scikit-learn scipy requests optuna lightgbm torch
```

Primary workflow is through `run_models.ipynb` or Python directly:
```python
from src.pipeline import FPLPipeline
pipeline = FPLPipeline('data')
pipeline.load_data()
pipeline.compute_features()
pipeline.tune(
    n_iter=100,
    use_subprocess=True,
    test_last_n_gameweeks=10,
    description='latest 10-GW cross-season holdout',
)
pipeline.train()
predictions = pipeline.predict(gameweek=5, season='2026/2027')
```

CLI scripts: `python scripts/tune.py`, `python scripts/train.py`, `python scripts/predict.py`
Data scraping: `python scrape_update_data.py --gameweek 28` or `--auto`

## Architecture

### Pipeline stages (src/pipeline.py)
`load_data()` → `compute_features()` → `tune()` → `train()` → [`load_lineups()`] → `predict()` → [`optimize_squad()`]

**Dependency order matters in both tuning and training**: MinutesModel first (generates `pred_minutes`), then CleanSheetModel (generates `pred_team_goals` via TimeSeriesSplit OOF). Goals and Assists models consume both `pred_minutes` and `pred_team_goals` as features. During tuning, OOF predictions from minutes and clean_sheet are generated on the training set so downstream models tune against realistic (noisy) feature values rather than ground truth.

### Model hierarchy (src/models/)
- **BaseModel** (`base.py`): Abstract class with XGBoost + minute-weighted training, or an unweighted per-90 exposure offset when `EXPOSURE_OFFSET = True` (no scaler — trees don't need it). Subclasses define `FEATURES`, `TARGET`, and `_get_y_max()`.
- **BaseModel subclasses**: GoalsModel (Poisson objective on raw match counts), AssistsModel (Poisson objective on raw match counts), DefconModel (Poisson objective on raw defensive contribution counts, uses `pred_minutes` as feature), SavesModel — all follow the same fit/predict pattern.
- **CardsModel** (`cards.py`): XGBoost binary classifier (`binary:logistic`) on actual yellow card data from the FPL API. Requires `yellow_cards` column — `load_data()` merges this via `merge_fpl_card_data()` and will raise if the FPL API is unreachable. Red cards use fouls-based prediction (too rare for classification). Not part of the tuning loop.
- **AppearClassifier** (`minutes.py`): XGBoost binary classifier for P(minutes >= 1) — the only model trained on non-appearances. Its training set is the calendar grid from `features.build_appearance_grid()`, not the per-match frame, because a frame of appearances contains no counterexamples. Isotonic-calibrated against the most recent season (raw XGB put P(blank) at .090 for likely starters whose actual rate was .050, which would double every bench weight). Exposed via `MinutesModel.predict_appear_proba()`; `predict()` is untouched and still returns E[minutes | appears], so no downstream model needs retuning. Not part of the tuning loop.
- **Custom models** (don't inherit BaseModel): MinutesModel (custom capping logic), CleanSheetModel (Poisson regression for goals-against lambda with a shift-safe 30/90-match matchup prior used only as XGBoost's log base margin, league home/away xG context, and team-level aggregates), BonusModel (Monte Carlo BPS simulation — simulates goals, assists, clean sheets, **and yellow cards** per match, then ranks BPS to award 3-2-1 bonus).

- **Per-90 exposure offset** (`EXPOSURE_OFFSET = True` on Goals, Assists, Defcon): the booster fits a per-90 rate with `base_margin = log(minutes/90)` — actual minutes in training, `pred_minutes` at inference — and no minute weights. The old minute-weighted count fit over-predicted cameos (OOF goals at <=30 predicted minutes: .151 vs .064 actual) and defcon by ~20%. The tuner uses the same offset via `ExposureXGBRegressor`, which carries the two exposure columns as the last two columns of X. Saves still uses the old fit.
- **Penalty features** for goals (`pen_xg_per90_roll10/30`, `lifetime_pen_xg_per90`, `pen_share_roll30`, from `xg - npxg`): goals include penalties but the npxG rates do not, which was the main cause of elite under-prediction. A shrunk finishing-skill feature was tried and had no effect.
- On the GW7 retune (latest 10 GWs held out) these took points MAE ex-bonus 1.741→1.681 and points Poisson deviance 1.827→1.806.

- **Neural event blend** (`sequence.py`, `EventBlend`) — **currently off** (`NEURAL_EVENT_WEIGHTS` all 0). When on, `train()` and the holdout evaluation finish by fitting `NeuralPlayerModel` — a transformer over each player's last 20 raw appearances, attention-pooled by the engineered features plus `pred_team_goals` — and blending its per-90 rates x `pred_minutes` 50/50 with the XGBoost goals, assists, defcon and saves expectations (`NEURAL_EVENT_WEIGHTS` in `pipeline.py`; 0 restores pure XGBoost). Minutes, appearance, clean sheets, cards and bonus stay XGBoost. Tuning is unchanged: Optuna still tunes only the XGBoost side. On two 10-GW holdouts (2025/26 GW25-34 and GW35 through 2026/27 GW6) the 50/50 blend beat XGBoost on every event metric and on points MAE (1.741→1.706, 1.739→1.706), Spearman and points Poisson deviance. Neural-only won the latest window but lost goals on the earlier one, notably in the top 10%, which is why it is blended. Those gains turned out to be mostly the NN avoiding XGBoost's minute-weighting bias: after the offset fix and retune, XGBoost alone matched or beat the blend (window A goals .3824 vs .3803 blended, points MAE 1.681 vs 1.684; window B XGBoost better everywhere), so the blend was switched off. Saves is the one exception: the NN improved saves MAE in both windows (1.359→1.350, 1.355→1.335 at 0.5), but not enough to move points. History tokens use only results known at each row's deadline. Adds ~8 min of CPU training to `train()` and to the holdout evaluation.

The clean-sheet prior is not also a selectable feature and is not blended into
the booster output a second time. `team_xga_roll30` remains a model feature;
the longer 90-match window stabilizes the base prior. Clean-sheet probability
is `exp(-lambda)` from the final predicted mean goals conceded.

### Feature engineering (src/features.py)
120+ features computed with rolling windows (3, 5, 10 games). **All rolling features use `shift(1)`** to prevent data leakage. Key groups: per-90 rolling rates, player share of team output, form trends, xG overperformance, team/opponent rolling stats, interaction features, lifetime profiles, current-season context.

Per-90 stats are capped (e.g., xg_per90 at 2.0) to prevent inflation from low-minute appearances.

**Manager embeddings (`add_manager_embeddings`, end of `compute_rolling_features`)**: 8-dim PCA over rolling-20-prior manager stats. For each (manager, match) the pipeline builds a per-game vector covering minute distribution (mean/median/std/max, num_players_used, num_full_90, num_subs_made, mins_concentration_top11, mins_entropy), goals for/against, and parsed formation (def/mid/fwd counts). Each manager's rolling-20 mean is computed with `shift(1)` (strictly prior); managers with fewer than 3 prior games get a zero vector (interim protection). PCA is fit on all valid rows; the same basis is reused at predict time. For the next-GW synthetic rows the prior manager is assumed to continue, and their *current* rolled state (last 20 played games, no shift) is projected through the trained PCA. Manager identity for an upcoming match is treated as a known input — every numeric feature is still derived from games strictly before the row's own match. Outputs are 8 columns (`manager_emb_0..7`) added to every model's `FEATURES` list. Source data: `data/match_managers.csv`, derived once from the raw JSONs in `data/matches/raw/`.

### Tuning (dependency-ordered, Optuna with integrated feature selection)
Tuning follows the model dependency chain with OOF feature propagation:
1. **Minutes** tunes first → generates OOF `pred_minutes` on training set
2. **Clean sheet** tunes next → generates OOF `pred_team_goals` on training set
3. **Goals, Assists, Defcon, Saves** tune using OOF predictions as features (matches inference conditions)

**Goals, assists and defcon use no feature selection** (subprocess tune path,
`SELECT_FEATURES`): every candidate in `FEATURES` goes in and Optuna tunes only the
tree parameters, with column subsampling and regularisation handling the heavily
correlated windows. On three 10-GW holdouts the old top-N selection tied
all-features (within ±0.5% deviance) while its ranking ignored the exposure offset
and saw the CV folds. Saves still ranks features five ways (xgb_gain, xgb_cover,
lgbm, permutation, mutual_info) once on the full tuning window, and Optuna picks
`feat_method` and `n_features` alongside the tree parameters via five-fold
temporal CV. Protected features (`pred_minutes`, `pred_team_goals`) are always
included and don't count toward the feature count.

**Role-mix features** (`{gk,def,mid,fwd}_share_roll5`, goals and assists): share of
the last five prior matches at each FotMob role (`prior_stat`, so never the
match's own role). FotMob roles are sticky (0.6% of matches differ from the
previous one); Mbeumo, Saka and Semenyo are FWD. Without them the goals model
over-predicted defenders' goals by ~25% (DEF convert below their xG).

Loss functions per model: Poisson deviance (goals, assists, defcon, clean sheet), MAE (saves), Huber (minutes). Goals, Assists, and Defcon use `count:poisson` objective + Poisson deviance eval metric on raw match counts (0, 1, 2, ...) with a log-minutes exposure offset, so the booster learns a per-90 rate and expected counts scale with `pred_minutes`.

For weekly evaluation, set `test_last_n_gameweeks=10`. It holds out the latest
ten completed season/gameweek pairs in chronological order, crossing the season
boundary when needed, then refits production models on all completed data after
the untouched holdout has been scored.

### Prediction flow
Goals, Assists, and Defcon models output expected match counts (per-90 rate x `pred_minutes`/90 via the offset). Goals/Assists are mapped to FPL points using position-specific multipliers. Defcon counts are drawn from a Negative Binomial in the Monte Carlo simulation, and `pred_defcon_prob` is P(defcon >= threshold | appears) read off those same draws, so it mixes over minutes states. The analytic NB at E[minutes] is overconfident with a tight `r`. The dispersion `r` is estimated from Pearson residuals during `fit()`. It is scored at actual minutes, never `pred_minutes` (doing so let minutes-model misses read as dispersion: r=0.67, which capped P(hit) near .35). It uses 60+ minute rows only, because cameo counts don't scale with minutes (Pearson r 0.9 below 60, against ~17 above). Across the two 10-GW windows this took hit log loss .341→.328 and .349→.339, and points MAE 1.644→1.638 and 1.671→1.665. A per-90 player-rate prior in the defcon base margin was tried and rejected: the mean is already unbiased by player rate at actual minutes. BonusModel uses Monte Carlo simulation of match outcomes.

## Key Conventions

- Position codes: 0=GK, 1=DEF, 2=MID, 3=FWD
- Team names are normalized to lowercase for matching
- `player_id` = `player_name_team` (composite key)
- Each model class defines its own `FEATURES` list and `TARGET` column
- `selected_features` from Optuna-selected ranking stored in tuned params and used at train time
- GK-specific models (Saves) filter to `is_gk == 1`
- Training samples weighted by minutes played relative to mean, except offset rate models (goals, assists, defcon), which are unweighted
- `use_subprocess=True` in tune() for memory isolation
- **Do not create new files** unless explicitly asked — use existing files, inline scripts (`python -c` or stdin heredoc), or the notebook

## Testing

Run the full pytest suite. Temporal leakage, clean-sheet prior/base-margin, match
simulation, and distribution-report contracts have targeted regression tests.

**Name matching must pass before every deploy push.** `_build_test_set` drops a
current player it cannot find in the FPL squads as departed, so a FotMob/FPL
spelling difference silently removes a real player from the weekly and five-week
projections (GW10 2026/27 lost 11, including Josh King and Joe Willock). Misses
are retried within the player's club by `match_within_club()` (nicknames,
hyphenated or shortened surnames, transliterations); the review panel's
`_match_fpl_actuals`, the RotoWire `match_lineups` and the optimizer's
`attach_prices` use the same fallback. `audit_fpl_coverage()` lists fit
FPL players with minutes but no prediction, and
`tests/test_name_matching.py::test_latest_run_covers_every_fit_fpl_player` runs
it live on the newest saved run. Rectify failures in the matcher or
`data/fpl_name_overrides.json`, never by skipping the test.

## Experiment Logging

All tuning runs are auto-logged to `data/experiments.db` (SQLite). Each run captures: CV scores, test metrics, hyperparams, selected features, and FPL points MAE (actual vs predicted).

### Quick reference
```python
pipeline.tune(n_iter=100, use_subprocess=True, description='my experiment')
pipeline.experiment_history()          # all runs as DataFrame
pipeline.experiment_history('goals')   # filter to one model
pipeline.best_run('goals')            # best test score for a model
```

### CLI
```bash
python scripts/experiment.py -t 100 -d "baseline"           # run experiment
python scripts/experiment.py --history                       # show all runs
python scripts/experiment.py --best                          # best per model
python scripts/experiment.py --compare 3                     # compare last 3 runs
python scripts/experiment.py -t 200 -m goals assists -d "more trials"  # specific models
```

### FPL Points MAE
Two values are tracked:
- **ex-bonus**: excludes bonus from both sides (apples-to-apples for tuned models)
- **inc-bonus**: includes actual bonus in target (shows full gap including bonus)

For agent-driven experimentation workflow, see `AGENTS.md`.

### FPL API data integration
`load_data()` automatically fetches yellow/red card data from the FPL API (`fetch_fpl_actual_points()`) and merges it into the training DataFrame by matching player name + team + gameweek. This enriches the FotMob data (which lacks card columns) with actual FPL yellow_cards and red_cards for the current season. The merge is cached to `data/fpl_actual_points.csv`. If the API is unreachable, `load_data()` will raise — internet access is required on first run (cached thereafter).

## Predicted lineups (src/lineups.py)

`pipeline.load_lineups(gameweek, season)` scrapes RotoWire's predicted XIs and **must be called before `predict()`**. Inference-only — no model is retrained and no feature changes, so `experiments.db` stays comparable.

**Why it exists.** At a season opener every feature is three months stale, so the minutes model cannot separate a nailed starter from a squad player and hedges on both. On GW1 2026/27 it projected Chelsea's backup striker at 65 minutes and the first-choice striker at 62, because the latter's late-season injury both idled him and depressed the rolling form the cap is computed from. A lineup feed supplies the one missing fact.

**How it injects.** Three points, all at predict time:
1. **`p_start` override** in `MinutesModel._blend` — the feed replaces the classifier's guess (1.0 in the XI, 0.10 benched). The two minute regressors are untouched; only the weight between them changes.
2. **Cold-start cap bypass** for confirmed starters. `_apply_caps` pins GW1 players to `minutes_roll5 * 1.2` and binds on 168/419 rows; a published XI is better evidence than the heuristic it substitutes for.
3. **`pred_appear_prob`** — a listed starter's appearance is floored at `LISTED_STARTER_APPEAR` (0.95), unhedged. Over GW1-10 2026/27, 93.9% of 2,145 predicted starters appeared (95.9% when scraped two hours out) and 83.5% played 60+. `OUT`/`SUS` → 0. A predicted starter flagged `QUES` gets `p_in_ques` 0.65: they appeared 70% and played 60+ 59% (n=70). A goalkeeper left out of a complete XI gets `p_out_gk` 0.03, and in live forecasts a keeper's appearance is capped at his 60+ probability / 0.983 (`cap_keepers`), because keepers are almost never brought on: backups had been given a 29% appearance chance against 2.8% actual.

**Hedging is applied to minutes, not to `p_start`** (`lineup_weight=0.7`). `_sharpen(temp=0.3)` is nearly a step function, so blending probabilities collapses back to the feed's answer and gives no hedge — the whole range `p_in` 0.75–0.99 moves blended minutes by 1.6 min, while `lineup_weight` moves it by 23.5. **Tune the weight, not the probabilities.** A GW1-7 2026/27 backtest (minutes model refit before each deadline, pre-deadline snapshot) kept 0.7 as the best weight for 60+ log loss and moved `p_in` 0.95→1.0 (.3385→.3233): listed starters played 60+ 89% of the time, matching `p60_given_start` 0.90 with no further discount.

**Benching is inferred from absence, so it is guarded.** A name that fails to match falls into the same bucket as a genuinely benched player, and the two causes are very different: either the player is outside our data entirely (promoted-club squad, new signing), in which case benching the rest of the club is fine — or he is in our data under a different spelling, in which case he is actually *starting* and we would be about to project a nailed starter as a 20-minute sub.

The surname test separates them. A club is safe to bench only if every unmatched starter has no surname collision in our squad for that club; a collision means it is ambiguous, and those clubs get positive starter overrides only. As of GW1 2026/27 there were **0 collisions across all 31 unmatched starters**, so this guard is precautionary and has not yet fired in practice.

**Names** come from the anchor `title` attribute (full name) plus a stable RotoWire id, never the abbreviated display text. `_fold()` extends `normalize_player_name` for letters NFD cannot decompose (ø, ß, æ, å, đ, ł) — without it Odegaard never matches Ødegaard.

**Validation runs automatically.** `evaluate_snapshots()` fires inside `load_lineups()`, joins past snapshots to real FotMob minutes, and reports start and appearance rates for predicted starters, QUES starters and injury-list players. It matches names against the whole squad (anyone with an appearance this season or last). An earlier version matched only against players who appeared that gameweek, so every listed player "appeared" by construction; the 0.99 floor and the decision to ignore QUES both came from that artefact. Quiet until a gameweek completes.

Snapshots go to `data/lineups/gw{N}_{timestamp}.csv`. RotoWire serves only the current slate, so **this history cannot be recovered later** — same constraint as prices. Scrape as late as possible before the deadline; late-kickoff fixtures are guesswork at deadline time.

## Squad optimization (src/optimizer.py)

`pipeline.optimize_squad(predictions, gameweek, season)` picks the best 15 under a £100.0m budget, solved exactly as a MILP via `scipy.optimize.milp` (no new dependency; `pulp` is not installed). Constraints: 2/5/5/3 by position, max 3 per club, valid XI shape, and starters must be in the squad.

Two things drive the objective:
- **Unconditional expected points.** `exp_total_pts` is built from `pred_minutes`, which is E[minutes | appears], so it is really E[points | appears] and overstates a fringe player by `1/p_appear`. The optimizer multiplies by `pred_appear_prob` first (column `exp_pts_uncond`).
- **Bench slots weighted by how often they actually play.** An outfield bench slot only scores via autosub, which needs a starter to blank, so slot *k* is weighted by P(at least *k* starters blank) — the exact Poisson-binomial tail over the XI's appearance probabilities. The backup GK is weighted separately by `1 - p_appear(GK1)`, which is why it converges to the £4.0m floor. Since the weights depend on the XI and the XI depends on the weights, the MILP is re-solved until the squad stops changing (typically 3 iterations).

**Captain is doubled in the objective** (`captain_multiplier=2.0`; set 1.0 to disable, 3.0 for Triple Captain). A binary captain variable, constrained to exactly one starter, contributes the extra multiple. You always captain someone, so those points are real and omitting them systematically undervalues premiums — on GW1 2026/27 it is the difference between Haaland being unaffordable at 1x and being picked and captained at 2x.

### Prices
Prices exist **only in the FPL API** (`bootstrap-static` → `now_cost`, in tenths); nothing in the repo stores them, and `fetch_fpl_prices()` requires internet. Joined to predictions by name via the same exact → web_name/second_name → token-subset cascade used for card data (~98.6% match; unmatched players are excluded and printed).

`snapshot_prices()` appends every fetch to `data/fpl_prices.csv` keyed by `(season, gameweek, fpl_id)`. **This is not recoverable retroactively** — the API serves per-gameweek price history only for the current season and drops it at rollover, keeping just `start_cost`/`end_cost` per player in `history_past`. Weekly snapshots are the only way to build price history.

## Visualization (src/viz.py)

`generate_distribution_html()` produces a standalone HTML file (`distributions.html`) split into four tabs: Player Projections (default: ridge plot / mobile cards), Teams (fixture forecasts), FH Squad (`free_hit=`, the `optimizer.pick_free_hit()` squad fplbench would build from `fpl_predictions.csv`, drawn on a pitch with club kits from `_KITS`) and Model Performance (previous-GW review, sample notes, metrics, calibration). Contents:
- D3.js ridge plot showing Monte Carlo points distributions for top outfield players
- Exact evaluation-vs-final-training sample descriptions
- Sub-model metrics with train/test counts, overall FPL points metrics, and calibration using the same holdout sample
- Previous-GW top 10 predicted-vs-actual table with minutes and deltas, plus played-only MAE (all predicted players with 1+ min, bonus included) for that GW and the season average of per-GW MAEs. Every GW is graded on its last run saved before the FPL deadline (`_pre_deadline_run`), never a post-deadline rerun, which can see published lineups; names are matched to FPL actuals unambiguously only (`_match_fpl_actuals`)
- Upcoming fixture mean-score table with both teams' clean-sheet odds
- Responsive layout — desktop ridge plot and mobile card layout are both embedded; the correct one is selected at load time based on viewport width

The support panels are fed by `pipeline.get_viz_metrics()`,
`pipeline.get_last_gw_review(...)`, and
`pipeline.last_predictions_per_fixture`; never hard-code their values in HTML.
For GW2 or later, a missing previous-GW review or per-fixture frame is a deploy
failure, not a reason to silently omit a panel.

## Weekly Deploy Workflow

Use the `$deploy-predictions` skill to run the full weekly pipeline. It automates:
1. **Detect season and next gameweek** — derives the current season, queries FPL API for latest finished GW, compares against scraped data, and fails closed on a season mismatch
2. **Scrape** — `python scrape_update_data.py --auto` (Playwright + Cloudflare bypass on FotMob)
3. **Tune** (optional) — evaluates on the latest 10 completed GWs across seasons. On the neural backend this is holdout scoring only (~25 min GPU, no Optuna) and is required on the first deploy after a backend switch. On XGBoost it is the ~30-60 min Optuna tune.
4. **Train + predict + viz** — trains the active backend on all data (neural ~20 min GPU), predicts next GW, and generates the complete report described above. A rerun after the FPL deadline must reuse the last pre-deadline `data/lineups/gw{N}_*.csv` snapshot (`pipeline.last_lineups = pd.read_csv(...)`) instead of `load_lineups()`, which would scrape RotoWire's current slate.
5. **Save run** — `pipeline.save_run()` persists predictions, simulations, tuned params, and metrics to `data/runs/gw{N}_{timestamp}/`
6. **Deploy** — verifies desktop/mobile report content, copies pages to the website repo, and commits/pushes intentional FPL code and website changes to `main`

When tuning is split from training (steps 3a/3b in the skill), tuned params are serialized to `data/_latest_tuned_params.json` so a crash in the training step doesn't lose the tuning work.

The deploy also writes `fpl_predictions.csv` via `pipeline.export_fpl_predictions()`
and publishes it unlinked at `danielfindley.com/projects/fpl-predictions.csv`: one
row per FPL player whose club has a fixture, keyed by FPL id, with unconditional
expected points (0 for players without a prediction). It exists for benchmarks such
as fplbench.com, which grade every player with a fixture.

### Run directory structure (`data/runs/gw{N}_{timestamp}/`)
- `predictions.csv` — full prediction table
- `squad.csv` / `squad_meta.json` — optimized 15 with an `is_starter` flag, plus formation, cost, and the bench weights used
- `simulations/` — Monte Carlo simulation arrays (`.npy`)
- `tuned_params.json` — Optuna-selected hyperparams + features per model
- `test_metrics.json` — holdout test set metrics (sub-model + FPL points)
- `viz_metrics.json` — formatted metrics for the HTML viz
- `meta.json` — run metadata (description, timestamp)

## Data

- `data/players/player_stats.csv`: Player-match level FotMob stats (gitignored)
- `data/fixtures.csv`: Match schedule with gameweeks
- `data/fpl_actual_points.csv`: Cached FPL API data with yellow/red cards per gameweek
- **Gameweek is the one a match was played in, not FotMob's round.** `assign_played_gameweek()` in `load_data()` moves rescheduled fixtures (107 since 2020/21) to FPL's gameweek, taken by kickoff time from the `fpl_history` archive, or for later seasons by moving a match played 2.5+ days from its round's main block to the latest round already started. Otherwise the row's features freeze at the original round's deadline (median 38 days stale) and its FPL stats join the wrong gameweek. `fixtures.csv` still holds FotMob's `round`.
- `data/fpl_history/{YYYY-YY}_merged_gw.csv` + `_players_raw.csv`: per-GW FPL archive (vaastav/Fantasy-Premier-League) for 2020/21-2024/25, read by `load_fpl_history()`. Backfills **assists and yellow cards only** through the same `merge_fpl_card_data` join; bonus, BPS, reds and positions stay API-only, and the API cache wins for any season it holds. The assists target is FPL's count wherever matched (`fotmob_assists` keeps the original): FPL credits ~35% more assists than FotMob (rebounds from saved shots, won penalties), so the FotMob target under-predicted every player by ~25%.
- `data/fpl_prices.csv`: Weekly price snapshots keyed by (season, gameweek, fpl_id). Append-only; cannot be backfilled after a season rolls over.
- `data/lineups/gw{N}_{timestamp}.csv`: RotoWire predicted-XI snapshots (team, player, position code, is_predicted_starter, OUT/QUES/SUS status). Timestamped so repeated scrapes across a week can be compared. Also cannot be backfilled — the feed serves only the current slate.
- `data/tuning_results/`: Cached Optuna tuning results (JSON)
- `data/predictions/`: Output CSVs per gameweek (gitignored)
- `data/experiments.db`: Experiment log (SQLite, gitignored)
- `data/runs/`: Saved pipeline runs with predictions, simulations, params, metrics (gitignored)
- `data/matches/raw/{match_id}.json.gz`: Full FotMob match-details payloads, gzipped. Written by `scrape_update_data.py` on every fetch (both `--gameweek N` and `--auto` modes call `save_raw_match()`). Source of truth for fields not flattened into `player_stats.csv` — currently used by the manager-embedding feature to extract `content.lineup.{home,away}Team.coach` and `.formation`.
- `data/match_managers.csv`: Cache of (match_id, home/away team, manager id+name, formation) parsed from the raw JSONs. Rebuildable from raw at any time. Consumed by `add_manager_embeddings()` in `src/features.py`.
