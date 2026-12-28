"""Defensive contribution (defcon) prediction model — predicts raw match counts.

Uses Poisson objective for mean estimation (consistent even under overdispersion),
but Negative Binomial CDF for threshold probabilities to account for the heavy
overdispersion in defcon counts (var/mean ~ 2.5–3.3x).
"""
import numpy as np
import pandas as pd
from scipy.stats import nbinom
from .base import BaseModel


class DefconModel(BaseModel):
    """Predicts expected defensive contributions per match using Poisson objective on raw counts."""

    FEATURES = [
        # Raw defcon rolling counts
        'defcon_roll1', 'defcon_roll2', 'defcon_roll3', 'defcon_roll5', 'defcon_roll7', 'defcon_roll10',
        'defcon_last1',

        # Defcon per-90 rolling (rate features)
        'defcon_per90_roll1', 'defcon_per90_roll2', 'defcon_per90_roll3', 'defcon_per90_roll5', 'defcon_per90_roll7', 'defcon_per90_roll10',
        'hit_threshold_roll1', 'hit_threshold_roll2', 'hit_threshold_roll3', 'hit_threshold_roll5', 'hit_threshold_roll7', 'hit_threshold_roll10',

        # Component stats (rolling per-90 rates)
        'tackles_per90_roll1', 'tackles_per90_roll2', 'tackles_per90_roll3', 'tackles_per90_roll5', 'tackles_per90_roll7', 'tackles_per90_roll10',
        'interceptions_per90_roll1', 'interceptions_per90_roll2', 'interceptions_per90_roll3', 'interceptions_per90_roll5', 'interceptions_per90_roll7', 'interceptions_per90_roll10',
        'clearances_per90_roll1', 'clearances_per90_roll2', 'clearances_per90_roll3', 'clearances_per90_roll5', 'clearances_per90_roll7', 'clearances_per90_roll10',
        'blocks_per90_roll1', 'blocks_per90_roll2', 'blocks_per90_roll3', 'blocks_per90_roll5', 'blocks_per90_roll7', 'blocks_per90_roll10',
        'recoveries_per90_roll1', 'recoveries_per90_roll2', 'recoveries_per90_roll3', 'recoveries_per90_roll5', 'recoveries_per90_roll7', 'recoveries_per90_roll10',

        # Lifetime defensive profile
        'lifetime_minutes',
        'lifetime_defcon_per90',
        'lifetime_tackles_per90', 'lifetime_interceptions_per90', 'lifetime_clearances_per90',

        # Effective DefCon position: FPL when known, historical FotMob fallback
        'defcon_is_def', 'defcon_is_mid',

        # Opponent context (more attacks = more defensive actions)
        'opp_xg_roll1', 'opp_xg_roll2', 'opp_xg_roll3', 'opp_xg_roll5', 'opp_xg_roll7', 'opp_xg_roll10',
        'opp_goals_roll1', 'opp_goals_roll2', 'opp_goals_roll3', 'opp_goals_roll5', 'opp_goals_roll7', 'opp_goals_roll10',

        # Interaction (defensive work x opponent attacking strength)
        'defcon_x_opp_xg',

        # Form trend
        'defcon_trend',

        # Predicted minutes (from MinutesModel — trained first)
        'pred_minutes',

        # Match context
        'is_home',

        # Manager embeddings (8-dim PCA over rolling-20-prior manager stats)
        'manager_emb_0', 'manager_emb_1', 'manager_emb_2', 'manager_emb_3',
        'manager_emb_4', 'manager_emb_5', 'manager_emb_6', 'manager_emb_7',
    ]

    TARGET = 'defcon'
    EXPOSURE_OFFSET = True
    # FotMob's defensive counts drifted: at 60+ minutes defenders hit the
    # threshold 18% of the time through 2023/24 and 28-29% since 2025/26
    # (clearances up 40%), while midfielders fell from 36% to about 20%
    # (recoveries down 20%). Trained on every season, defender defcon points ran
    # 17% low on three 10-GW holdouts (.350 vs .423); from 2023/24 they run 11%
    # low (.378) with the best defcon deviance (2.3281 vs 2.3332).
    TRAIN_FROM_SEASON = '2023/2024'

    def __init__(self, **xgb_params):
        # Existing tuned-parameter files remain loadable, but their position
        # features must follow the FPL-first historical-fallback contract.
        selected = xgb_params.get('selected_features')
        if selected:
            replacements = {
                'is_def': 'defcon_is_def', 'is_mid': 'defcon_is_mid',
                'fpl_is_def': 'defcon_is_def', 'fpl_is_mid': 'defcon_is_mid',
            }
            xgb_params['selected_features'] = list(dict.fromkeys(
                replacements.get(feature, feature) for feature in selected
            ))
        xgb_params.setdefault('objective', 'count:poisson')
        super().__init__(**xgb_params)
        self.dispersion_r = None

    @staticmethod
    def _eligible(df: pd.DataFrame) -> pd.Series:
        position = df.get(
            'defcon_position', pd.Series(pd.NA, index=df.index, dtype='string')
        ).astype('string').str.upper()
        return position.isin(['DEF', 'MID'])

    def _get_y_max(self) -> float:
        return 30.0

    def _estimate_dispersion(self, df: pd.DataFrame):
        """Estimate Negative Binomial dispersion parameter r from training residuals.

        Uses Pearson chi-squared method: φ = Σ(y-μ)²/μ / (n-1).
        For NB: φ = 1 + mean(μ)/r, so r = mean(μ) / (φ - 1).
        """
        # Score at the minutes actually played: with the exposure offset,
        # predict() uses pred_minutes, and minutes-model misses would read as
        # count overdispersion (r fell from ~7 to 0.67, capping P(hit) near .35).
        # 60+ minute rows only: cameo counts don't scale with minutes (Pearson
        # r 0.9 below 60 vs 18 above) and dragged the pooled r to ~7, too wide
        # for the starters who earn defcon points (they out-hit it at the top).
        df = df[df['minutes'] >= 60]
        y = df[self.TARGET].fillna(0).values
        if len(y) <= 1:
            self.dispersion_r = None
            return
        mu = np.maximum(self.predict(df.assign(pred_minutes=df['minutes'])), 0.01)

        pearson_chi2 = np.sum((y - mu) ** 2 / mu) / (len(y) - 1)

        if pearson_chi2 <= 1.0:
            self.dispersion_r = None
            return

        self.dispersion_r = float(np.mean(mu) / (pearson_chi2 - 1))
        self.dispersion_r = max(self.dispersion_r, 0.5)

    def fit(self, df: pd.DataFrame, verbose: bool = True):
        train_df = df[
            self._eligible(df) & df[self.TARGET].notna() & (df['minutes'] >= 1)
        ].copy()
        if train_df.empty:
            raise ValueError("DefconModel requires an FPL/FotMob-resolved DEF or MID position")
        if 'season' in train_df:
            recent = train_df[train_df['season'].astype(str) >= self.TRAIN_FROM_SEASON]
            if not recent.empty:
                train_df = recent

        super().fit(train_df, verbose=verbose)
        self._estimate_dispersion(train_df)

        if verbose:
            if self.dispersion_r is not None:
                print(f"  NB dispersion r={self.dispersion_r:.2f} "
                      f"(var/mean ~= {1 + np.mean(self.predict(train_df)) / self.dispersion_r:.2f}x)")
            else:
                print("  No overdispersion detected, using Poisson CDF")

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict only for resolved DEF/MID rows; unknown roles are excluded."""
        expected = super().predict(df)
        return np.where(self._eligible(df).to_numpy(), expected, 0.0)

    def predict_threshold_prob(self, df, pred_minutes=None) -> np.ndarray:
        """Predict P(defcon >= threshold) using Negative Binomial distribution.

        Uses NB to account for overdispersion (var >> mean in defcon counts).
        Falls back to Poisson if no overdispersion was detected during fit.
        """
        expected = self.predict(df)
        expected = np.maximum(expected, 0.01)

        position = df.get(
            'defcon_position', pd.Series(pd.NA, index=df.index, dtype='string')
        ).astype('string').str.upper()
        eligible = position.isin(['DEF', 'MID']).to_numpy()
        thresholds = np.where(position.eq('DEF').fillna(False), 10, 12)

        if self.dispersion_r is not None:
            r = self.dispersion_r
            p = r / (r + expected)
            probs = 1 - nbinom.cdf(thresholds - 1, r, p)
        else:
            from scipy.stats import poisson
            probs = 1 - poisson.cdf(thresholds - 1, expected)

        return np.where(eligible, np.clip(probs, 0, 1), 0.0)
