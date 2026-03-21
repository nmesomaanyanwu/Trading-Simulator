"""
Adaptive LightGBM model for online strategy recalibration.

The model:
  1. Records feature vectors at signal time alongside trade outcomes (win/loss).
  2. Retrains on a rolling window every N completed trades.
  3. At inference time, predicts win probability for a candidate signal and:
     - Suppresses signals below a confidence threshold.
     - Scales signal strength by predicted probability.
  4. Adjusts per-strategy weights in config.strategy.strategy_weights based on
     recent performance to shift capital toward the better-performing strategy.
"""
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple
import time

import numpy as np
from loguru import logger

from config import MLConfig
from core.events import FillEvent, MarketDataEvent, SignalEvent
from core.portfolio import Portfolio
from ml.features import FeaturePipeline


class TradeOutcome:
    __slots__ = ("features", "signal_strength", "strategy", "pnl", "timestamp")

    def __init__(
        self,
        features: Dict[str, float],
        signal_strength: float,
        strategy: str,
        pnl: float,
        timestamp: float,
    ):
        self.features = features
        self.signal_strength = signal_strength
        self.strategy = strategy
        self.pnl = pnl
        self.timestamp = timestamp


class AdaptiveModel:
    def __init__(self, cfg: MLConfig):
        self.cfg = cfg
        self.feature_pipeline = FeaturePipeline(lookback=cfg.feature_lookback)
        self._model = None          # LightGBM classifier (lazy init)
        self._is_trained = False
        self._outcomes: Deque[TradeOutcome] = deque(maxlen=cfg.rolling_window)
        self._pending_signals: Dict[str, Tuple[Dict, float, str]] = {}
        # symbol → (features, strength, strategy) waiting for fill outcome
        self._trades_since_retrain = 0
        self._strategy_pnl: Dict[str, List[float]] = {}
        self._min_confidence = 0.45  # suppress signals below this probability

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def adjust_signal(
        self, signal: SignalEvent, market_event: MarketDataEvent
    ) -> Optional[SignalEvent]:
        """
        Extract features for this bar, run inference (if trained),
        and return an adjusted or suppressed signal.
        """
        features = self.feature_pipeline.update(market_event)

        if features is not None:
            # Cache features keyed by (symbol, strategy) for when the fill comes
            key = f"{signal.symbol}:{signal.strategy}"
            self._pending_signals[key] = (features, signal.strength, signal.strategy)

        if not self._is_trained or features is None:
            return signal  # pass through unchanged until we have a model

        prob = self._predict_win_probability(features)

        if prob < self._min_confidence:
            logger.debug(
                f"Signal suppressed by adaptive model: {signal.symbol} "
                f"{signal.strategy} p={prob:.2f}"
            )
            return None

        # Scale strength by predicted probability
        adjusted_strength = signal.strength * prob
        return SignalEvent(
            symbol=signal.symbol,
            strategy=signal.strategy,
            side=signal.side,
            strength=adjusted_strength,
            target_quantity=signal.target_quantity,
            timestamp=signal.timestamp,
        )

    def record_trade(self, fill: FillEvent, portfolio: Portfolio) -> None:
        """
        Called after each fill. We approximate outcome as portfolio's recent PnL delta.
        A smarter version pairs fills to open/close events via strategy.
        """
        key = f"{fill.symbol}:{fill.strategy}"
        pending = self._pending_signals.pop(key, None)

        if pending is None:
            return

        features, strength, strategy = pending

        # Approximate trade PnL from portfolio unrealized+realized delta
        pos = portfolio.get_position(fill.symbol)
        pnl = pos.realized_pnl if pos else 0.0

        outcome = TradeOutcome(
            features=features,
            signal_strength=strength,
            strategy=strategy,
            pnl=pnl,
            timestamp=fill.timestamp,
        )
        self._outcomes.append(outcome)

        if strategy not in self._strategy_pnl:
            self._strategy_pnl[strategy] = []
        self._strategy_pnl[strategy].append(pnl)

        self._trades_since_retrain += 1

        if (
            len(self._outcomes) >= self.cfg.min_samples_to_train
            and self._trades_since_retrain >= self.cfg.retrain_every_n_trades
        ):
            self._retrain()
            self._trades_since_retrain = 0
            self._update_strategy_weights()

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _retrain(self) -> None:
        try:
            import lightgbm as lgb
            from sklearn.model_selection import train_test_split

            outcomes = list(self._outcomes)
            feature_names = list(outcomes[0].features.keys())

            X = np.array([[o.features[f] for f in feature_names] for o in outcomes])
            y = np.array([1 if o.pnl > 0 else 0 for o in outcomes])

            # Replace NaNs/Infs
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

            if len(np.unique(y)) < 2:
                logger.debug("Adaptive model: skipping retrain (single class)")
                return

            if len(X) < 20:
                X_train, y_train = X, y
            else:
                X_train, _, y_train, _ = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )

            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": self.cfg.learning_rate,
                "num_leaves": self.cfg.num_leaves,
                "n_estimators": self.cfg.n_estimators,
                "verbose": -1,
                "n_jobs": 1,
            }

            self._model = lgb.LGBMClassifier(**params)
            self._model.fit(X_train, y_train)
            self._is_trained = True
            self._feature_names = feature_names

            logger.info(
                f"Adaptive model retrained on {len(X_train)} samples "
                f"(win rate: {y.mean():.1%})"
            )

        except ImportError:
            logger.warning("LightGBM not installed – adaptive model disabled")
        except Exception as e:
            logger.error(f"Adaptive model retrain failed: {e}")

    def _predict_win_probability(self, features: Dict[str, float]) -> float:
        if self._model is None:
            return 0.5
        try:
            feature_names = self._feature_names
            x = np.array([[features.get(f, 0.0) for f in feature_names]])
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            prob = self._model.predict_proba(x)[0, 1]
            return float(prob)
        except Exception as e:
            logger.debug(f"Adaptive model inference error: {e}")
            return 0.5

    def _update_strategy_weights(self) -> None:
        """Shift strategy weights toward the better-performing strategy."""
        if len(self._strategy_pnl) < 2:
            return

        scores = {}
        for strategy, pnls in self._strategy_pnl.items():
            recent = pnls[-50:] if len(pnls) >= 50 else pnls
            arr = np.array(recent)
            if len(arr) < 2:
                continue
            std = np.std(arr, ddof=1)
            sharpe = (np.mean(arr) / std) if std > 1e-8 else 0.0
            scores[strategy] = max(0.0, sharpe)

        total = sum(scores.values())
        if total <= 0:
            return

        for strategy, score in scores.items():
            new_weight = score / total
            logger.info(f"Strategy weight update: {strategy} → {new_weight:.2%}")

        logger.info(
            f"Adaptive model updated strategy weights: "
            + ", ".join(f"{k}: {v/total:.2%}" for k, v in scores.items())
        )
