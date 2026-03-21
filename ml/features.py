"""
Real-time feature engineering pipeline.

Features extracted per bar:
  - rolling_volatility      : std of log returns over lookback window
  - rsi                     : Relative Strength Index (14-period)
  - rsi_divergence          : price direction vs RSI direction disagreement
  - order_book_imbalance    : (bid_size - ask_size) / (bid_size + ask_size)
  - spread_pct              : (ask - bid) / mid
  - vwap_deviation          : (close - vwap) / vwap
  - volume_ratio            : current volume / rolling mean volume
  - momentum_1              : 1-bar return
  - momentum_5              : 5-bar return
  - momentum_10             : 10-bar return
  - ema_gap                 : (fast_ema - slow_ema) / slow_ema
  - high_low_range          : (high - low) / close  (normalised intrabar range)
"""
from collections import deque
from typing import Deque, Dict, Optional

import numpy as np

from core.events import MarketDataEvent


class FeaturePipeline:
    def __init__(self, lookback: int = 30):
        self.lookback = lookback
        self._bars: Dict[str, Deque[MarketDataEvent]] = {}

    def update(self, event: MarketDataEvent) -> Optional[Dict[str, float]]:
        sym = event.symbol
        if sym not in self._bars:
            self._bars[sym] = deque(maxlen=self.lookback + 10)
        self._bars[sym].append(event)

        if len(self._bars[sym]) < self.lookback:
            return None

        return self._compute(sym)

    def _compute(self, sym: str) -> Dict[str, float]:
        bars = list(self._bars[sym])
        closes = np.array([b.close for b in bars])
        highs = np.array([b.high for b in bars])
        lows = np.array([b.low for b in bars])
        volumes = np.array([b.volume for b in bars], dtype=float)
        last = bars[-1]

        log_rets = np.diff(np.log(np.maximum(closes, 1e-8)))

        features: Dict[str, float] = {}

        # --- Volatility ---
        features["rolling_volatility"] = float(np.std(log_rets[-self.lookback:], ddof=1))

        # --- RSI ---
        rsi_val, rsi_prev = self._rsi(closes, 14)
        features["rsi"] = rsi_val
        # Divergence: price went up but RSI went down (or vice versa)
        price_dir = np.sign(closes[-1] - closes[-2]) if len(closes) >= 2 else 0.0
        rsi_dir = np.sign(rsi_val - rsi_prev)
        features["rsi_divergence"] = float(price_dir != rsi_dir and price_dir != 0)

        # --- Order book ---
        features["order_book_imbalance"] = last.order_book_imbalance
        features["spread_pct"] = last.spread_pct

        # --- VWAP deviation ---
        if last.vwap > 0:
            features["vwap_deviation"] = (last.close - last.vwap) / last.vwap
        else:
            features["vwap_deviation"] = 0.0

        # --- Volume ---
        vol_mean = float(np.mean(volumes[:-1])) if len(volumes) > 1 else 1.0
        features["volume_ratio"] = (last.volume / vol_mean) if vol_mean > 0 else 1.0

        # --- Momentum ---
        def ret(n: int) -> float:
            if len(closes) > n and closes[-n - 1] > 0:
                return (closes[-1] - closes[-n - 1]) / closes[-n - 1]
            return 0.0

        features["momentum_1"] = ret(1)
        features["momentum_5"] = ret(5)
        features["momentum_10"] = ret(10)

        # --- EMA gap ---
        fast_ema = self._ema(closes, 10)
        slow_ema = self._ema(closes, 20)
        if slow_ema > 0:
            features["ema_gap"] = (fast_ema - slow_ema) / slow_ema
        else:
            features["ema_gap"] = 0.0

        # --- Intrabar range ---
        features["high_low_range"] = (
            (last.high - last.low) / last.close if last.close > 0 else 0.0
        )

        return features

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ema(prices: np.ndarray, period: int) -> float:
        if len(prices) == 0:
            return 0.0
        alpha = 2.0 / (period + 1)
        ema = prices[0]
        for p in prices[1:]:
            ema = alpha * p + (1 - alpha) * ema
        return float(ema)

    @staticmethod
    def _rsi(prices: np.ndarray, period: int) -> tuple:
        """Returns (current_rsi, previous_rsi)."""
        if len(prices) < period + 2:
            return 50.0, 50.0

        def _compute_rsi(p: np.ndarray) -> float:
            deltas = np.diff(p[-(period + 1):])
            gains = np.where(deltas > 0, deltas, 0.0)
            losses = np.where(deltas < 0, -deltas, 0.0)
            avg_gain = np.mean(gains)
            avg_loss = np.mean(losses)
            if avg_loss < 1e-8:
                return 100.0
            rs = avg_gain / avg_loss
            return 100.0 - 100.0 / (1.0 + rs)

        current = _compute_rsi(prices)
        previous = _compute_rsi(prices[:-1])
        return current, previous

    def feature_names(self) -> list:
        return [
            "rolling_volatility", "rsi", "rsi_divergence",
            "order_book_imbalance", "spread_pct", "vwap_deviation",
            "volume_ratio", "momentum_1", "momentum_5", "momentum_10",
            "ema_gap", "high_low_range",
        ]
