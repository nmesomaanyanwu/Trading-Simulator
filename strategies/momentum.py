"""
Momentum strategy: dual EMA crossover filtered by RSI.

Entry:
  BUY  when fast EMA crosses above slow EMA and RSI < overbought
  SELL when fast EMA crosses below slow EMA and RSI > oversold

Exit:
  Reverse crossover, or RSI extreme reversal
"""
from typing import Dict, Optional

import numpy as np

from config import MomentumConfig
from core.events import FillEvent, MarketDataEvent, OrderSide, SignalEvent
from strategies.base import BaseStrategy


def _ema(prices: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1)
    ema = np.empty_like(prices)
    ema[0] = prices[0]
    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i - 1]
    return ema


def _rsi(prices: np.ndarray, period: int) -> float:
    if len(prices) < period + 1:
        return 50.0
    deltas = np.diff(prices[-(period + 1):])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains)
    avg_loss = np.mean(losses)
    if avg_loss < 1e-8:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


class MomentumStrategy(BaseStrategy):
    def __init__(
        self,
        symbols: list,
        cfg: MomentumConfig,
        base_quantity: int = 10,
    ):
        super().__init__(
            "momentum",
            symbols,
            max_bars=max(cfg.slow_period * 3, 100),
        )
        self.cfg = cfg
        self.base_quantity = base_quantity
        self._open_side: Dict[str, Optional[OrderSide]] = {s: None for s in symbols}

    async def on_bar(self, event: MarketDataEvent) -> Optional[SignalEvent]:
        self._record_bar(event)
        sym = event.symbol
        n = self._bar_count(sym)

        needed = self.cfg.slow_period + self.cfg.rsi_period + 1
        if n < needed:
            return None

        closes = self._closes(sym)
        volumes = self._volumes(sym)

        # Volume filter
        if volumes[-1] < self.cfg.min_volume:
            return None

        fast_ema = _ema(closes, self.cfg.fast_period)
        slow_ema = _ema(closes, self.cfg.slow_period)
        rsi = _rsi(closes, self.cfg.rsi_period)

        # Crossover detection
        crossed_up = fast_ema[-2] <= slow_ema[-2] and fast_ema[-1] > slow_ema[-1]
        crossed_down = fast_ema[-2] >= slow_ema[-2] and fast_ema[-1] < slow_ema[-1]

        # Momentum strength: gap between EMAs normalised by price
        ema_gap = abs(fast_ema[-1] - slow_ema[-1]) / slow_ema[-1]
        strength = min(1.0, ema_gap * 50)  # scale to [0,1]

        current_side = self._open_side[sym]

        # --- Exit on reverse crossover ---
        if current_side == OrderSide.BUY and crossed_down:
            self._open_side[sym] = None
            return self._make_signal(event, OrderSide.SELL, strength, self.base_quantity)
        if current_side == OrderSide.SELL and crossed_up:
            self._open_side[sym] = None
            return self._make_signal(event, OrderSide.BUY, strength, self.base_quantity)

        # --- Entry signals ---
        if current_side is not None:
            return None

        if crossed_up and rsi < self.cfg.rsi_overbought:
            qty = max(1, int(self.base_quantity * strength))
            self._open_side[sym] = OrderSide.BUY
            return self._make_signal(event, OrderSide.BUY, strength, qty)

        if crossed_down and rsi > self.cfg.rsi_oversold:
            qty = max(1, int(self.base_quantity * strength))
            self._open_side[sym] = OrderSide.SELL
            return self._make_signal(event, OrderSide.SELL, strength, qty)

        return None

    async def on_fill(self, fill: FillEvent) -> None:
        pass
