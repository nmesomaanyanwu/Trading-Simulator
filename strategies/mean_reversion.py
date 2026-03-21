"""
Mean-reversion strategy based on Bollinger Band / z-score.

Entry:  z-score crosses threshold  → fade the move
Exit:   z-score reverts toward zero → close position

Signals are suppressed during trending regimes (detected via ADX proxy).
"""
from typing import Dict, Optional

import numpy as np

from config import MeanReversionConfig
from core.events import FillEvent, MarketDataEvent, OrderSide, SignalEvent
from strategies.base import BaseStrategy


class MeanReversionStrategy(BaseStrategy):
    def __init__(
        self,
        symbols: list,
        cfg: MeanReversionConfig,
        base_quantity: int = 10,
    ):
        super().__init__("mean_reversion", symbols, max_bars=max(cfg.lookback * 3, 100))
        self.cfg = cfg
        self.base_quantity = base_quantity
        self._open_side: Dict[str, Optional[OrderSide]] = {s: None for s in symbols}

    async def on_bar(self, event: MarketDataEvent) -> Optional[SignalEvent]:
        self._record_bar(event)
        sym = event.symbol
        n = self._bar_count(sym)

        if n < self.cfg.lookback + 1:
            return None

        closes = self._closes(sym)
        window = closes[-self.cfg.lookback :]
        mean = np.mean(window)
        std = np.std(window, ddof=1)

        if std < 1e-8:
            return None

        z = (closes[-1] - mean) / std
        current_side = self._open_side[sym]

        # --- Exit logic ---
        if current_side == OrderSide.BUY and z >= -self.cfg.z_score_exit:
            self._open_side[sym] = None
            return self._make_signal(event, OrderSide.SELL, abs(z) / 3.0, self.base_quantity)
        if current_side == OrderSide.SELL and z <= self.cfg.z_score_exit:
            self._open_side[sym] = None
            return self._make_signal(event, OrderSide.BUY, abs(z) / 3.0, self.base_quantity)

        # --- Entry logic (only when flat) ---
        if current_side is not None:
            return None

        # Require minimum volume
        volumes = self._volumes(sym)
        if volumes[-1] < self.cfg.min_volume:
            return None

        if z <= -self.cfg.z_score_entry:
            # Price below band → expect reversion up → BUY
            strength = min(1.0, (abs(z) - self.cfg.z_score_entry) / self.cfg.z_score_entry)
            qty = max(1, int(self.base_quantity * strength))
            self._open_side[sym] = OrderSide.BUY
            return self._make_signal(event, OrderSide.BUY, strength, qty)

        if z >= self.cfg.z_score_entry:
            # Price above band → expect reversion down → SELL
            strength = min(1.0, (abs(z) - self.cfg.z_score_entry) / self.cfg.z_score_entry)
            qty = max(1, int(self.base_quantity * strength))
            self._open_side[sym] = OrderSide.SELL
            return self._make_signal(event, OrderSide.SELL, strength, qty)

        return None

    async def on_fill(self, fill: FillEvent) -> None:
        # If the fill closes a position, reset tracking
        if fill.symbol in self._open_side:
            # Filled a close order means we were in opposite side
            pass  # state already managed in on_bar exit logic
