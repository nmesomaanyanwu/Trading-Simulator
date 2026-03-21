"""
Abstract base class for all strategies.
Strategies are pure signal generators – they do not touch the portfolio or orders.
"""
from abc import ABC, abstractmethod
from collections import deque
from typing import Deque, Dict, Optional

import numpy as np

from core.events import FillEvent, MarketDataEvent, OrderSide, SignalEvent


class BaseStrategy(ABC):
    def __init__(self, name: str, symbols: list, max_bars: int = 200):
        self.name = name
        self.symbols = symbols
        # Rolling bar buffer per symbol
        self._bars: Dict[str, Deque[MarketDataEvent]] = {
            sym: deque(maxlen=max_bars) for sym in symbols
        }

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def on_bar(self, event: MarketDataEvent) -> Optional[SignalEvent]:
        """Return a SignalEvent or None on each new bar."""

    async def on_fill(self, fill: FillEvent) -> None:
        """Override to react to fill confirmations (e.g. track open position)."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _record_bar(self, event: MarketDataEvent) -> None:
        if event.symbol in self._bars:
            self._bars[event.symbol].append(event)

    def _closes(self, symbol: str) -> np.ndarray:
        return np.array([b.close for b in self._bars[symbol]])

    def _volumes(self, symbol: str) -> np.ndarray:
        return np.array([b.volume for b in self._bars[symbol]])

    def _bar_count(self, symbol: str) -> int:
        return len(self._bars[symbol])

    def _make_signal(
        self,
        event: MarketDataEvent,
        side: OrderSide,
        strength: float,
        target_quantity: int,
    ) -> SignalEvent:
        return SignalEvent(
            symbol=event.symbol,
            strategy=self.name,
            side=side,
            strength=max(0.0, min(1.0, strength)),
            target_quantity=target_quantity,
            timestamp=event.timestamp,
        )
