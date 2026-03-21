"""
Event-driven trading engine.
Wires together: data feeds → strategies → risk manager → order manager → portfolio.
All communication flows through an asyncio.Queue of typed events.
"""
import asyncio
from typing import Dict, List, Optional

from loguru import logger

from config import Config
from core.events import (
    EventType, MarketDataEvent, SignalEvent, OrderEvent, FillEvent
)
from core.portfolio import Portfolio
from core.order_manager import OrderManager
from risk.manager import RiskManager
from analytics.pnl import PnLTracker
from ml.adaptive_model import AdaptiveModel
from strategies.base import BaseStrategy


class TradingEngine:
    def __init__(self, config: Config):
        self.config = config
        self.event_queue: asyncio.Queue = asyncio.Queue()
        self.portfolio = Portfolio(config.initial_capital)
        self.order_manager = OrderManager(config, self.event_queue)
        self.risk_manager = RiskManager(config.risk, self.portfolio)
        self.pnl_tracker = PnLTracker(self.portfolio)
        self.adaptive_model = AdaptiveModel(config.ml)

        self.strategies: List[BaseStrategy] = []
        self._market_data: Dict[str, MarketDataEvent] = {}
        self._running = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_strategy(self, strategy: BaseStrategy) -> None:
        self.strategies.append(strategy)
        logger.info(f"Strategy added: {strategy.name}")

    async def run(self) -> None:
        self._running = True
        logger.info(
            f"Engine started | capital=${self.config.initial_capital:,.0f} | "
            f"symbols={self.config.symbols} | strategies={[s.name for s in self.strategies]}"
        )
        while self._running:
            try:
                event = await asyncio.wait_for(self.event_queue.get(), timeout=1.0)
                await self._dispatch(event)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Engine error: {e}", exc_info=True)

    async def stop(self) -> None:
        self._running = False
        logger.info("Engine stopping…")
        self.pnl_tracker.print_summary()

    def push_event(self, event) -> None:
        """Feed an event directly (used by backtest runner)."""
        self.event_queue.put_nowait(event)

    # ------------------------------------------------------------------
    # Event dispatch
    # ------------------------------------------------------------------

    async def _dispatch(self, event) -> None:
        if isinstance(event, MarketDataEvent):
            await self._on_market_data(event)
        elif isinstance(event, SignalEvent):
            await self._on_signal(event)
        elif isinstance(event, OrderEvent):
            await self._on_order(event)
        elif isinstance(event, FillEvent):
            await self._on_fill(event)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    async def _on_market_data(self, event: MarketDataEvent) -> None:
        self._market_data[event.symbol] = event
        self.portfolio.update_market_price(event.symbol, event.close)
        self.order_manager.set_last_price(event.symbol, event.close)
        self.pnl_tracker.tick(event)

        # Let each strategy evaluate the bar concurrently
        signals = await asyncio.gather(
            *[strategy.on_bar(event) for strategy in self.strategies],
            return_exceptions=False,
        )

        for signal in signals:
            if signal is None:
                continue
            # Adaptive model adjusts signal strength / may suppress it
            adjusted = self.adaptive_model.adjust_signal(signal, event)
            if adjusted is not None:
                await self.event_queue.put(adjusted)

    async def _on_signal(self, event: SignalEvent) -> None:
        order = self.risk_manager.validate_signal(event, self._market_data)
        if order is not None:
            await self.event_queue.put(order)

    async def _on_order(self, event: OrderEvent) -> None:
        await self.order_manager.submit_order(event)

    async def _on_fill(self, event: FillEvent) -> None:
        self.portfolio.apply_fill(event)
        self.pnl_tracker.record_fill(event)
        self.adaptive_model.record_trade(event, self.portfolio)

        for strategy in self.strategies:
            await strategy.on_fill(event)

        logger.info(
            f"FILL {event.side.value.upper()} {event.quantity:>4} {event.symbol:<6} "
            f"@ ${event.fill_price:>9.2f} | "
            f"Equity: ${self.portfolio.total_value:>12,.2f} | "
            f"PnL: ${self.pnl_tracker.total_pnl:>+10,.2f}"
        )
