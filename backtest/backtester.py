"""
Historical backtesting engine.

Replays MarketDataEvents synchronously through the same engine stack
(strategies → risk → portfolio → analytics) used in live mode, ensuring
that backtest results are representative of live behaviour.

Usage:
    backtester = Backtester(config)
    backtester.add_strategy(MeanReversionStrategy(...))
    results = await backtester.run()
"""
import asyncio
import time
from typing import List, Optional

import numpy as np
from loguru import logger

from config import Config
from core.engine import TradingEngine
from core.events import MarketDataEvent, FillEvent, OrderEvent
from data.historical import fetch_ohlcv, build_event_stream
from strategies.base import BaseStrategy


class SimulatedOrderManager:
    """
    Drop-in replacement for OrderManager during backtesting.
    Fills MARKET orders at the bar's close price immediately.
    """

    def __init__(self, config: Config, event_queue: asyncio.Queue):
        self.config = config
        self.event_queue = event_queue
        self._last_prices: dict = {}
        self._open_orders: dict = {}

    def set_last_price(self, symbol: str, price: float) -> None:
        self._last_prices[symbol] = price

    async def submit_order(self, order: OrderEvent) -> None:
        price = order.limit_price or self._last_prices.get(order.symbol, 0.0)
        if price <= 0:
            logger.debug(f"Backtest: no price for {order.symbol}, skipping")
            return

        commission = self.config.backtest.commission_per_share * order.quantity
        fill = FillEvent(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            fill_price=price,
            strategy=order.strategy,
            commission=commission,
        )
        # Immediate fill (synchronous world)
        self.event_queue.put_nowait(fill)


class Backtester:
    def __init__(self, config: Config):
        self.config = config
        self._engine = TradingEngine(config)
        # Swap in simulated order manager
        self._engine.order_manager = SimulatedOrderManager(
            config, self._engine.event_queue
        )
        self._strategies: List[BaseStrategy] = []

    def add_strategy(self, strategy: BaseStrategy) -> None:
        self._strategies.append(strategy)
        self._engine.add_strategy(strategy)

    async def run(self) -> dict:
        cfg = self.config.backtest
        logger.info(
            f"Backtest: {cfg.start_date} → {cfg.end_date} | "
            f"symbols={self.config.symbols} | "
            f"capital=${self.config.initial_capital:,.0f}"
        )

        # Fetch data
        data = fetch_ohlcv(
            self.config.symbols,
            cfg.start_date,
            cfg.end_date,
            cfg.interval,
        )
        if not data:
            raise ValueError("No historical data fetched. Check symbols and dates.")

        events = build_event_stream(data, cfg)

        # Replay events
        t0 = time.perf_counter()
        for event in events:
            self._engine.event_queue.put_nowait(event)

        # Drain the queue (runs fill/signal/order processing)
        await self._drain()

        elapsed = time.perf_counter() - t0
        logger.info(f"Backtest complete in {elapsed:.1f}s ({len(events)} bars)")

        return self._collect_results()

    async def _drain(self) -> None:
        """Process all queued events until the queue is empty."""
        while not self._engine.event_queue.empty():
            try:
                event = self._engine.event_queue.get_nowait()
                await self._engine._dispatch(event)
            except asyncio.QueueEmpty:
                break

    def _collect_results(self) -> dict:
        pnl = self._engine.pnl_tracker
        portfolio = self._engine.portfolio

        ts, equity = pnl.equity_curve()
        returns = np.diff(equity) / equity[:-1] if len(equity) > 1 else np.array([])

        results = {
            "initial_capital": portfolio.initial_capital,
            "final_equity": portfolio.total_value,
            "total_return_pct": (portfolio.total_value / portfolio.initial_capital - 1) * 100,
            "realized_pnl": portfolio.realized_pnl,
            "unrealized_pnl": portfolio.unrealized_pnl,
            "total_trades": pnl.trade_count,
            "win_rate": pnl.win_rate,
            "sharpe_ratio": pnl.sharpe_ratio,
            "max_drawdown": pnl.max_drawdown,
            "profit_factor": pnl.profit_factor,
            "avg_win": pnl.avg_win,
            "avg_loss": pnl.avg_loss,
            "equity_curve": (ts, equity),
        }

        self._print_results(results)
        return results

    @staticmethod
    def _print_results(r: dict) -> None:
        logger.info("=" * 60)
        logger.info("BACKTEST RESULTS")
        logger.info("=" * 60)
        logger.info(f"  Initial Capital   : ${r['initial_capital']:>12,.2f}")
        logger.info(f"  Final Equity      : ${r['final_equity']:>12,.2f}")
        logger.info(f"  Total Return      : {r['total_return_pct']:>+10.2f}%")
        logger.info(f"  Realized PnL      : ${r['realized_pnl']:>+12,.2f}")
        logger.info(f"  Total Trades      : {r['total_trades']:>10}")
        logger.info(f"  Win Rate          : {r['win_rate']:>10.1%}")
        logger.info(f"  Sharpe Ratio      : {r['sharpe_ratio']:>10.2f}")
        logger.info(f"  Max Drawdown      : {r['max_drawdown']:>10.2%}")
        logger.info(f"  Profit Factor     : {r['profit_factor']:>10.2f}")
        logger.info(f"  Avg Win           : ${r['avg_win']:>+12,.2f}")
        logger.info(f"  Avg Loss          : ${r['avg_loss']:>+12,.2f}")
        logger.info("=" * 60)
