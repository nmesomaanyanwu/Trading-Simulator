"""
Real-time PnL tracking and analytics pipeline.

Metrics computed with vectorised NumPy operations:
  - Realised / unrealised PnL
  - Sharpe ratio (annualised)
  - Max drawdown
  - Win rate
  - Profit factor
  - Average win / loss
"""
from collections import deque
from typing import Deque, List, Optional, Tuple
import time

import numpy as np
from loguru import logger

from core.events import FillEvent, MarketDataEvent, OrderSide
from core.portfolio import Portfolio


class TradeRecord:
    __slots__ = ("symbol", "side", "entry_price", "exit_price", "quantity",
                 "pnl", "entry_time", "exit_time", "strategy")

    def __init__(
        self,
        symbol: str,
        side: OrderSide,
        entry_price: float,
        quantity: int,
        entry_time: float,
        strategy: str,
    ):
        self.symbol = symbol
        self.side = side
        self.entry_price = entry_price
        self.quantity = quantity
        self.entry_time = entry_time
        self.strategy = strategy
        self.exit_price: Optional[float] = None
        self.exit_time: Optional[float] = None
        self.pnl: float = 0.0

    def close(self, exit_price: float, exit_time: float) -> None:
        self.exit_price = exit_price
        self.exit_time = exit_time
        if self.side == OrderSide.BUY:
            self.pnl = (exit_price - self.entry_price) * self.quantity
        else:
            self.pnl = (self.entry_price - exit_price) * self.quantity


class PnLTracker:
    def __init__(self, portfolio: Portfolio, equity_window: int = 10_000):
        self.portfolio = portfolio
        self._equity_curve: Deque[float] = deque(maxlen=equity_window)
        self._timestamps: Deque[float] = deque(maxlen=equity_window)
        self._returns: Deque[float] = deque(maxlen=equity_window)
        self._trades: List[TradeRecord] = []
        self._open_trades: dict = {}    # symbol → TradeRecord (last open fill)
        self._fill_count: int = 0
        self._last_log_time: float = 0.0
        self._log_interval: float = 60.0  # seconds between summary logs

    # ------------------------------------------------------------------
    # Event hooks
    # ------------------------------------------------------------------

    def tick(self, event: MarketDataEvent) -> None:
        equity = self.portfolio.total_value
        self._equity_curve.append(equity)
        self._timestamps.append(event.timestamp)

        if len(self._equity_curve) >= 2:
            prev = self._equity_curve[-2]
            ret = (equity - prev) / prev if prev > 0 else 0.0
            self._returns.append(ret)

        now = time.time()
        if now - self._last_log_time > self._log_interval:
            self._last_log_time = now
            logger.info(self.portfolio.summary())
            logger.info(self._metrics_str())

    def update_market_price(self, symbol: str, price: float) -> None:
        # portfolio already updated by engine; just record equity
        pass

    def record_fill(self, fill: FillEvent) -> None:
        self._fill_count += 1
        sym = fill.symbol

        if sym in self._open_trades:
            # Closing an existing position
            open_trade = self._open_trades.pop(sym)
            open_trade.close(fill.fill_price, fill.timestamp)
            self._trades.append(open_trade)
        else:
            # Opening a new position
            self._open_trades[sym] = TradeRecord(
                symbol=sym,
                side=fill.side,
                entry_price=fill.fill_price,
                quantity=fill.quantity,
                entry_time=fill.timestamp,
                strategy=fill.strategy,
            )

    # ------------------------------------------------------------------
    # Metrics (vectorised)
    # ------------------------------------------------------------------

    @property
    def total_pnl(self) -> float:
        return self.portfolio.total_pnl

    @property
    def sharpe_ratio(self) -> float:
        """Annualised Sharpe (assumes daily bars, 252 trading days)."""
        rets = np.array(self._returns)
        if len(rets) < 2:
            return 0.0
        std = np.std(rets, ddof=1)
        if std < 1e-12:
            return 0.0
        return float(np.mean(rets) / std * np.sqrt(252))

    @property
    def max_drawdown(self) -> float:
        return self.portfolio.max_drawdown

    @property
    def win_rate(self) -> float:
        closed = [t for t in self._trades if t.exit_price is not None]
        if not closed:
            return 0.0
        wins = sum(1 for t in closed if t.pnl > 0)
        return wins / len(closed)

    @property
    def profit_factor(self) -> float:
        closed = [t for t in self._trades if t.exit_price is not None]
        gross_profit = sum(t.pnl for t in closed if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in closed if t.pnl < 0))
        if gross_loss < 1e-8:
            return float("inf") if gross_profit > 0 else 0.0
        return gross_profit / gross_loss

    @property
    def avg_win(self) -> float:
        wins = [t.pnl for t in self._trades if t.exit_price is not None and t.pnl > 0]
        return float(np.mean(wins)) if wins else 0.0

    @property
    def avg_loss(self) -> float:
        losses = [t.pnl for t in self._trades if t.exit_price is not None and t.pnl < 0]
        return float(np.mean(losses)) if losses else 0.0

    @property
    def trade_count(self) -> int:
        return len(self._trades)

    def _metrics_str(self) -> str:
        return (
            f"Analytics | "
            f"Trades: {self.trade_count} | "
            f"Win Rate: {self.win_rate:.1%} | "
            f"Sharpe: {self.sharpe_ratio:.2f} | "
            f"Max DD: {self.max_drawdown:.2%} | "
            f"Profit Factor: {self.profit_factor:.2f} | "
            f"Avg Win: ${self.avg_win:+.2f} | "
            f"Avg Loss: ${self.avg_loss:+.2f}"
        )

    def print_summary(self) -> None:
        logger.info("=" * 70)
        logger.info("TRADING SESSION SUMMARY")
        logger.info("=" * 70)
        logger.info(self.portfolio.summary())
        logger.info(self._metrics_str())
        logger.info(
            f"Return: {(self.portfolio.total_value / self.portfolio.initial_capital - 1):.2%}"
        )
        logger.info("=" * 70)

    def equity_curve(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (timestamps, equity_values) arrays."""
        return np.array(self._timestamps), np.array(self._equity_curve)
