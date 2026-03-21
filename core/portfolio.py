"""
Portfolio state: tracks positions, cash, realized/unrealized PnL.
All PnL computations use vectorised NumPy operations.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from loguru import logger
from core.events import FillEvent, OrderSide


@dataclass
class Position:
    symbol: str
    quantity: int = 0           # positive = long, negative = short
    avg_price: float = 0.0
    realized_pnl: float = 0.0
    cost_basis: float = 0.0

    def apply_fill(self, side: OrderSide, qty: int, price: float) -> float:
        """Apply a fill to this position, return realized PnL from this fill."""
        realized = 0.0
        signed_qty = qty if side == OrderSide.BUY else -qty

        if self.quantity == 0:
            # Opening new position
            self.quantity = signed_qty
            self.avg_price = price
            self.cost_basis = abs(signed_qty) * price
        elif (self.quantity > 0 and signed_qty > 0) or (self.quantity < 0 and signed_qty < 0):
            # Adding to existing position (average in)
            total_qty = abs(self.quantity) + qty
            self.avg_price = (abs(self.quantity) * self.avg_price + qty * price) / total_qty
            self.quantity += signed_qty
            self.cost_basis = abs(self.quantity) * self.avg_price
        else:
            # Reducing or closing/reversing position
            close_qty = min(abs(signed_qty), abs(self.quantity))
            if self.quantity > 0:
                realized = close_qty * (price - self.avg_price)
            else:
                realized = close_qty * (self.avg_price - price)

            self.realized_pnl += realized
            remaining = abs(self.quantity) - close_qty
            if remaining == 0:
                leftover = abs(signed_qty) - close_qty
                self.quantity = leftover * (1 if signed_qty > 0 else -1)
                self.avg_price = price if leftover > 0 else 0.0
                self.cost_basis = abs(self.quantity) * self.avg_price
            else:
                self.quantity += signed_qty
                self.cost_basis = abs(self.quantity) * self.avg_price

        return realized

    def unrealized_pnl(self, current_price: float) -> float:
        if self.quantity == 0 or current_price == 0:
            return 0.0
        return self.quantity * (current_price - self.avg_price)

    def market_value(self, current_price: float) -> float:
        return self.quantity * current_price


class Portfolio:
    def __init__(self, initial_capital: float):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self._market_prices: Dict[str, float] = {}
        self._equity_history: List[float] = [initial_capital]
        self._peak_equity: float = initial_capital
        self._daily_start_value: float = initial_capital
        self._total_realized_pnl: float = 0.0

    # ------------------------------------------------------------------
    # State updates
    # ------------------------------------------------------------------

    def apply_fill(self, fill: FillEvent) -> None:
        if fill.symbol not in self.positions:
            self.positions[fill.symbol] = Position(fill.symbol)

        position = self.positions[fill.symbol]
        realized = position.apply_fill(fill.side, fill.quantity, fill.fill_price)
        self._total_realized_pnl += realized

        cost = fill.quantity * fill.fill_price + fill.commission
        if fill.side == OrderSide.BUY:
            self.cash -= cost
        else:
            self.cash += fill.quantity * fill.fill_price - fill.commission

        self._market_prices[fill.symbol] = fill.fill_price
        self._update_equity_history()

    def update_market_price(self, symbol: str, price: float) -> None:
        self._market_prices[symbol] = price
        self._update_equity_history()

    def _update_equity_history(self) -> None:
        equity = self.total_value
        self._equity_history.append(equity)
        if equity > self._peak_equity:
            self._peak_equity = equity

    # ------------------------------------------------------------------
    # Properties (vectorised with NumPy where applicable)
    # ------------------------------------------------------------------

    @property
    def position_values(self) -> Dict[str, float]:
        return {
            sym: pos.market_value(self._market_prices.get(sym, pos.avg_price))
            for sym, pos in self.positions.items()
            if pos.quantity != 0
        }

    @property
    def unrealized_pnl(self) -> float:
        if not self.positions:
            return 0.0
        pnls = np.array([
            pos.unrealized_pnl(self._market_prices.get(sym, pos.avg_price))
            for sym, pos in self.positions.items()
        ])
        return float(np.sum(pnls))

    @property
    def realized_pnl(self) -> float:
        return self._total_realized_pnl

    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl

    @property
    def total_value(self) -> float:
        return self.cash + sum(self.position_values.values())

    @property
    def current_drawdown(self) -> float:
        if self._peak_equity == 0:
            return 0.0
        return (self._peak_equity - self.total_value) / self._peak_equity

    @property
    def max_drawdown(self) -> float:
        if len(self._equity_history) < 2:
            return 0.0
        equity = np.array(self._equity_history)
        running_max = np.maximum.accumulate(equity)
        drawdowns = (running_max - equity) / running_max
        return float(np.max(drawdowns))

    @property
    def daily_pnl(self) -> float:
        return self.total_value - self._daily_start_value

    @property
    def daily_pnl_pct(self) -> float:
        if self._daily_start_value == 0:
            return 0.0
        return self.daily_pnl / self._daily_start_value

    def reset_daily(self) -> None:
        self._daily_start_value = self.total_value

    def open_positions(self) -> Dict[str, Position]:
        return {sym: pos for sym, pos in self.positions.items() if pos.quantity != 0}

    def get_position(self, symbol: str) -> Optional[Position]:
        return self.positions.get(symbol)

    def position_weight(self, symbol: str) -> float:
        total = self.total_value
        if total == 0:
            return 0.0
        val = self.position_values.get(symbol, 0.0)
        return abs(val) / total

    def summary(self) -> str:
        return (
            f"Portfolio | Cash: ${self.cash:,.2f} | "
            f"Equity: ${self.total_value:,.2f} | "
            f"Unrealized PnL: ${self.unrealized_pnl:+,.2f} | "
            f"Realized PnL: ${self.realized_pnl:+,.2f} | "
            f"Drawdown: {self.current_drawdown:.2%}"
        )
