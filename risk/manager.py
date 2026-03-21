"""
Risk manager: validates signals and converts them to OrderEvents.

Checks:
  1. Max drawdown halt
  2. Daily loss limit
  3. Maximum open positions
  4. Per-position weight cap (position sizing)
  5. Stop-loss guard (won't open if already in a losing position beyond threshold)
"""
from typing import Dict, Optional

from loguru import logger

from config import RiskConfig
from core.events import (
    MarketDataEvent, OrderEvent, OrderSide, OrderType, SignalEvent
)
from core.portfolio import Portfolio


class RiskManager:
    def __init__(self, cfg: RiskConfig, portfolio: Portfolio):
        self.cfg = cfg
        self.portfolio = portfolio
        self._halted: bool = False

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def validate_signal(
        self,
        signal: SignalEvent,
        market_data: Dict[str, MarketDataEvent],
    ) -> Optional[OrderEvent]:
        if self._halted:
            logger.warning("Trading halted – risk limits breached")
            return None

        if not self._global_checks():
            return None

        price_event = market_data.get(signal.symbol)
        if price_event is None:
            logger.debug(f"No market data for {signal.symbol}, skipping signal")
            return None

        price = price_event.close

        qty = self._compute_quantity(signal, price)
        if qty <= 0:
            return None

        # Enforce stop-loss: don't add to a losing position beyond threshold
        if not self._stop_loss_check(signal, price):
            return None

        return OrderEvent(
            symbol=signal.symbol,
            side=signal.side,
            quantity=qty,
            strategy=signal.strategy,
            order_type=OrderType.MARKET,
            limit_price=price,  # used as reference price for local simulation
        )

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def _global_checks(self) -> bool:
        # Max drawdown circuit breaker
        if self.portfolio.current_drawdown >= self.cfg.max_drawdown_pct:
            logger.critical(
                f"MAX DRAWDOWN BREACHED: {self.portfolio.current_drawdown:.2%} "
                f">= {self.cfg.max_drawdown_pct:.2%} — halting trading"
            )
            self._halted = True
            return False

        # Daily loss limit
        if self.portfolio.daily_pnl_pct <= -self.cfg.daily_loss_limit_pct:
            logger.warning(
                f"Daily loss limit hit: {self.portfolio.daily_pnl_pct:.2%}. Skipping order."
            )
            return False

        return True

    def _compute_quantity(self, signal: SignalEvent, price: float) -> int:
        if price <= 0:
            return 0

        # Open-position count limit
        open_pos = self.portfolio.open_positions()
        sym_open = signal.symbol in open_pos and open_pos[signal.symbol].quantity != 0
        if len(open_pos) >= self.cfg.max_open_positions and not sym_open:
            logger.debug(f"Max open positions ({self.cfg.max_open_positions}) reached")
            return 0

        # Position weight cap
        portfolio_value = self.portfolio.total_value
        if portfolio_value <= 0:
            return 0

        max_notional = portfolio_value * self.cfg.max_position_pct
        current_notional = abs(self.portfolio.position_values.get(signal.symbol, 0.0))
        available_notional = max(0.0, max_notional - current_notional)

        # Scale by signal strength
        target_notional = available_notional * signal.strength
        qty = int(target_notional / price)

        if qty <= 0:
            return 0

        # Also respect signal's own target quantity cap
        qty = min(qty, signal.target_quantity) if signal.target_quantity > 0 else qty
        return qty

    def _stop_loss_check(self, signal: SignalEvent, current_price: float) -> bool:
        pos = self.portfolio.get_position(signal.symbol)
        if pos is None or pos.quantity == 0:
            return True  # no existing position

        avg = pos.avg_price
        if avg <= 0:
            return True

        # Long position: adding more when already down >stop_loss_pct → reject
        if pos.quantity > 0 and signal.side == OrderSide.BUY:
            loss_pct = (avg - current_price) / avg
            if loss_pct >= self.cfg.stop_loss_pct:
                logger.debug(
                    f"Stop-loss guard: {signal.symbol} long position down {loss_pct:.2%}"
                )
                return False

        # Short position: adding more when already down → reject
        if pos.quantity < 0 and signal.side == OrderSide.SELL:
            loss_pct = (current_price - avg) / avg
            if loss_pct >= self.cfg.stop_loss_pct:
                logger.debug(
                    f"Stop-loss guard: {signal.symbol} short position down {loss_pct:.2%}"
                )
                return False

        return True
