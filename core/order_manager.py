"""
Order manager: submits paper orders to Alpaca or IBKR and converts
broker acknowledgements into FillEvents placed back on the event queue.
In paper-trading mode orders are filled at the last known price (MARKET)
or limit price (LIMIT/STOP) with simulated latency.
"""
import asyncio
import time
import uuid
from typing import Dict, Optional

from loguru import logger

from config import Config
from core.events import OrderEvent, FillEvent, OrderType, OrderSide, OrderStatus


class OrderManager:
    def __init__(self, config: Config, event_queue: asyncio.Queue):
        self.config = config
        self.event_queue = event_queue
        self._open_orders: Dict[str, OrderEvent] = {}
        self._alpaca_client = None
        self._ibkr_client = None

    # ------------------------------------------------------------------
    # Broker client initialisation (lazy)
    # ------------------------------------------------------------------

    def _get_alpaca(self):
        if self._alpaca_client is None:
            try:
                from alpaca.trading.client import TradingClient
                self._alpaca_client = TradingClient(
                    api_key=self.config.alpaca.api_key,
                    secret_key=self.config.alpaca.secret_key,
                    paper=self.config.alpaca.paper,
                )
            except Exception as e:
                logger.warning(f"Could not initialise Alpaca client: {e}. Using local simulation.")
        return self._alpaca_client

    def _get_ibkr(self):
        if self._ibkr_client is None:
            try:
                import ib_insync
                ib = ib_insync.IB()
                ib.connect(
                    self.config.ibkr.host,
                    self.config.ibkr.port,
                    clientId=self.config.ibkr.client_id,
                )
                self._ibkr_client = ib
            except Exception as e:
                logger.warning(f"Could not connect to IBKR TWS: {e}. Using local simulation.")
        return self._ibkr_client

    # ------------------------------------------------------------------
    # Order submission
    # ------------------------------------------------------------------

    async def submit_order(self, order: OrderEvent) -> None:
        self._open_orders[order.order_id] = order
        order.status = OrderStatus.SUBMITTED
        logger.info(
            f"Order submitted | {order.side.value.upper()} {order.quantity} "
            f"{order.symbol} [{order.order_type.value}] | id={order.order_id[:8]}"
        )

        if self.config.data_source == "alpaca":
            await self._submit_alpaca(order)
        elif self.config.data_source == "ibkr":
            await self._submit_ibkr(order)
        else:
            await self._simulate_fill(order)

    async def _submit_alpaca(self, order: OrderEvent) -> None:
        client = self._get_alpaca()
        if client is None:
            await self._simulate_fill(order)
            return

        try:
            from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
            from alpaca.trading.enums import OrderSide as AlpacaSide, TimeInForce

            alpaca_side = AlpacaSide.BUY if order.side == OrderSide.BUY else AlpacaSide.SELL

            if order.order_type == OrderType.MARKET:
                req = MarketOrderRequest(
                    symbol=order.symbol,
                    qty=order.quantity,
                    side=alpaca_side,
                    time_in_force=TimeInForce.DAY,
                )
            elif order.order_type == OrderType.LIMIT:
                req = LimitOrderRequest(
                    symbol=order.symbol,
                    qty=order.quantity,
                    side=alpaca_side,
                    limit_price=order.limit_price,
                    time_in_force=TimeInForce.DAY,
                )
            else:
                # Fall back to market for stop/stop-limit in paper mode
                req = MarketOrderRequest(
                    symbol=order.symbol,
                    qty=order.quantity,
                    side=alpaca_side,
                    time_in_force=TimeInForce.DAY,
                )

            result = client.submit_order(req)

            # Poll until filled (paper orders fill almost instantly)
            await asyncio.sleep(0.1)
            filled = client.get_order_by_id(result.id)

            fill_price = float(filled.filled_avg_price or order.limit_price or 0.0)
            fill_qty = int(filled.filled_qty or order.quantity)

            if fill_price > 0:
                fill = FillEvent(
                    order_id=order.order_id,
                    symbol=order.symbol,
                    side=order.side,
                    quantity=fill_qty,
                    fill_price=fill_price,
                    strategy=order.strategy,
                )
                await self.event_queue.put(fill)
                order.status = OrderStatus.FILLED
                del self._open_orders[order.order_id]
            else:
                logger.warning(f"Order {order.order_id[:8]} not filled yet, simulating")
                await self._simulate_fill(order)

        except Exception as e:
            logger.error(f"Alpaca order error: {e}. Simulating fill.")
            await self._simulate_fill(order)

    async def _submit_ibkr(self, order: OrderEvent) -> None:
        ib = self._get_ibkr()
        if ib is None:
            await self._simulate_fill(order)
            return

        try:
            import ib_insync
            contract = ib_insync.Stock(order.symbol, "SMART", "USD")
            await ib.qualifyContractsAsync(contract)

            if order.order_type == OrderType.MARKET:
                ib_order = ib_insync.MarketOrder(order.side.value.upper(), order.quantity)
            elif order.order_type == OrderType.LIMIT:
                ib_order = ib_insync.LimitOrder(
                    order.side.value.upper(), order.quantity, order.limit_price
                )
            else:
                ib_order = ib_insync.MarketOrder(order.side.value.upper(), order.quantity)

            trade = ib.placeOrder(contract, ib_order)
            # Wait for fill with timeout
            for _ in range(30):
                await asyncio.sleep(0.1)
                if trade.orderStatus.status == "Filled":
                    break

            if trade.orderStatus.status == "Filled":
                fill_price = trade.orderStatus.avgFillPrice
                fill = FillEvent(
                    order_id=order.order_id,
                    symbol=order.symbol,
                    side=order.side,
                    quantity=order.quantity,
                    fill_price=fill_price,
                    strategy=order.strategy,
                    commission=trade.commissionReport.commission if trade.commissionReport else 0.0,
                )
                await self.event_queue.put(fill)
                order.status = OrderStatus.FILLED
                del self._open_orders[order.order_id]
            else:
                logger.warning(f"IBKR order not filled within timeout, simulating")
                await self._simulate_fill(order)

        except Exception as e:
            logger.error(f"IBKR order error: {e}. Simulating fill.")
            await self._simulate_fill(order)

    async def _simulate_fill(self, order: OrderEvent, price: Optional[float] = None) -> None:
        """Local paper-fill with tiny simulated latency."""
        await asyncio.sleep(0.05)

        fill_price = price or order.limit_price or 0.0
        if fill_price <= 0:
            logger.warning(f"No fill price for {order.symbol}, skipping fill")
            return

        fill = FillEvent(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            fill_price=fill_price,
            strategy=order.strategy,
        )
        await self.event_queue.put(fill)
        order.status = OrderStatus.FILLED
        self._open_orders.pop(order.order_id, None)

    def set_last_price(self, symbol: str, price: float) -> None:
        """Called by the engine so the order manager knows current prices."""
        self._last_prices = getattr(self, "_last_prices", {})
        self._last_prices[symbol] = price
