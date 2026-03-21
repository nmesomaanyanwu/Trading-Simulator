"""
Event types for the event-driven trading engine.
All communication between components flows through these immutable events.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import time
import uuid


class EventType(Enum):
    MARKET_DATA = "MARKET_DATA"
    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    FILLED = "filled"
    PARTIAL = "partial"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class MarketDataEvent:
    symbol: str
    timestamp: float
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    bid_size: int = 0
    ask_size: int = 0
    type: EventType = EventType.MARKET_DATA

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2
        return self.close

    @property
    def spread(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return self.ask - self.bid
        return 0.0

    @property
    def spread_pct(self) -> float:
        mid = self.mid
        return self.spread / mid if mid > 0 else 0.0

    @property
    def order_book_imbalance(self) -> float:
        total = self.bid_size + self.ask_size
        if total == 0:
            return 0.0
        return (self.bid_size - self.ask_size) / total


@dataclass
class SignalEvent:
    symbol: str
    strategy: str
    side: OrderSide
    strength: float          # [0, 1] signal confidence
    target_quantity: int
    timestamp: float = field(default_factory=time.time)
    type: EventType = EventType.SIGNAL


@dataclass
class OrderEvent:
    symbol: str
    side: OrderSide
    quantity: int
    strategy: str
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    status: OrderStatus = OrderStatus.PENDING
    type: EventType = EventType.ORDER


@dataclass
class FillEvent:
    order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    fill_price: float
    strategy: str
    commission: float = 0.0
    timestamp: float = field(default_factory=time.time)
    type: EventType = EventType.FILL

    @property
    def notional(self) -> float:
        return self.quantity * self.fill_price

    @property
    def signed_quantity(self) -> int:
        return self.quantity if self.side == OrderSide.BUY else -self.quantity
