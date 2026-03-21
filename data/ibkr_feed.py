"""
Interactive Brokers real-time market data feed via ib_insync.

Requires TWS or IB Gateway running on localhost with paper trading enabled.
Subscribes to real-time bars (5-second RTBars) and quote ticks, aggregates
them into MarketDataEvents on the engine queue.

Setup:
  1. Open TWS or IB Gateway
  2. Enable API access: File → Global Configuration → API → Enable ActiveX and Socket Clients
  3. Set socket port to 7497 (paper) or 7496 (live)
"""
import asyncio
import time
from typing import List

from loguru import logger

from config import IBKRConfig
from core.events import MarketDataEvent


class IBKRFeed:
    def __init__(self, cfg: IBKRConfig, symbols: List[str], event_queue: asyncio.Queue):
        self.cfg = cfg
        self.symbols = symbols
        self.event_queue = event_queue
        self._ib = None
        self._running = False
        self._bar_accumulators: dict = {}   # symbol → list of 5s bars to aggregate
        self._last_quotes: dict = {}

    async def start(self) -> None:
        self._running = True
        try:
            await self._connect()
            await self._subscribe()
            await self._run_loop()
        except Exception as e:
            logger.error(f"IBKR feed error: {e}")
        finally:
            if self._ib:
                self._ib.disconnect()

    async def stop(self) -> None:
        self._running = False

    async def _connect(self) -> None:
        try:
            import ib_insync
            self._ib = ib_insync.IB()
            await self._ib.connectAsync(
                self.cfg.host,
                self.cfg.port,
                clientId=self.cfg.client_id,
            )
            logger.info(f"Connected to IBKR TWS at {self.cfg.host}:{self.cfg.port}")
        except Exception as e:
            raise ConnectionError(f"Cannot connect to IBKR TWS: {e}")

    async def _subscribe(self) -> None:
        import ib_insync
        ib = self._ib

        for sym in self.symbols:
            contract = ib_insync.Stock(sym, "SMART", "USD")
            await ib.qualifyContractsAsync(contract)

            # Real-time 5-second bars
            bars = ib.reqRealTimeBars(contract, 5, "TRADES", useRTH=False)
            bars.updateEvent += self._on_rt_bar

            # Quote ticks
            ticker = ib.reqMktData(contract, "", False, False)
            ticker.updateEvent += self._on_tick

            self._bar_accumulators[sym] = []
            logger.info(f"IBKR subscribed: {sym}")

    async def _run_loop(self) -> None:
        while self._running:
            self._ib.sleep(1)  # ib_insync internal event processing
            await asyncio.sleep(0.1)

    def _on_rt_bar(self, bars, has_new_bar) -> None:
        if not has_new_bar or not bars:
            return
        bar = bars[-1]
        sym = bars.contract.symbol
        acc = self._bar_accumulators.get(sym, [])
        acc.append(bar)

        # Aggregate every 12 five-second bars ≈ 1-minute bar
        if len(acc) >= 12:
            self._emit_bar(sym, acc)
            self._bar_accumulators[sym] = []

    def _emit_bar(self, sym: str, bars: list) -> None:
        import numpy as np
        opens = [b.open for b in bars]
        highs = [b.high for b in bars]
        lows = [b.low for b in bars]
        closes = [b.close for b in bars]
        volumes = [b.volume for b in bars]

        quote = self._last_quotes.get(sym, {})
        event = MarketDataEvent(
            symbol=sym,
            timestamp=time.time(),
            open=opens[0],
            high=float(np.max(highs)),
            low=float(np.min(lows)),
            close=closes[-1],
            volume=sum(volumes),
            vwap=float(np.average(closes, weights=volumes)) if sum(volumes) > 0 else closes[-1],
            bid=quote.get("bid", 0.0),
            ask=quote.get("ask", 0.0),
            bid_size=quote.get("bid_size", 0),
            ask_size=quote.get("ask_size", 0),
        )
        self.event_queue.put_nowait(event)

    def _on_tick(self, ticker) -> None:
        sym = ticker.contract.symbol
        self._last_quotes[sym] = {
            "bid": ticker.bid or 0.0,
            "ask": ticker.ask or 0.0,
            "bid_size": ticker.bidSize or 0,
            "ask_size": ticker.askSize or 0,
        }
