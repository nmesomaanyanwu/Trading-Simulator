"""
Alpaca WebSocket market data feed.

Connects to Alpaca's real-time IEX data stream, subscribes to bars and quotes
for the configured symbols, and pushes MarketDataEvents onto the engine queue
with sub-second latency.
"""
import asyncio
import json
import time
from typing import List

from loguru import logger

from config import AlpacaConfig
from core.events import MarketDataEvent


class AlpacaFeed:
    def __init__(self, cfg: AlpacaConfig, symbols: List[str], event_queue: asyncio.Queue):
        self.cfg = cfg
        self.symbols = symbols
        self.event_queue = event_queue
        self._ws = None
        self._running = False
        self._last_quotes: dict = {}   # symbol → latest quote data

    async def start(self) -> None:
        self._running = True
        while self._running:
            try:
                await self._connect_and_stream()
            except Exception as e:
                logger.error(f"Alpaca feed error: {e}. Reconnecting in 5s…")
                await asyncio.sleep(5)

    async def stop(self) -> None:
        self._running = False
        if self._ws:
            await self._ws.close()

    async def _connect_and_stream(self) -> None:
        import websockets

        logger.info(f"Connecting to Alpaca stream: {self.cfg.ws_url}")
        async with websockets.connect(self.cfg.ws_url) as ws:
            self._ws = ws

            # Auth
            await ws.send(json.dumps({
                "action": "auth",
                "key": self.cfg.api_key,
                "secret": self.cfg.secret_key,
            }))
            auth_resp = json.loads(await ws.recv())
            self._check_response(auth_resp, "auth")

            # Subscribe to minute bars and quotes
            await ws.send(json.dumps({
                "action": "subscribe",
                "bars": self.symbols,
                "quotes": self.symbols,
            }))
            sub_resp = json.loads(await ws.recv())
            self._check_response(sub_resp, "subscribe")
            logger.info(f"Subscribed to {self.symbols}")

            async for raw in ws:
                if not self._running:
                    break
                messages = json.loads(raw)
                if isinstance(messages, list):
                    for msg in messages:
                        await self._handle_message(msg)
                else:
                    await self._handle_message(messages)

    async def _handle_message(self, msg: dict) -> None:
        t = msg.get("T")

        if t == "b":  # bar
            sym = msg.get("S", "")
            quote = self._last_quotes.get(sym, {})
            event = MarketDataEvent(
                symbol=sym,
                timestamp=time.time(),
                open=float(msg.get("o", 0)),
                high=float(msg.get("h", 0)),
                low=float(msg.get("l", 0)),
                close=float(msg.get("c", 0)),
                volume=int(msg.get("v", 0)),
                vwap=float(msg.get("vw", 0)),
                bid=quote.get("bid", 0.0),
                ask=quote.get("ask", 0.0),
                bid_size=quote.get("bid_size", 0),
                ask_size=quote.get("ask_size", 0),
            )
            await self.event_queue.put(event)

        elif t == "q":  # quote update – cache for next bar
            sym = msg.get("S", "")
            self._last_quotes[sym] = {
                "bid": float(msg.get("bp", 0)),
                "ask": float(msg.get("ap", 0)),
                "bid_size": int(msg.get("bs", 0)),
                "ask_size": int(msg.get("as", 0)),
            }

        elif t == "error":
            logger.error(f"Alpaca stream error: {msg}")

    @staticmethod
    def _check_response(resp, action: str) -> None:
        if isinstance(resp, list):
            for r in resp:
                if r.get("T") == "error":
                    raise ConnectionError(f"Alpaca {action} failed: {r}")
        elif isinstance(resp, dict) and resp.get("T") == "error":
            raise ConnectionError(f"Alpaca {action} failed: {resp}")
