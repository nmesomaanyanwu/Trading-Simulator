"""
Entry point for the Live Paper Trading Simulator.

Modes:
  python main.py               → live paper trading (Alpaca)
  python main.py --backtest    → historical backtest
  python main.py --ibkr        → live paper trading (IBKR)
  python main.py --symbols AAPL MSFT TSLA   → override symbols

Environment:
  Copy .env.example → .env and fill in your Alpaca API keys.
"""
import argparse
import asyncio
import sys

from loguru import logger

from config import Config
from core.engine import TradingEngine
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper Trading Simulator")
    parser.add_argument("--backtest", action="store_true", help="Run in backtest mode")
    parser.add_argument("--ibkr", action="store_true", help="Use IBKR instead of Alpaca")
    parser.add_argument(
        "--symbols", nargs="+", default=None, help="Override symbols (e.g. AAPL MSFT)"
    )
    parser.add_argument("--capital", type=float, default=None, help="Starting capital")
    parser.add_argument(
        "--start", default=None, help="Backtest start date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end", default=None, help="Backtest end date (YYYY-MM-DD)"
    )
    return parser.parse_args()


def configure(args: argparse.Namespace) -> Config:
    cfg = Config()

    if args.symbols:
        cfg.symbols = args.symbols
    if args.capital:
        cfg.initial_capital = args.capital
    if args.ibkr:
        cfg.data_source = "ibkr"
    if args.backtest:
        cfg.mode = "backtest"
    if args.start:
        cfg.backtest.start_date = args.start
    if args.end:
        cfg.backtest.end_date = args.end

    return cfg


def setup_logger(cfg: Config) -> None:
    logger.remove()
    logger.add(sys.stderr, level=cfg.log_level, colorize=True)
    logger.add(cfg.log_file, level="DEBUG", rotation="10 MB", retention="7 days")


def build_strategies(cfg: Config) -> list:
    return [
        MeanReversionStrategy(
            symbols=cfg.symbols,
            cfg=cfg.strategy.mean_reversion,
            base_quantity=20,
        ),
        MomentumStrategy(
            symbols=cfg.symbols,
            cfg=cfg.strategy.momentum,
            base_quantity=20,
        ),
    ]


# ------------------------------------------------------------------
# Live trading
# ------------------------------------------------------------------

async def run_live(cfg: Config) -> None:
    engine = TradingEngine(cfg)
    for strategy in build_strategies(cfg):
        engine.add_strategy(strategy)

    if cfg.data_source == "alpaca":
        feed = _alpaca_feed(cfg, engine.event_queue)
    else:
        feed = _ibkr_feed(cfg, engine.event_queue)

    logger.info("Starting live paper trading…")
    try:
        await asyncio.gather(feed.start(), engine.run())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        await engine.stop()
        await feed.stop()


def _alpaca_feed(cfg: Config, queue: asyncio.Queue):
    from data.alpaca_feed import AlpacaFeed
    if not cfg.alpaca.api_key or not cfg.alpaca.secret_key:
        logger.warning(
            "Alpaca API keys not set. Copy .env.example → .env and fill in your keys.\n"
            "Running in DEMO mode with synthetic bar data."
        )
        return _demo_feed(cfg, queue)
    return AlpacaFeed(cfg.alpaca, cfg.symbols, queue)


def _ibkr_feed(cfg: Config, queue: asyncio.Queue):
    from data.ibkr_feed import IBKRFeed
    return IBKRFeed(cfg.ibkr, cfg.symbols, queue)


def _demo_feed(cfg: Config, queue: asyncio.Queue):
    """Generates synthetic random-walk bars for demo / integration testing."""
    return DemoFeed(cfg.symbols, queue)


# ------------------------------------------------------------------
# Backtest
# ------------------------------------------------------------------

async def run_backtest(cfg: Config) -> dict:
    from backtest.backtester import Backtester

    bt = Backtester(cfg)
    for strategy in build_strategies(cfg):
        bt.add_strategy(strategy)

    return await bt.run()


# ------------------------------------------------------------------
# Demo feed (no API keys required)
# ------------------------------------------------------------------

class DemoFeed:
    """Streams synthetic random-walk OHLCV bars for offline testing."""

    def __init__(self, symbols: list, queue: asyncio.Queue, interval: float = 1.0):
        self.symbols = symbols
        self.queue = queue
        self.interval = interval
        self._running = False
        self._prices = {sym: 150.0 for sym in symbols}

    async def start(self) -> None:
        import random
        import time
        from core.events import MarketDataEvent

        self._running = True
        logger.info("Demo feed started (synthetic data)")

        while self._running:
            for sym in self.symbols:
                price = self._prices[sym]
                ret = random.gauss(0, 0.005)
                close = max(1.0, price * (1 + ret))
                high = close * (1 + abs(random.gauss(0, 0.002)))
                low = close * (1 - abs(random.gauss(0, 0.002)))
                open_ = price
                volume = random.randint(500_000, 5_000_000)
                bid = close * 0.9998
                ask = close * 1.0002
                bid_size = random.randint(100, 5000)
                ask_size = random.randint(100, 5000)

                event = MarketDataEvent(
                    symbol=sym,
                    timestamp=time.time(),
                    open=open_,
                    high=high,
                    low=low,
                    close=close,
                    volume=volume,
                    vwap=close,
                    bid=bid,
                    ask=ask,
                    bid_size=bid_size,
                    ask_size=ask_size,
                )
                await self.queue.put(event)
                self._prices[sym] = close

            await asyncio.sleep(self.interval)

    async def stop(self) -> None:
        self._running = False


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

async def main() -> None:
    args = parse_args()
    cfg = configure(args)
    setup_logger(cfg)

    logger.info(
        f"Paper Trading Simulator | mode={cfg.mode} | "
        f"source={cfg.data_source} | symbols={cfg.symbols}"
    )

    if cfg.mode == "backtest":
        await run_backtest(cfg)
    else:
        await run_live(cfg)


if __name__ == "__main__":
    asyncio.run(main())
