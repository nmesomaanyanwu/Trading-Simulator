"""
Historical OHLCV data loader for backtesting.

Fetches data from yfinance (free, no API key) and converts to
MarketDataEvent sequences that the engine can replay.
"""
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from config import BacktestConfig
from core.events import MarketDataEvent


def fetch_ohlcv(
    symbols: List[str],
    start: str,
    end: str,
    interval: str = "1d",
) -> Dict[str, pd.DataFrame]:
    """
    Download OHLCV data from Yahoo Finance.
    Returns {symbol: DataFrame} with columns [Open, High, Low, Close, Volume].
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance required for historical data: pip install yfinance")

    data: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        logger.info(f"Fetching {sym} from {start} to {end} ({interval})")
        try:
            ticker = yf.download(
                sym,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=True,
                progress=False,
            )
            if ticker.empty:
                logger.warning(f"No data for {sym}")
                continue
            ticker.index = pd.to_datetime(ticker.index, utc=True)
            data[sym] = ticker
        except Exception as e:
            logger.error(f"Failed to fetch {sym}: {e}")

    return data


def build_event_stream(
    data: Dict[str, pd.DataFrame],
    cfg: Optional[BacktestConfig] = None,
) -> List[MarketDataEvent]:
    """
    Merge all symbol DataFrames into a single time-sorted list of MarketDataEvents.
    """
    events: List[MarketDataEvent] = []

    for sym, df in data.items():
        # Handle MultiIndex columns from yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        for ts, row in df.iterrows():
            try:
                close = float(row["Close"])
                if close <= 0:
                    continue

                event = MarketDataEvent(
                    symbol=sym,
                    timestamp=ts.timestamp(),
                    open=float(row.get("Open", close)),
                    high=float(row.get("High", close)),
                    low=float(row.get("Low", close)),
                    close=close,
                    volume=int(row.get("Volume", 0)),
                    # No live quote data in historical mode
                    bid=close * 0.9999,
                    ask=close * 1.0001,
                )
                events.append(event)
            except (ValueError, KeyError):
                continue

    # Sort by timestamp so events are replayed in chronological order
    events.sort(key=lambda e: e.timestamp)
    logger.info(f"Built event stream: {len(events)} bars across {len(data)} symbols")
    return events
