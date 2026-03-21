# Live Paper Trading Simulator

A real-time paper trading engine in Python that connects to **Alpaca** and **Interactive Brokers** APIs, executing simulated orders against live market data streams via WebSocket with sub-second latency.

## Features

- **Event-driven architecture** — async `asyncio.Queue` pipeline: data feed → strategy → risk manager → order manager → portfolio
- **Dual strategy framework** — mean-reversion (Bollinger Band z-score) and momentum (dual EMA + RSI crossover) with configurable parameters
- **Risk management** — per-position sizing cap, stop-loss guard, max drawdown circuit breaker, daily loss limit
- **Real-time analytics** — realised/unrealised PnL, Sharpe ratio, max drawdown, win rate, profit factor (vectorised NumPy)
- **Adaptive LightGBM model** — retrains on a rolling window of trade outcomes; dynamically adjusts signal confidence and strategy weights to regime changes
- **Feature engineering pipeline** — rolling volatility, RSI divergence, order-book imbalance, spread dynamics, VWAP deviation, momentum, EMA gap
- **Historical backtesting** — replay 5+ years of OHLCV data (via yfinance) through the same engine used in live mode
- **Demo mode** — synthetic random-walk data; no API keys required

## Project Structure

```
├── main.py                   # Entry point + CLI
├── config.py                 # Typed config (loaded from .env)
├── core/
│   ├── events.py             # MarketDataEvent, SignalEvent, OrderEvent, FillEvent
│   ├── engine.py             # Async event dispatcher
│   ├── portfolio.py          # Position tracking & vectorised PnL
│   └── order_manager.py      # Alpaca / IBKR / simulated order routing
├── strategies/
│   ├── base.py               # BaseStrategy (bar buffer, helpers)
│   ├── mean_reversion.py     # Bollinger Band z-score fade
│   └── momentum.py           # Dual EMA crossover + RSI filter
├── risk/
│   └── manager.py            # Signal validation & position sizing
├── analytics/
│   └── pnl.py                # PnL tracker & session analytics
├── ml/
│   ├── features.py           # Real-time feature engineering
│   └── adaptive_model.py     # LightGBM online learner
├── data/
│   ├── alpaca_feed.py        # Alpaca WebSocket feed
│   ├── ibkr_feed.py          # IBKR real-time feed (ib_insync)
│   └── historical.py         # yfinance OHLCV loader
└── backtest/
    └── backtester.py         # Historical replay engine
```

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Configure API keys**
```bash
cp .env.example .env
# Fill in ALPACA_API_KEY and ALPACA_SECRET_KEY
```

Get free Alpaca paper trading keys at [alpaca.markets](https://alpaca.markets).

## Usage

**Demo mode** (no API keys — synthetic data):
```bash
python main.py
```

**Live paper trading via Alpaca:**
```bash
python main.py
```

**Live paper trading via IBKR** (requires TWS or IB Gateway on port 7497):
```bash
python main.py --ibkr
```

**Backtest:**
```bash
python main.py --backtest
python main.py --backtest --start 2019-01-01 --end 2024-01-01
python main.py --backtest --symbols AAPL MSFT TSLA --capital 50000
```

## CLI Options

| Flag | Description |
|---|---|
| `--backtest` | Run in historical backtest mode |
| `--ibkr` | Use Interactive Brokers instead of Alpaca |
| `--symbols SYM ...` | Override symbol list |
| `--capital N` | Set starting capital (default: $100,000) |
| `--start YYYY-MM-DD` | Backtest start date |
| `--end YYYY-MM-DD` | Backtest end date |

## Risk Parameters (config.py)

| Parameter | Default | Description |
|---|---|---|
| `max_position_pct` | 10% | Max portfolio weight per position |
| `stop_loss_pct` | 2% | Stop-loss guard threshold |
| `max_drawdown_pct` | 15% | Portfolio drawdown halt |
| `daily_loss_limit_pct` | 5% | Daily loss circuit breaker |
| `max_open_positions` | 10 | Max concurrent positions |

## Adaptive Model

The LightGBM model retrains every 50 trades on a rolling 500-trade window. Features fed into the model:

- Rolling volatility, RSI, RSI divergence
- Order-book imbalance, bid-ask spread %
- VWAP deviation, volume ratio
- 1/5/10-bar momentum, EMA gap, intrabar range

Signals below a 45% win-probability threshold are suppressed. Strategy weights are shifted toward the higher Sharpe strategy after each retrain.

## IBKR Setup

1. Open TWS or IB Gateway
2. Enable API: *File → Global Configuration → API → Enable ActiveX and Socket Clients*
3. Set socket port to **7497** (paper) or **7496** (live)
4. Run `python main.py --ibkr`
