import os
from dataclasses import dataclass, field
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()


@dataclass
class AlpacaConfig:
    api_key: str = field(default_factory=lambda: os.getenv("ALPACA_API_KEY", ""))
    secret_key: str = field(default_factory=lambda: os.getenv("ALPACA_SECRET_KEY", ""))
    paper: bool = True
    base_url: str = "https://paper-api.alpaca.markets"
    data_url: str = "https://data.alpaca.markets"
    ws_url: str = "wss://stream.data.alpaca.markets/v2/iex"


@dataclass
class IBKRConfig:
    host: str = field(default_factory=lambda: os.getenv("IBKR_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("IBKR_PORT", "7497")))
    client_id: int = field(default_factory=lambda: int(os.getenv("IBKR_CLIENT_ID", "1")))


@dataclass
class RiskConfig:
    max_position_pct: float = 0.10      # max 10% of portfolio per position
    stop_loss_pct: float = 0.02         # 2% stop loss per position
    max_drawdown_pct: float = 0.15      # 15% max portfolio drawdown halt
    max_open_positions: int = 10
    daily_loss_limit_pct: float = 0.05  # 5% daily loss limit


@dataclass
class MeanReversionConfig:
    lookback: int = 20
    z_score_entry: float = 1.5
    z_score_exit: float = 0.5
    min_volume: int = 100_000


@dataclass
class MomentumConfig:
    fast_period: int = 10
    slow_period: int = 30
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    min_volume: int = 100_000


@dataclass
class StrategyConfig:
    mean_reversion: MeanReversionConfig = field(default_factory=MeanReversionConfig)
    momentum: MomentumConfig = field(default_factory=MomentumConfig)
    # Weights adjusted dynamically by adaptive model
    strategy_weights: Dict[str, float] = field(
        default_factory=lambda: {"mean_reversion": 0.5, "momentum": 0.5}
    )


@dataclass
class MLConfig:
    retrain_every_n_trades: int = 50    # retrain after this many new trades
    rolling_window: int = 500           # samples in training window
    min_samples_to_train: int = 50      # minimum trades before first train
    learning_rate: float = 0.05
    n_estimators: int = 100
    num_leaves: int = 31
    feature_lookback: int = 30          # bars for feature computation


@dataclass
class BacktestConfig:
    start_date: str = "2019-01-01"
    end_date: str = "2024-01-01"
    interval: str = "1d"               # yfinance interval
    commission_per_share: float = 0.0  # paper trading, zero commission


@dataclass
class Config:
    alpaca: AlpacaConfig = field(default_factory=AlpacaConfig)
    ibkr: IBKRConfig = field(default_factory=IBKRConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)

    symbols: List[str] = field(
        default_factory=lambda: ["AAPL", "GOOGL", "MSFT", "TSLA", "SPY"]
    )
    initial_capital: float = 100_000.0
    data_source: str = "alpaca"  # "alpaca" | "ibkr"
    mode: str = "live"           # "live" | "backtest"
    log_level: str = "INFO"
    log_file: str = "trading.log"


config = Config()
