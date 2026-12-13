"""Project-wide constants and date splits."""

from pathlib import Path

ETF_TICKERS: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "TLT",
    "GLD",
    "EFA",
    "EEM",
    "IEF",
    "LQD",
    "VNQ",
)
CASH_COL: str = "CASH"
ALL_ASSETS: tuple[str, ...] = ETF_TICKERS + (CASH_COL,)

FRED_TBILL_SERIES: str = "DGS3MO"
FRED_CSV_URL: str = (
    f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={FRED_TBILL_SERIES}"
)

# Earliest common date (GLD inception is 2004-11-18) through locked test end.
DATA_START: str = "2004-11-18"
DATA_END: str = "2026-11-30"

# Evaluation splits (inclusive).
WARMUP_START: str = "2005-01-01"
WARMUP_END: str = "2007-12-31"
DEV_START: str = "2008-01-01"
DEV_END: str = "2018-12-31"
TEST_START: str = "2019-01-01"
TEST_END: str = "2026-11-30"

TRADING_DAYS_PER_YEAR: int = 252
DEFAULT_COST_BPS: float = 5.0  # 5 bps = 0.0005 per dollar of ETF traded

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOT_DIR: Path = PROJECT_ROOT / "data" / "snapshot"
