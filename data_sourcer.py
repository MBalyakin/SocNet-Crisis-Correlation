from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Union

import pandas as pd
import yfinance as yf


DateLike = Union[str, date, datetime]


def _normalize_date(d: DateLike) -> date:
    if isinstance(d, date) and not isinstance(d, datetime):
        return d
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, str):
        # Expect ISO format "YYYY-MM-DD"
        return date.fromisoformat(d)
    raise TypeError(f"Unsupported date type: {type(d)!r}")


def _build_cache_path(
    ticker: str,
    interval_days: int,
    start: DateLike,
    end: DateLike,
    data_dir: Union[str, Path] = ".",
) -> Path:
    start_d = _normalize_date(start).isoformat()
    end_d = _normalize_date(end).isoformat()
    fname = f"{ticker}_{interval_days}_data_{start_d}_{end_d}.csv"
    return Path(data_dir) / fname


def store_price_data_csv(
    df: pd.DataFrame,
    *,
    ticker: str,
    interval_days: int,
    start: DateLike,
    end: DateLike,
    data_dir: Union[str, Path] = ".",
) -> Path:
    """
    Store price data to a CSV named {ticker}_{interval}_data_{start}_{end}.csv
    with exactly two columns: day, closing_price.
    """
    path = _build_cache_path(
        ticker=ticker,
        interval_days=interval_days,
        start=start,
        end=end,
        data_dir=data_dir,
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    out = df.copy()
    if "day" not in out.columns or "closing_price" not in out.columns:
        raise ValueError("DataFrame must contain columns: 'day' and 'closing_price'")

    out = out[["day", "closing_price"]]
    out.to_csv(path, index=False)
    return path


def fetch_price_data(
    ticker: str,
    interval_days: int,
    start: DateLike,
    end: DateLike,
    *,
    data_dir: Union[str, Path] = ".",
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch (or load cached) closing price data for ticker between start and end (inclusive),
    grouped into windows of `interval_days` calendar days starting at `start`.

    Returns a DataFrame with exactly two columns:
      - day: ISO date string (YYYY-MM-DD) for the last available trading day in each window
      - closing_price: closing price for that day

    Caching:
      - Before fetching, checks for an existing CSV with the name pattern:
        {ticker}_{interval}_data_{start}_{end}.csv
      - If present and `use_cache=True`, loads and returns it.
    """
    if not isinstance(interval_days, int) or interval_days <= 0:
        raise ValueError("interval_days must be a positive integer")

    start_d = _normalize_date(start)
    end_d = _normalize_date(end)
    if end_d < start_d:
        raise ValueError("end must be on/after start")

    cache_path = _build_cache_path(
        ticker=ticker,
        interval_days=interval_days,
        start=start_d,
        end=end_d,
        data_dir=data_dir,
    )
    if use_cache and cache_path.exists():
        cached = pd.read_csv(cache_path)
        if "closing_price" in cached.columns:
            return cached[["day", "closing_price"]]
        if "close" in cached.columns:
            cached = cached.rename(columns={"close": "closing_price"})
            return cached[["day", "closing_price"]]
        raise ValueError(f"Cached file missing expected columns: {cache_path}")

    # yfinance "end" is exclusive; make our end inclusive by adding one day.
    yf_end = end_d + timedelta(days=1)
    raw = yf.download(
        ticker,
        start=start_d.isoformat(),
        end=yf_end.isoformat(),
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )

    if raw is None or raw.empty:
        raise ValueError(f"No price data returned for {ticker!r} in the given range")

    # Standardize both single- and multi-index column outputs.
    if isinstance(raw.columns, pd.MultiIndex):
        # Common case: columns like ('Close', 'AAPL') if multiple tickers;
        # for single ticker we still pick the first/only.
        if ("Close" in raw.columns.get_level_values(0)) and (ticker in raw.columns.get_level_values(1)):
            close = raw["Close"][ticker]
        else:
            close = raw["Close"].iloc[:, 0]
    else:
        if "Close" not in raw.columns:
            raise ValueError("Yahoo response missing 'Close' column")
        close = raw["Close"]

    daily = (
        close.dropna()
        .to_frame(name="closing_price")
        .reset_index()
        .rename(columns={"Date": "day", "Datetime": "day"})
    )

    if "day" not in daily.columns or daily.empty:
        raise ValueError(f"No usable daily close data for {ticker!r} in the given range")

    daily["day"] = pd.to_datetime(daily["day"]).dt.date
    daily = daily.sort_values("day")

    # Group into interval_days windows based on calendar-day offsets from start.
    start_ts = pd.Timestamp(start_d)
    day_ts = pd.to_datetime(daily["day"])
    window_idx = ((day_ts - start_ts).dt.days // interval_days).astype("int64")
    daily["_window"] = window_idx

    # For each window, take the last available trading day & its close.
    sampled = daily.groupby("_window", as_index=False).tail(1)
    sampled = sampled[["day", "closing_price"]].copy()
    sampled["day"] = sampled["day"].map(lambda x: x.isoformat())

    # Persist to cache with the required naming convention.
    store_price_data_csv(
        sampled,
        ticker=ticker,
        interval_days=interval_days,
        start=start_d,
        end=end_d,
        data_dir=data_dir,
    )
    return sampled

