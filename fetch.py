from __future__ import annotations

from datetime import date

from data_sourcer import fetch_price_data


def _prompt(prompt: str, *, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    val = input(f"{prompt}{suffix}: ").strip()
    return val if val else (default or "")


def main() -> None:
    ticker = _prompt("Ticker (e.g. AAPL)").upper()
    start = _prompt("Start date (YYYY-MM-DD)")
    end = _prompt("End date (YYYY-MM-DD)")
    interval_str = _prompt("Interval in days", default="1")
    data_dir = _prompt("Output folder", default="data")

    try:
        interval_days = int(interval_str)
    except ValueError as e:
        raise SystemExit("Interval must be an integer number of days.") from e

    # This will create the CSV (or load it if already cached).
    df = fetch_price_data(
        ticker=ticker,
        interval_days=interval_days,
        start=start,
        end=end,
        data_dir=data_dir,
        use_cache=True,
    )

    start_iso = date.fromisoformat(start).isoformat()
    end_iso = date.fromisoformat(end).isoformat()
    out_name = f"{ticker}_{interval_days}_data_{start_iso}_{end_iso}.csv"
    print(f"Wrote/loaded: {data_dir}/{out_name} ({len(df)} rows)")


if __name__ == "__main__":
    main()

