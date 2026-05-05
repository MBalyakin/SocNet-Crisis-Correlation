from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def _normalize_columns(cols: Iterable[str]) -> list[str]:
    return [str(c).strip().lower() for c in cols]


def resolve_csv_for_ticker(ticker: str, *, data_dir: str | Path = "data") -> Path:
    """
    Resolve a ticker symbol to a CSV path in `data_dir`.

    Matching rule: choose the most recently modified `*.csv` whose filename contains
    the ticker (case-insensitive). Errors if no match is found.
    """
    t = ticker.strip()
    if not t:
        raise ValueError("Ticker cannot be empty.")

    base = Path(data_dir)
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"Data directory not found: {base}")

    needle = t.lower()
    candidates = [p for p in base.glob("*.csv") if needle in p.name.lower()]
    if not candidates:
        raise FileNotFoundError(
            f"No CSV found for ticker {ticker!r} in {base} matching '*{ticker}*.csv'."
        )

    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_price_csv(
    path: str | Path,
    *,
    day_col: str = "day",
    price_col: str = "closing_price",
) -> pd.DataFrame:
    """
    Load a stock price CSV and standardize it to:
      - day: datetime64[ns] (normalized to midnight)
      - close: float

    Expected default schema (matches this repo's downloader):
      - day, closing_price
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {p}")

    df = pd.read_csv(p)
    if df.empty:
        raise ValueError(f"CSV is empty: {p}")

    orig_cols = list(df.columns)
    df.columns = _normalize_columns(df.columns)

    day_col_n = day_col.strip().lower()
    price_col_n = price_col.strip().lower()

    # A couple of helpful fallbacks for common vendor CSVs.
    if day_col_n not in df.columns:
        for alt in ("date", "datetime", "timestamp"):
            if alt in df.columns:
                day_col_n = alt
                break

    if price_col_n not in df.columns:
        for alt in ("close", "adj close", "adj_close", "closing price", "closingprice"):
            if alt in df.columns:
                price_col_n = alt
                break

    if day_col_n not in df.columns or price_col_n not in df.columns:
        raise ValueError(
            "CSV missing required columns.\n"
            f"- file: {p}\n"
            f"- expected: {day_col!r} and {price_col!r} (or common aliases)\n"
            f"- found: {orig_cols!r}"
        )

    out = df[[day_col_n, price_col_n]].copy()
    out = out.rename(columns={day_col_n: "day", price_col_n: "close"})

    out["day"] = pd.to_datetime(out["day"], errors="raise").dt.normalize()
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["day", "close"])
    out = out.sort_values("day")

    # Keep last value if duplicate days exist.
    out = out.drop_duplicates(subset=["day"], keep="last")

    if out.empty:
        raise ValueError(f"No usable rows after parsing/cleaning: {p}")

    return out.reset_index(drop=True)


def merge_on_common_days(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    *,
    name1: str = "s1",
    name2: str = "s2",
) -> pd.DataFrame:
    """
    Inner-join two standardized price DataFrames on common trading days.

    Inputs must have columns: day, close.
    Output columns: day, close_{name1}, close_{name2}
    """
    for idx, df in enumerate((df1, df2), start=1):
        missing = {"day", "close"} - set(df.columns)
        if missing:
            raise ValueError(f"df{idx} missing columns: {sorted(missing)}")

    merged = df1.merge(df2, on="day", how="inner", suffixes=(f"_{name1}", f"_{name2}"))
    merged = merged.sort_values("day").reset_index(drop=True)

    if merged.empty:
        r1 = (df1["day"].min(), df1["day"].max())
        r2 = (df2["day"].min(), df2["day"].max())
        raise ValueError(
            "No overlapping days between the two series after inner join.\n"
            f"- series1 range: {r1[0].date()} .. {r1[1].date()} ({len(df1)} rows)\n"
            f"- series2 range: {r2[0].date()} .. {r2[1].date()} ({len(df2)} rows)"
        )

    return merged


def _format_date_range(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"
    d0 = pd.to_datetime(df["day"].min()).date()
    d1 = pd.to_datetime(df["day"].max()).date()
    return f"{d0} .. {d1}"


def add_daily_returns(
    df: pd.DataFrame,
    *,
    close1_col: str,
    close2_col: str,
    out1_col: str = "ret1",
    out2_col: str = "ret2",
) -> pd.DataFrame:
    """
    Add daily returns for two close columns:
      return_t = (close_t - close_{t-1}) / close_{t-1}
    """
    missing = {close1_col, close2_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required close columns: {sorted(missing)}")

    out = df.copy()
    out[out1_col] = out[close1_col].pct_change()
    out[out2_col] = out[close2_col].pct_change()
    return out


def compute_k_median_ratio(
    df: pd.DataFrame,
    *,
    ret1_col: str,
    ret2_col: str,
    window: int = 20,
) -> pd.Series:
    """
    Compute a rolling k series where k(t) is the median of (abs(ret2) / abs(ret1))
    over the `window` trading days ending at day t (inclusive).

    Notes:
    - Ratios where ret1 == 0 or either return is non-finite are excluded (set to NaN)
      before the rolling median is applied.
    - min_periods=1 so that early rows (with fewer than `window` valid observations)
      still receive a k value derived from whatever data is available.
    """
    if window <= 0:
        raise ValueError("window must be a positive integer")

    missing = {ret1_col, ret2_col} - set[Any](df.columns)
    if missing:
        raise ValueError(f"Missing required return columns: {sorted(missing)}")

    ret1_abs = np.abs(df[ret1_col]).astype("float64")
    ret2_abs = np.abs(df[ret2_col]).astype("float64")

    # Exclude ret1==0 and non-finite values to avoid division by zero / inf.
    valid = (ret1_abs != 0.0) & np.isfinite(ret1_abs) & np.isfinite(ret2_abs)
    ratio = pd.Series(np.where(valid, ret2_abs / ret1_abs, np.nan), index=df.index, dtype="float64")
    ratio = ratio.where(np.isfinite(ratio))

    k_series = ratio.rolling(window=window, min_periods=1).median()

    if k_series.isna().all():
        raise ValueError("Cannot compute k: no finite ratio values available.")

    return k_series


def add_normalized_difference(
    df: pd.DataFrame,
    *,
    ret1_col: str,
    ret2_col: str,
    k: pd.Series,
    diff_col: str = "diff",
    eps: float = 1e-12,
) -> pd.DataFrame:
    """
    Add daily normalized difference:
      diff = (k(t) * ret1) - ret2 OR 
      diff = (k(t)*ret1 * ret2) * min(abs(k(t) * ret1), abs(ret2))/(max(abs(k(t)*ret1), abs(ret2))+eps)

    `k` must be a same-length Series providing a per-day scaling factor k(t),
    as returned by `compute_k_median_ratio`.
    """
    missing = {ret1_col, ret2_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required return columns: {sorted(missing)}")

    out = df.copy()
    ret1_mod = k * out[ret1_col]
    # standard scaled difference:
    # out[diff_col] = ret1_mod - out[ret2_col]
    # normalized difference:
    out[diff_col] = (
        np.sign(ret1_mod * out[ret2_col])
        * np.minimum(np.abs(ret1_mod), np.abs(out[ret2_col]))
        / (np.maximum(np.abs(ret1_mod), np.abs(out[ret2_col])) + eps)
    )
    return out


def add_short_term_avg(
    df: pd.DataFrame,
    *,
    diff_col: str = "diff",
    window: int = 20,
    out_col: str = "diff_short_ma",
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Add short-term rolling average of `diff_col`."""
    if window <= 0:
        raise ValueError("window must be a positive integer")
    if diff_col not in df.columns:
        raise ValueError(f"Missing required diff column: {diff_col!r}")

    out = df.copy()
    mp = window if min_periods is None else min_periods
    out[out_col] = out[diff_col].rolling(window=window, min_periods=mp).mean()
    return out


def add_long_term_avg_and_stats(
    df: pd.DataFrame,
    *,
    diff_col: str = "diff",
    window: int = 100,
    out_col: str = "diff_long_ma",
    out_std_col: str = "diff_rolling_std",
    min_periods: int | None = None,
) -> pd.DataFrame:
    """
    Add two rolling columns to `df` (both computed over `window` trading days):
      - `out_col`     : rolling mean of `diff_col`  (long-term average)
      - `out_std_col` : rolling std  of `diff_col`  (unaveraged, ddof=1)

    The rolling std at day t is calculated from the raw normalized-difference
    values on days [t-window+1 … t], so it evolves day-by-day rather than
    being a single constant over the whole history.
    """
    if window <= 0:
        raise ValueError("window must be a positive integer")
    if diff_col not in df.columns:
        raise ValueError(f"Missing required diff column: {diff_col!r}")

    out = df.copy()
    mp = window if min_periods is None else min_periods
    out[out_col] = out[diff_col].rolling(window=window, min_periods=mp).mean()
    # pandas rolling().std(ddof=1) computes the sample std within each window
    # using that window's own mean as the reference — never a global mean.
    # For the window ending at day t this is: sqrt( Σ(xᵢ − m_t)² / (n−1) )
    # where m_t = out[out_col][t] is the rolling average of those exact n days.
    out[out_std_col] = out[diff_col].rolling(window=window, min_periods=mp).std(ddof=1)
    return out


def add_normalized_difference_and_rolling(
    df: pd.DataFrame,
    *,
    ret1_col: str,
    ret2_col: str,
    k: pd.Series,
    window: int = 20,
    diff_col: str = "diff",
    roll_col: str = "diff_roll",
    min_periods: int | None = None,
) -> pd.DataFrame:
    """
    Add:
      diff = (k * ret1) - ret2
      diff_roll = rolling mean over `window` days
    """
    if window <= 0:
        raise ValueError("window must be a positive integer")

    missing = {ret1_col, ret2_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required return columns: {sorted(missing)}")

    out = df.copy()
    out = add_normalized_difference(out, ret1_col=ret1_col, ret2_col=ret2_col, k=k, diff_col=diff_col)
    mp = window if min_periods is None else min_periods
    out[roll_col] = out[diff_col].rolling(window=window, min_periods=mp).mean()
    return out


def _prompt_plot_backend(*, default: str = "matplotlib") -> str:
    """
    Prompt the user to choose a plot backend.
    Returns one of: 'matplotlib', 'html', 'both', 'none'.
    """
    options = ("matplotlib", "html", "both", "none")
    prompt = f"Plot backend [{'/'.join(options)}]"
    while True:
        raw = input(f"{prompt} [{default}]: ").strip().lower()
        if not raw:
            return default
        if raw in options:
            return raw
        print(f"  Please enter one of: {', '.join(options)}")


def _prompt_int(prompt: str, *, default: int) -> int:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as e:
        raise ValueError(f"Expected an integer for {prompt!r}, got {raw!r}.") from e
    if val <= 0:
        raise ValueError(f"{prompt} must be a positive integer.")
    return val


def show_diff_plot_matplotlib(
    df: pd.DataFrame,
    *,
    day_col: str = "day",
    diff_col: str = "diff",
    short_col: str = "diff_short_ma",
    long_col: str = "diff_long_ma",
    std_col: str | None = "diff_rolling_std",
    k_window: int | None = None,
    title: str = "Daily difference and rolling averages",
    out_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """
    Display an interactive matplotlib chart for short/long rolling averages of diff.

    The raw diff trace is intentionally omitted here for clarity; use the HTML
    plot if you need it.  The x-axis uses AutoDateLocator + ConciseDateFormatter
    so tick labels automatically reformat as you zoom (yearly → monthly → weekly
    → daily) using the standard matplotlib toolbar.

    `std_col` names a column in `df` containing the per-day rolling standard
    deviation; if present, time-varying ±1σ bands are drawn around zero.

    `out_path`: if given (e.g. "plot.png"), the figure is also saved to disk.
    """
    missing = {day_col, diff_col, short_col, long_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for plotting: {sorted(missing)}")

    try:
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Matplotlib is not installed. Install it with: pip install matplotlib"
        ) from e

    cols_to_use = [day_col, diff_col, short_col, long_col]
    if std_col is not None and std_col in df.columns:
        cols_to_use.append(std_col)
    plot_df = df[cols_to_use].copy().sort_values(day_col)
    days = plot_df[day_col]

    fig, ax = plt.subplots(figsize=(14, 6))

    # Raw diff trace omitted intentionally — rolling averages only.
    ax.plot(days, plot_df[short_col], label="short_ma", linewidth=1.3)
    (long_line,) = ax.plot(days, plot_df[long_col], label="long_ma", linewidth=1.5)
    long_color = long_line.get_color()

    roll_std = plot_df[std_col] if (std_col is not None and std_col in plot_df.columns) else None
    if roll_std is not None:
        # ±1σ bands track the long-term rolling average, not the origin.
        for sign, lbl in ((+1, "+1σ"), (-1, "-1σ")):
            ax.plot(days, plot_df[long_col] + sign * roll_std, linestyle="dashed",
                    linewidth=1.4, alpha=0.75, color=long_color, label=lbl)

    # AutoDateLocator + ConciseDateFormatter rescale ticks automatically on zoom.
    locator = mdates.AutoDateLocator(minticks=6, maxticks=14)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    full_title = title if k_window is None else f"{title}  [k-window: {k_window}d]"
    ax.set_title(full_title)
    ax.set_xlabel("day")
    ax.set_ylabel("value")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=150)

    if show:
        plt.show()


def write_diff_plot_html(
    df: pd.DataFrame,
    *,
    day_col: str = "day",
    diff_col: str = "diff",
    short_col: str = "diff_short_ma",
    long_col: str = "diff_long_ma",
    std_col: str | None = "diff_rolling_std",
    k_window: int | None = None,
    title: str = "Daily difference and rolling averages",
    out_path: str | Path = "diff_plot.html",
    show: bool = True,
) -> Path:
    """
    Write an interactive Plotly line chart (HTML) for diff + short/long rolling averages.

    `std_col` names a column in `df` containing the per-day rolling standard
    deviation; if present, time-varying ±1σ bands around zero are drawn as
    Scatter traces.

    This function imports Plotly lazily so the rest of the script can run without it.
    """
    missing = {day_col, diff_col, short_col, long_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for plotting: {sorted(missing)}")

    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Plotly is not installed. Install it in your venv with: pip install plotly"
        ) from e

    cols_to_use = [day_col, diff_col, short_col, long_col]
    if std_col is not None and std_col in df.columns:
        cols_to_use.append(std_col)
    plot_df = df[cols_to_use].copy().sort_values(day_col)

    LONG_MA_COLOR = "#00CC96"  # color shared between long_ma line and σ bands

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=plot_df[day_col], y=plot_df[diff_col], mode="lines", name="diff"))
    fig.add_trace(go.Scatter(x=plot_df[day_col], y=plot_df[short_col], mode="lines", name="short_ma"))
    fig.add_trace(go.Scatter(
        x=plot_df[day_col], y=plot_df[long_col], mode="lines", name="long_ma",
        line={"color": LONG_MA_COLOR},
    ))

    roll_std = plot_df[std_col] if (std_col is not None and std_col in plot_df.columns) else None
    if roll_std is not None:
        # ±1σ bands track the long-term rolling average, not the origin.
        for sign, label in ((+1, "+1σ"), (-1, "-1σ")):
            fig.add_trace(go.Scatter(
                x=plot_df[day_col],
                y=plot_df[long_col] + sign * roll_std,
                mode="lines",
                name=label,
                line={"dash": "dash", "width": 1.5, "color": LONG_MA_COLOR},
                opacity=0.7,
            ))

    full_title = title if k_window is None else f"{title}  [k-window: {k_window}d]"
    fig.update_layout(
        title=full_title,
        xaxis=dict(
            title="day",
            rangeslider=dict(visible=True),
            rangeselector=dict(
                buttons=[
                    dict(count=1, label="1m", step="month", stepmode="backward"),
                    dict(count=3, label="3m", step="month", stepmode="backward"),
                    dict(count=6, label="6m", step="month", stepmode="backward"),
                    dict(count=1, label="1y", step="year", stepmode="backward"),
                    dict(step="all", label="all"),
                ]
            ),
        ),
        yaxis_title="value",
        legend_title="series",
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_p, include_plotlyjs="cdn")
    if show:
        fig.show()
    return out_p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Load two stock CSVs by ticker (from a data folder), align on common days, "
            "and print a quick sanity-check summary."
        )
    )
    parser.add_argument("ticker1", type=str, help="First ticker symbol (e.g. GLD).")
    parser.add_argument("ticker2", type=str, help="Second ticker symbol (e.g. ^IXIC).")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Folder containing CSV files (default: data).",
    )
    parser.add_argument("--name1", default="s1", help="Label for first series (used in column names).")
    parser.add_argument("--name2", default="s2", help="Label for second series (used in column names).")
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-12,
        help="Epsilon added to ret2 when computing k (default: 1e-12).",
    )
    parser.add_argument(
        "--k-window",
        type=int,
        default=None,
        help="Rolling window in days used to compute k(t) (prompts if omitted; default 20).",
    )
    parser.add_argument(
        "--short-window",
        type=int,
        default=None,
        help="Short-term rolling window in days (prompts if omitted; default 20).",
    )
    parser.add_argument(
        "--long-window",
        type=int,
        default=None,
        help="Long-term rolling window in days (prompts if omitted; default 100).",
    )
    parser.add_argument(
        "--plot",
        choices=("matplotlib", "html", "both", "none"),
        default=None,
        help="Plot backend to use (prompts if omitted; default matplotlib).",
    )
    args = parser.parse_args(argv)

    k_window = args.k_window
    short_window = args.short_window
    long_window = args.long_window
    plot_backend = args.plot
    if k_window is None:
        k_window = _prompt_int("k rolling window (days)", default=20)
    if short_window is None:
        short_window = _prompt_int("Short-term window (days)", default=20)
    if long_window is None:
        long_window = _prompt_int("Long-term window (days)", default=100)
    if plot_backend is None:
        plot_backend = _prompt_plot_backend(default="matplotlib")

    csv1 = resolve_csv_for_ticker(args.ticker1, data_dir=args.data_dir)
    csv2 = resolve_csv_for_ticker(args.ticker2, data_dir=args.data_dir)

    s1 = load_price_csv(csv1)
    s2 = load_price_csv(csv2)
    merged = merge_on_common_days(s1, s2, name1=args.name1, name2=args.name2)

    print("Loaded series:")
    print(f"- {args.name1} ({args.ticker1}): {csv1}")
    print(f"  rows: {len(s1)}, {_format_date_range(s1)}")
    print(f"- {args.name2} ({args.ticker2}): {csv2}")
    print(f"  rows: {len(s2)}, {_format_date_range(s2)}")
    print()
    print("Merged (common days):")
    print(f"- rows: {len(merged)}")
    print(f"- date range: {_format_date_range(merged)}")
    print()

    close1_col = f"close_{args.name1}"
    close2_col = f"close_{args.name2}"
    merged = add_daily_returns(merged, close1_col=close1_col, close2_col=close2_col, out1_col="ret1", out2_col="ret2")
    k = compute_k_median_ratio(merged, ret1_col="ret1", ret2_col="ret2", window=k_window)
    merged["k"] = k
    merged = add_normalized_difference(merged, ret1_col="ret1", ret2_col="ret2", k=k, diff_col="diff")
    merged = add_short_term_avg(
        merged,
        diff_col="diff",
        window=short_window,
        out_col="diff_short_ma",
        min_periods=short_window,
    )
    merged = add_long_term_avg_and_stats(
        merged,
        diff_col="diff",
        window=long_window,
        out_col="diff_long_ma",
        out_std_col="diff_rolling_std",
        min_periods=long_window,
    )

    roll_std = merged["diff_rolling_std"]
    finite_std = roll_std[np.isfinite(roll_std)]
    print(f"k (rolling {k_window}-day median ratio) — min: {k.min():.6f}, median: {k.median():.6f}, max: {k.max():.6f}")
    if not finite_std.empty:
        print(
            f"diff rolling std ({long_window}-day window) — "
            f"min: {finite_std.min():.6f}, mean: {finite_std.mean():.6f}, max: {finite_std.max():.6f}"
        )
    print()
    print(
        merged[
            ["day", close1_col, close2_col, "ret1", "ret2", "k", "diff",
             "diff_short_ma", "diff_long_ma", "diff_rolling_std"]
        ]
        .head(12)
        .to_string(index=False)
    )

    plot_stem = f"diff_plot_{args.ticker1}_{args.ticker2}".replace("/", "_").replace("\\", "_")
    plot_title = f"Diff + rolling averages: {args.ticker1} vs {args.ticker2}"
    plot_kwargs: dict = dict(
        day_col="day",
        diff_col="diff",
        short_col="diff_short_ma",
        long_col="diff_long_ma",
        std_col="diff_rolling_std",
        k_window=k_window,
        title=plot_title,
    )
    print()
    if plot_backend in ("matplotlib", "both"):
        try:
            show_diff_plot_matplotlib(
                merged,
                **plot_kwargs,
                out_path=Path(args.data_dir) / f"{plot_stem}.png",
            )
            print(f"Saved plot image: {Path(args.data_dir) / f'{plot_stem}.png'}")
        except ModuleNotFoundError as e:
            print(f"Matplotlib plot skipped: {e}")
    if plot_backend in ("html", "both"):
        try:
            plot_path = write_diff_plot_html(
                merged,
                **plot_kwargs,
                out_path=Path(args.data_dir) / f"{plot_stem}.html",
            )
            print(f"Wrote HTML plot: {plot_path}")
        except ModuleNotFoundError as e:
            print(f"HTML plot skipped: {e}")
    if plot_backend == "none":
        print("Plotting skipped.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
