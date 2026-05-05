import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# ── Configuration ─────────────────────────────────────────────────────────────
CSV_FILE = "data\^IXIC_1_data_1985-01-01_2026-04-30.csv"   # <-- change this
# Set either/both to None to plot full history
START_YEAR = 1990  # <-- change this (e.g. 1995)
END_YEAR = 2026    # <-- change this (e.g. 2026)
# ──────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_FILE, parse_dates=["day"])
df = df.sort_values("day").reset_index(drop=True)

ticker = os.path.basename(CSV_FILE).split("_")[0]

if START_YEAR is not None:
    df = df[df["day"] >= pd.Timestamp(year=int(START_YEAR), month=1, day=1)]
if END_YEAR is not None:
    df = df[df["day"] <= pd.Timestamp(year=int(END_YEAR), month=12, day=31)]
df = df.reset_index(drop=True)

if df.empty:
    raise ValueError(
        f"No rows found for the selected range: START_YEAR={START_YEAR}, END_YEAR={END_YEAR}"
    )

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(df["day"], df["closing_price"], linewidth=1.2, color="#2563eb")
ax.fill_between(df["day"], df["closing_price"], alpha=0.08, color="#2563eb")

ax.set_title(f"{ticker} — Closing Price History", fontsize=15, fontweight="bold", pad=12)
ax.set_xlabel("Date", fontsize=11)
ax.set_ylabel("Closing Price (USD)", fontsize=11)

ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_minor_locator(mdates.YearLocator(1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.tick_params(axis="x", which="major", labelsize=9)

ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
ax.spines[["top", "right"]].set_visible(False)

date_range = f"{df['day'].min().strftime('%b %Y')} – {df['day'].max().strftime('%b %Y')}"
ax.text(0.01, 0.97, date_range, transform=ax.transAxes,
        fontsize=9, color="gray", va="top")

plt.tight_layout()
plt.show()
