"""Stage 1 - exploratory analysis. Prints the key numbers and saves the figures.

Run from the project root:  python src/eda.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES = Path("reports/figures")
BLUE, RED, INK, MUTED, GRID = "#2a78d6", "#e34948", "#0b0b0b", "#52514e", "#e1e0d9"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]


def clean_axis(axis, title, ylabel):
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    axis.set_ylabel(ylabel, color=MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=MUTED, length=0)


def save(figure, name):
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=180)
    plt.close(figure)


def expected_log_rpm(frame, usable):
    """Log-linear reference model fitted on usable rows: distance, equipment, cities, weight, day.

    It is a diagnostic tool for spotting anomalies, not the final model.
    """
    log_distance = np.log(frame["distance"])
    parts = [
        pd.DataFrame({"d1": log_distance, "d2": log_distance**2, "d3": log_distance**3}),
        (frame["weight"].abs().fillna(frame["weight"].abs().median()) / 10_000).rename("weight"),
    ]
    for column in ["equipment", "pickup", "delivery", "date"]:
        parts.append(pd.get_dummies(frame[column], prefix=column, drop_first=True, dtype=float))
    design = pd.concat(parts, axis=1)
    design.insert(0, "intercept", 1.0)
    target = np.log(frame["rpm"])
    coef, *_ = np.linalg.lstsq(design[usable].to_numpy(), target[usable].to_numpy(), rcond=None)
    coef = pd.Series(coef, index=design.columns)
    day_columns = [c for c in design.columns if c.startswith("date_")]
    day_effect = pd.concat([pd.Series([0.0]), coef[day_columns]])
    day_effect.index = sorted(frame["date"].unique())
    return design.to_numpy() @ coef.to_numpy(), np.exp(day_effect - day_effect.mean())


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv("data/train_test.csv", parse_dates=["date"])
    final = pd.read_csv("data/validation.csv", parse_dates=["date"])
    train["rpm"] = train["posted_rate"] / train["distance"]
    month = train["date"].dt.month

    print("== Basic quality checks ==")
    for name, frame in (("train", train), ("validation", final)):
        print(
            f"{name}: rows={len(frame)}, dates={frame['date'].min():%Y-%m-%d}..{frame['date'].max():%Y-%m-%d}, "
            f"duplicate ids={frame['load_id'].duplicated().sum()}, "
            f"missing weight={frame['weight'].isna().sum()}, "
            f"missing market_index={frame['market_index'].isna().sum()}, "
            f"negative weight={(frame['weight'] < 0).sum()} ({(frame['weight'] < 0).mean():.2%})"
        )
    known = set(train["pickup"]) | set(train["delivery"])
    unseen = ~final["pickup"].isin(known) | ~final["delivery"].isin(known)
    cities = (set(final["pickup"]) | set(final["delivery"])) - known
    print(f"validation rows touching an unseen city: {unseen.sum()} ({unseen.mean():.1%}) -> {sorted(cities)}")

    print("\n== quote_signal vs rate per mile (Spearman) ==")
    rho = train.groupby(month)[["rpm", "quote_signal"]].apply(
        lambda g: g["rpm"].corr(g["quote_signal"], method="spearman")
    )
    print(rho.round(3).to_string())

    print("\n== Price anomalies ==")
    band = pd.cut(train["distance"], 40)
    ratio = train["rpm"] / train.groupby([band, "equipment"], observed=True)["rpm"].transform("median")
    outlier = ~ratio.between(0.5, 2)
    print(f"rows outside 0.5x-2x of the typical rate: {outlier.sum()} ({outlier.mean():.2%})")
    usable = ~outlier & (train["weight"] > 0)
    predicted, day_effect = expected_log_rpm(train, usable)
    residual = np.log(train["rpm"]) - predicted
    print(f"reference model residual std on usable rows: {residual[usable].std():.4f} (log scale)")
    aligned = outlier & month.isin(rho.index[rho > 0.9])
    print(
        "outliers, months where quote_signal is aligned: "
        f"corr with recorded rpm={train.loc[aligned, 'quote_signal'].corr(train.loc[aligned, 'rpm']):.3f}, "
        "corr with expected rpm="
        f"{train.loc[aligned, 'quote_signal'].corr(pd.Series(np.exp(predicted), index=train.index)[aligned]):.3f}"
    )

    suspects = train.loc[outlier, ["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date",
                                   "quote_signal", "posted_rate"]].copy()
    suspects["expected_rate"] = (np.exp(predicted) * train["distance"])[outlier].round(2)
    suspects["times_expected"] = (suspects["posted_rate"] / suspects["expected_rate"]).round(2)
    suspects.to_csv("reports/corrupted_prices.csv", index=False)
    high = suspects["times_expected"] > 1
    print(f"too high: {high.sum()} ({suspects.loc[high, 'times_expected'].min()}x to {suspects.loc[high, 'times_expected'].max()}x), "
          f"too low: {(~high).sum()} ({suspects.loc[~high, 'times_expected'].min()}x to {suspects.loc[~high, 'times_expected'].max()}x)")
    normal_ratio = np.exp(residual[~outlier])
    print(f"all other loads: {normal_ratio.min():.2f}x to {normal_ratio.max():.2f}x of expected")
    print("share by month:", outlier.groupby(month).mean().round(4).to_dict())
    print("share by equipment:", outlier.groupby(train["equipment"]).mean().round(4).to_dict())
    print("share by distance quartile:", outlier.groupby(pd.qcut(train["distance"], 4, labels=False)).mean().round(4).to_dict())

    print("\n== Negative weights: do they price like abs(weight)? ==")
    negative = ~outlier & (train["weight"] < 0)
    print(f"residual using abs(weight): mean={residual[negative].mean():.4f}, std={residual[negative].std():.4f}")

    print("\n== Market level around quarter ends (day effect) ==")
    for last, first in (("2025-03-31", "2025-04-01"), ("2025-06-30", "2025-07-01"), ("2025-09-30", "2025-10-01")):
        print(f"{last}: {day_effect[pd.Timestamp(last)]:.3f} -> {first}: {day_effect[pd.Timestamp(first)]:.3f}")

    print("\n== Level shifts that match market_index jumps ==")
    market = train.groupby("date")["market_index"].median()
    for before, after in (("2025-04-15", "2025-04-16"), ("2025-07-24", "2025-07-25")):
        a, b = pd.Timestamp(before), pd.Timestamp(after)
        print(f"{before} -> {after}: price {day_effect[a]:.3f} -> {day_effect[b]:.3f}, "
              f"market_index {market[a]:.2f} -> {market[b]:.2f}")

    figure, axis = plt.subplots(figsize=(8, 4))
    bars = axis.bar(MONTHS, rho, width=0.6, color=np.where(rho >= 0, BLUE, RED))
    axis.bar_label(bars, fmt="%.2f", padding=3, color=INK, fontsize=9)
    axis.axhline(0, color=MUTED, linewidth=1)
    axis.set_ylim(-1.2, 1.2)
    clean_axis(axis, "quote_signal flips sign from month to month", "Spearman correlation with $/mile")
    save(figure, "01_quote_signal_by_month.png")

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.hist(ratio, bins=np.geomspace(0.1, 8, 90), color=BLUE)
    axis.set_xscale("log")
    axis.set_yscale("log")
    ticks = [0.1, 0.25, 0.5, 1, 2, 4, 8]
    axis.set_xticks(ticks, [f"{t:g}x" for t in ticks])
    axis.minorticks_off()
    for limit in (0.5, 2):
        axis.axvline(limit, color=MUTED, linestyle="--", linewidth=1)
    clean_axis(axis, "Corrupted prices sit in two islands, far from normal loads", "Loads (log scale)")
    axis.set_xlabel("Rate per mile / typical rate for same distance and equipment", color=MUTED)
    save(figure, "02_price_outliers.png")

    figure, axis = plt.subplots(figsize=(8, 4))
    for i, start in enumerate(("2025-03-01", "2025-06-01", "2025-09-01")):
        start = pd.Timestamp(start)
        axis.axvspan(start, start + pd.offsets.MonthEnd(0), color=GRID, alpha=0.6, linewidth=0,
                     label="Quarter-end month" if i == 0 else None)
    axis.plot(day_effect.index, day_effect, color=BLUE, linewidth=2, label="Daily price level")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.legend(frameon=False, loc="upper left", labelcolor=MUTED)
    clean_axis(axis, "Prices follow a weekly cycle and drop when a quarter closes", "Price level (1.00 = average)")
    save(figure, "03_daily_market_level.png")

    print("\n== What the flip looks like: typical quote_signal for cheap and expensive loads ==")
    normal = train[~outlier]
    groups = pd.cut(normal["rpm"], [0, 1.9, 2.1, 2.3, 2.5, 9], labels=["<1.9", "1.9-2.1", "2.1-2.3", "2.3-2.5", ">2.5"])
    table = normal.pivot_table(index=groups, columns=normal["date"].dt.month, values="quote_signal",
                               aggfunc="median", observed=True)
    print(table.round(2).to_string())
    total = (normal["rpm"] + normal["quote_signal"]).groupby(normal["date"].dt.month)
    gap = (normal["quote_signal"] - normal["rpm"]).groupby(normal["date"].dt.month)
    print(pd.DataFrame({"sum_median": total.median(), "sum_std": total.std(),
                        "gap_median": gap.median(), "gap_std": gap.std()}).round(3).to_string())

    figure, axes = plt.subplots(1, 3, figsize=(10, 4), sharex=True, sharey=True)
    for axis, number, label in zip(axes, (1, 5, 8), ("January: copies", "May: mirrors", "August: unrelated")):
        sample = normal[normal["date"].dt.month == number].sample(1200, random_state=0)
        axis.scatter(sample["rpm"], sample["quote_signal"], s=8, alpha=0.35, color=BLUE, linewidths=0)
        clean_axis(axis, label, "quote_signal" if number == 1 else "")
        axis.set_xlabel("Actual rate ($/mile)", color=MUTED)
        axis.set_xlim(1.4, 3.6)
        axis.set_ylim(0.8, 3.6)
    save(figure, "04_quote_signal_scatter.png")


if __name__ == "__main__":
    main()
