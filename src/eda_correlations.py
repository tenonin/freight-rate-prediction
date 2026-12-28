"""Stage 1 extra - one correlation matrix per month, to see which relationships are stable.

Run from the project root:  python src/eda_correlations.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from data import TARGET, clean, is_corrupted, load, typical_rate_per_mile

FIGURES = Path("reports/figures")
MONTHLY = FIGURES / "correlation_by_month"
INK, MUTED = "#191919", "#666666"
# Red = negative, gray = none, blue = positive.
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#c93a3b", "#efefef", "#2370cd"])


def prepare(raw):
    data = clean(raw, raw["weight"].abs().median())
    data = data[~is_corrupted(data, typical_rate_per_mile(data))]
    table = pd.DataFrame({
        "posted_rate": data[TARGET],
        "rate_per_mile": data[TARGET] / data["distance"],
        "distance": data["distance"],
        "weight": data["weight"],
        "market_index": data["market_index"],
        "quote_signal": raw.loc[data.index, "quote_signal"],
        "is_reefer": (data["equipment"] == "Reefer").astype(int),
        "is_flatbed": (data["equipment"] == "Flatbed").astype(int),
        "pickup_lat": data["pickup_lat"],
        "pickup_lon": data["pickup_lon"],
        "delivery_lat": data["delivery_lat"],
        "delivery_lon": data["delivery_lon"],
    })
    return table, data["date"].dt.month


def heatmap(axis, values, title, size):
    axis.imshow(values, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    for i, j in np.ndindex(values.shape):
        value = values.iat[i, j]
        if np.isfinite(value):
            text = f"{value:.2f}".replace("-0.00", "0.00")
            axis.text(j, i, text, ha="center", va="center", fontsize=size,
                      color="white" if abs(value) > 0.6 else INK)
    axis.set_xticks(range(values.shape[1]), values.columns, rotation=45, ha="right", rotation_mode="anchor")
    axis.set_yticks(range(values.shape[0]), values.index)
    axis.tick_params(length=0, labelsize=size + 1, colors=MUTED)
    axis.spines[:].set_visible(False)
    axis.set_title(title, loc="left", fontsize=size + 5, fontweight="bold", color=INK, pad=10)


def lower_triangle(matrix):
    """Hide the diagonal and the repeated upper half."""
    keep = np.tril(np.ones(matrix.shape, dtype=bool), k=-1)
    return matrix.where(keep).iloc[1:, :-1]


def main():
    MONTHLY.mkdir(parents=True, exist_ok=True)
    table, month = prepare(load("data/train_test.csv"))
    matrices = {m: table[month == m].corr(method="spearman") for m in sorted(month.unique())}
    names = {m: f"{pd.Timestamp(2025, m, 1):%B}" for m in matrices}

    overview, axes = plt.subplots(5, 2, figsize=(17, 38))
    for axis, (m, matrix) in zip(axes.flat, matrices.items()):
        heatmap(axis, lower_triangle(matrix), names[m], 8)
        figure, single = plt.subplots(figsize=(9.5, 7.5))
        heatmap(single, lower_triangle(matrix), f"{names[m]} 2025: Spearman correlation", 9)
        figure.tight_layout()
        figure.savefig(MONTHLY / f"{m:02d}_{names[m].lower()}.png", dpi=150)
        plt.close(figure)
    overview.tight_layout()
    overview.savefig(FIGURES / "05_correlation_all_months.png", dpi=110)
    plt.close(overview)

    pd.concat(matrices, names=["month", "feature"]).round(6).to_csv("reports/correlation_by_month.csv")

    summary = pd.DataFrame({names[m][:3]: x["rate_per_mile"] for m, x in matrices.items()})
    summary = summary.drop(index=["rate_per_mile", "posted_rate"])
    figure, axis = plt.subplots(figsize=(10, 5.2))
    heatmap(axis, summary, "Correlation of each feature with the rate per mile, by month", 9)
    axis.set_xticks(range(summary.shape[1]), summary.columns, rotation=0, ha="center")
    figure.tight_layout()
    figure.savefig(FIGURES / "06_feature_stability.png", dpi=180)
    plt.close(figure)

    print("== Correlation with rate per mile ==")
    print(summary.round(2).to_string())
    stack = np.stack([x.to_numpy() for x in matrices.values()])
    spread = pd.DataFrame(stack.max(axis=0) - stack.min(axis=0), index=table.columns, columns=table.columns)
    pairs = lower_triangle(spread).stack().sort_values(ascending=False)
    print("\n== Pairs that change the most between months (max - min) ==")
    print(pairs.head(12).round(2).to_string())
    print("\n== Strongest average correlations between features ==")
    average = lower_triangle(pd.DataFrame(stack.mean(axis=0), index=table.columns, columns=table.columns)).stack()
    print(average[average.abs().sort_values(ascending=False).index].head(12).round(2).to_string())


if __name__ == "__main__":
    main()
