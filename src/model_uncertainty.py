"""Stage 3 - is the gap between the best models real? Resamples whole weeks of test loads.

Run from the project root:  python src/model_uncertainty.py
"""
from functools import partial

import numpy as np
import pandas as pd

from data import TARGET, load
from models import arima, exponential_smoothing, lightgbm, ridge
from validation import FOLDS, split

MODELS = {"ridge": ridge, "lightgbm": partial(lightgbm, learning_rate=0.02, n_estimators=1500), "arima": arima, "smoothing": exponential_smoothing}


def main():
    raw = load("data/train_test.csv")
    parts = []
    for start, end in FOLDS:
        train, test = split(raw, start, end)
        inputs = test.drop(columns=[TARGET, "corrupted"])
        error = pd.DataFrame({name: (model(train, inputs) - test[TARGET]).abs() for name, model in MODELS.items()})
        parts.append(error[~test["corrupted"]].assign(date=test["date"]))
    errors = pd.concat(parts)
    print(errors.groupby(errors["date"].dt.month)[list(MODELS)].mean().round(2).to_string())
    weekly = errors.groupby(pd.Grouper(key="date", freq="W")).agg(["sum", "count"])
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(weekly), (5000, len(weekly)))
    for one, two in ((name, "ridge") for name in MODELS if name != "ridge"):
        gap = (weekly[one]["sum"] - weekly[two]["sum"]).to_numpy()[draws].sum(axis=1)
        gap = gap / weekly[one]["count"].to_numpy()[draws].sum(axis=1)
        low, high = np.percentile(gap, [2.5, 97.5])
        print(f"MAE({one}) - MAE({two}): {gap.mean():+.2f} dollars, 95% interval {low:+.2f} to {high:+.2f}")


if __name__ == "__main__":
    main()
