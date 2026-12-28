"""The yardstick: time-based folds, a hidden-city test and the metrics. Every model uses these."""
import numpy as np
import pandas as pd

from data import TARGET, clean, is_corrupted, typical_rate_per_mile

# Each fold trains on the past and tests on the next two months, like the real task (Nov-Dec).
FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]
N_HIDDEN_CITIES = 8  # the final validation file has 8 cities that never appear in training


def split(raw, start, end, hidden_cities=()):
    """Return a cleaned (train, test) pair. Every statistic comes from the training rows."""
    train = raw[raw["date"] < start]
    test = raw[(raw["date"] >= start) & (raw["date"] < end)]
    if len(hidden_cities):
        train = train[~touches(train, hidden_cities)]
        test = test[touches(test, hidden_cities)]
    weight_fill = train["weight"].abs().median()
    train, test = clean(train, weight_fill), clean(test, weight_fill)
    typical = typical_rate_per_mile(train)
    train = train[~is_corrupted(train, typical)]
    return train, test.assign(corrupted=is_corrupted(test, typical))


def touches(frame, cities):
    return frame["pickup"].isin(cities) | frame["delivery"].isin(cities)


def metrics(actual, predicted):
    error = predicted - actual
    return {
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt((error**2).mean()),
        "MAPE%": (error.abs() / actual).mean() * 100,
        "bias%": error.sum() / actual.sum() * 100,
    }


def evaluate(raw, fit_predict, hide_cities=False, seed=0):
    """Score fit_predict(train, test) on each fold, with and without corrupted test prices."""
    cities = np.array(sorted(set(raw["pickup"]) | set(raw["delivery"])))
    rng = np.random.default_rng(seed)
    rows = []
    for start, end in FOLDS:
        hidden = rng.choice(cities, N_HIDDEN_CITIES, replace=False) if hide_cities else ()
        train, test = split(raw, start, end, hidden)
        # The model never receives the answer or the flag that was derived from it.
        inputs = test.drop(columns=[TARGET, "corrupted"])
        predicted = pd.Series(fit_predict(train, inputs), index=test.index)
        last_month = pd.Timestamp(end) - pd.Timedelta(days=1)
        fold = f"{pd.Timestamp(start):%b}-{last_month:%b}"
        for name, part in (("clean", test[~test["corrupted"]]), ("all", test)):
            rows.append({"fold": fold, "test_rows": name, "n": len(part),
                         **metrics(part[TARGET], predicted[part.index])})
    return pd.DataFrame(rows)


def summarize(scores):
    """Average of the folds, one line per kind of test row."""
    return scores.groupby("test_rows")[["MAE", "RMSE", "MAPE%", "bias%"]].mean().round(2)
