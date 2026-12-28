"""Stage 2 - simple baselines, plus an experiment on random vs time-based splits.

Run from the project root:  python src/baselines.py
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from data import TARGET, clean, is_corrupted, load, lookup_typical, typical_rate_per_mile
from validation import FOLDS, evaluate, metrics, summarize


def flat_rate(train, test):
    return test["distance"] * (train[TARGET] / train["distance"]).median()


def rate_table(train, test):
    return test["distance"] * lookup_typical(test, typical_rate_per_mile(train))


def fit_and_score(train, test, features):
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, random_state=0, verbose=-1, n_jobs=4)
    model.fit(train[features], np.log(train[TARGET] / train["distance"]))
    return pd.Series(np.exp(model.predict(test[features])) * test["distance"], index=test.index)


def split_experiment(raw):
    """Is quote_signal worth using? Is a random split honest? Same model everywhere."""
    data = clean(raw, raw["weight"].abs().median())
    data["quote_signal"] = raw["quote_signal"]
    data["month"], data["weekday"] = data["date"].dt.month, data["date"].dt.weekday
    data["equipment"] = data["equipment"].astype("category")
    # One flag for the whole file is fine here: it only removes rows for a side-by-side comparison.
    data = data[~is_corrupted(data, typical_rate_per_mile(data))]
    base = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "equipment",
            "weight", "market_index", "weekday"]
    variants = {"no signal": base, "no signal + month": base + ["month"],
                "signal": base + ["quote_signal"], "signal + month": base + ["month", "quote_signal"]}
    random_test = np.zeros(len(data), dtype=bool)
    random_test[np.random.default_rng(0).choice(len(data), len(data) // 5, replace=False)] = True

    table = {}
    for name, features in variants.items():
        test = data[random_test]
        predicted = fit_and_score(data[~random_test], test, features)
        table[name] = {"random split": metrics(test[TARGET], predicted)["MAE"]}
        for start, end in FOLDS:
            test = data[(data["date"] >= start) & (data["date"] < end)]
            predicted = fit_and_score(data[data["date"] < start], test, features)
            error = (predicted - test[TARGET]).abs()
            table[name].update({f"{pd.Timestamp(2025, m, 1):%b}": e for m, e in error.groupby(test["month"]).mean().items()})
    result = pd.DataFrame(table).T
    result["future avg"] = result.drop(columns="random split").mean(axis=1)
    return result.round(1)


def main():
    raw = load("data/train_test.csv")
    for name, model in (("flat rate per mile", flat_rate), ("rate table", rate_table)):
        scores = evaluate(raw, model)
        print(f"\n== {name}: future months ==\n{scores.round(2).to_string(index=False)}\n{summarize(scores).to_string()}")
        hidden = pd.concat([evaluate(raw, model, hide_cities=True, seed=seed) for seed in range(5)])
        print(f"-- {name}: future months + 8 hidden cities (5 draws) --\n{summarize(hidden).to_string()}")
    experiment = split_experiment(raw)
    experiment.to_csv("reports/split_experiment.csv", index_label="features")
    print(f"\n== quote_signal and split experiment (MAE in dollars, clean rows) ==\n{experiment.to_string()}")


if __name__ == "__main__":
    main()
