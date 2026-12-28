"""Train the three comparison models of the simulator on all ten months and save them.

Run from the project root, after src/train.py:  python app/prepare.py
"""
import sys

sys.path.insert(0, "src")

import joblib
import numpy as np
import pandas as pd

from data import clean, is_corrupted, load, typical_rate_per_mile
from models import boosted_trees, daily_series, log_rate, tree_features

OUTPUT = "models/simulator.joblib"


def main():
    raw, future = load("data/train_test.csv"), load("data/validation.csv")
    weight_fill = raw["weight"].abs().median()
    train = clean(raw, weight_fill)
    train = train[~is_corrupted(train, typical_rate_per_mile(train))]

    # Same settings as the best LightGBM in Stage 3.
    trees = boosted_trees(learning_rate=0.02, n_estimators=1500).fit(tree_features(train, True), log_rate(train))

    # One mile on every day, so the "price" is the forecast rate per mile.
    days = clean(future, weight_fill).groupby("date", as_index=False)["market_index"].median().assign(distance=1.0)
    daily = pd.DataFrame({name: daily_series(train, days, method).to_numpy() for name, method in
                          (("arima", "arima"), ("smoothing", "ets"))}, index=days["date"])

    loads = pd.concat([raw, future])
    lanes = loads.groupby(["pickup", "delivery"])["distance"].agg(["median", "size"])
    places = pd.concat([loads[[s, f"{s}_lat", f"{s}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
                        for s in ("pickup", "delivery")]).drop_duplicates("city").set_index("city").sort_index()
    known = set(raw["pickup"]) | set(raw["delivery"])
    joblib.dump({
        "trees": trees, "daily": daily, "market": days.set_index("date")["market_index"],
        "lanes": lanes, "places": places.assign(new=~places.index.isin(known)),
        "road_factor": float((loads["distance"] / straight_miles(loads)).median()),
    }, OUTPUT)
    print(f"Saved {OUTPUT}: {len(places)} cities, {len(lanes):,} lanes, {len(daily)} days")


def straight_miles(frame):
    lat1, lat2 = np.radians(frame["pickup_lat"]), np.radians(frame["delivery_lat"])
    half = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * \
        np.sin(np.radians(frame["delivery_lon"] - frame["pickup_lon"]) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(half))


if __name__ == "__main__":
    main()
