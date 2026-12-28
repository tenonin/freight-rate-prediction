"""Stage 3 - compare single models with the same yardstick.

Run from the project root:  python src/compare_models.py
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd

from baselines import rate_table
from data import load
from models import arima, exponential_smoothing, lightgbm, lightgbm_dollars, ridge
from validation import evaluate

CANDIDATES = {
    "rate table (baseline)": rate_table,
    "Ridge Regression": ridge,
    "LightGBM": lightgbm,
    "LightGBM, smaller trees": partial(lightgbm, num_leaves=15, min_child_samples=100, n_estimators=800),
    "LightGBM, slower and longer": partial(lightgbm, learning_rate=0.02, n_estimators=1500),
    "LightGBM, dollars": lightgbm_dollars,
    "ARIMA": arima,
    "exponential smoothing": exponential_smoothing,
}
ABLATIONS = {
    "Ridge, curved trend": partial(ridge, time=("market", "trend", "curve", "quarter_end")),
    "Ridge, no trend": partial(ridge, time=("market", "quarter_end")),
    "Ridge, no quarter end": partial(ridge, time=("market", "trend"), equipment_quarter=False),
    "Ridge, no equipment x quarter": partial(ridge, equipment_quarter=False),
    "Ridge, no market_index level": partial(ridge, time=("trend", "quarter_end")),
    "Ridge, no region": partial(ridge, region=None),
    "Ridge, city names": partial(ridge, region="names"),
}
HIDDEN_SEEDS = range(3)


def score(item):
    name, model = item
    raw = load("data/train_test.csv")
    future = evaluate(raw, model)
    hidden = pd.concat([evaluate(raw, model, hide_cities=True, seed=s) for s in HIDDEN_SEEDS])
    clean, every = (future[future["test_rows"] == kind] for kind in ("clean", "all"))
    return {"model": name, **dict(zip(clean["fold"], clean["MAE"])), "MAE": clean["MAE"].mean(),
            "RMSE": clean["RMSE"].mean(), "MAPE%": clean["MAPE%"].mean(), "bias%": clean["bias%"].mean(),
            "MAE all rows": every["MAE"].mean(), "RMSE all rows": every["RMSE"].mean(),
            "MAE new cities": hidden.loc[hidden["test_rows"] == "clean", "MAE"].mean()}


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = pd.DataFrame(pool.map(score, (CANDIDATES | ABLATIONS).items())).set_index("model")
    results.round(3).to_csv("reports/model_comparison.csv")
    for title, group in (("Candidates", CANDIDATES), ("What each part of Ridge Regression adds", ABLATIONS)):
        print(f"\n== {title} ==\n{results.loc[list(group)].sort_values('MAE').round(2).to_string()}")


if __name__ == "__main__":
    main()
