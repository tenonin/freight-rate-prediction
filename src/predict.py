"""Stage 4 - predict the 12,000 validation loads and the 31 December chart rows.

Run from the project root, after src/train.py:  python src/predict.py
"""
import joblib
import pandas as pd

from data import clean, load
from train import MODEL_PATH

DECEMBER_PATH = "data/december_chart_inputs.csv"


def city_coordinates(*frames):
    sides = [frame[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
             for frame in frames for side in ("pickup", "delivery")]
    return pd.concat(sides).drop_duplicates("city").set_index("city")


def complete_december(december, validation, coordinates):
    """The chart file has no coordinates or market_index, so take both from the provided inputs."""
    rows = december.copy()
    for side in ("pickup", "delivery"):
        rows[f"{side}_lat"] = rows[side].map(coordinates["lat"])
        rows[f"{side}_lon"] = rows[side].map(coordinates["lon"])
    rows["market_index"] = rows["date"].map(validation.groupby("date")["market_index"].median())
    return rows


def main():
    saved = joblib.load(MODEL_PATH)
    model, weight_fill = saved["model"], saved["weight_fill"]

    raw = load("data/validation.csv")
    predicted = model.predict(clean(raw, weight_fill)).round(2)
    template = pd.read_csv("data/validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(pd.Series(predicted.to_numpy(), index=raw["load_id"]))
    template.to_csv("validation_predictions.csv", index=False)
    print(f"Saved {len(template):,} predictions to validation_predictions.csv")

    december = load(DECEMBER_PATH)
    coordinates = city_coordinates(load("data/train_test.csv"), raw)
    rows = complete_december(december, raw, coordinates)
    december["predicted_rate"] = model.predict(clean(rows, weight_fill)).round(2)
    december.to_csv(DECEMBER_PATH, index=False, date_format="%Y-%m-%d")
    print(f"Filled {len(december)} December rows in {DECEMBER_PATH}")


if __name__ == "__main__":
    main()
