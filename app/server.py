"""Backend of the project website: results, training logs and the price simulator.

Run from the project root:  python app/server.py
"""
import json
import sys
from datetime import date
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from models import tree_features

final = joblib.load(ROOT / "models/ridge.joblib")["model"]
saved = joblib.load(ROOT / "models/simulator.joblib")
places, lanes, market = saved["places"], saved["lanes"], saved["market"]
MIN_MILES = 70  # shortest distance in the data
MODELS = {"ridge": ("Ridge Regression", "Ridge Regression"), "lightgbm": ("LightGBM", "LightGBM, slower and longer"),
          "arima": ("ARIMA", "ARIMA"), "smoothing": ("Exponential smoothing", "exponential smoothing")}

app = FastAPI(title="Freight rate prediction")


def table(name, **options):
    frame = pd.read_csv(ROOT / "reports" / name, **options)
    return json.loads(frame.to_json(orient="records"))


class Load(BaseModel):
    pickup: str
    delivery: str
    equipment: Literal["Dry Van", "Reefer", "Flatbed"]
    weight: float = Field(ge=1000, le=47500)
    date: date


def lane_distance(pickup, delivery):
    if (pickup, delivery) in lanes.index:
        lane = lanes.loc[(pickup, delivery)]
        return float(lane["median"]), f"median of {int(lane['size'])} loads on this lane"
    a, b = places.loc[pickup], places.loc[delivery]
    lat1, lat2 = np.radians(a["lat"]), np.radians(b["lat"])
    half = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(np.radians(b["lon"] - a["lon"]) / 2) ** 2
    miles = 2 * 3958.8 * np.arcsin(np.sqrt(half)) * saved["road_factor"]
    return max(float(miles), MIN_MILES), "estimated from the map, because this lane is not in the data"


@app.get("/api/options")
def options():
    return {"cities": [{"name": name, "new": bool(row["new"])} for name, row in places.iterrows()],
            "equipment": ["Dry Van", "Reefer", "Flatbed"],
            "first_date": f"{market.index.min():%Y-%m-%d}", "last_date": f"{market.index.max():%Y-%m-%d}"}


@app.get("/api/results")
def results():
    correlations = pd.read_csv(ROOT / "reports/correlation_by_month.csv")
    stability = correlations.pivot(index="feature", columns="month", values="rate_per_mile")
    order = [f for f in correlations["feature"].unique() if f not in ("rate_per_mile", "posted_rate")]
    stability = stability.loc[order]
    return {"models": table("model_comparison.csv"), "split": table("split_experiment.csv"),
            "stability": [{"feature": f, "values": v.round(2).tolist()} for f, v in stability.iterrows()]}


@app.get("/api/training")
def training():
    return {"settings": json.loads((ROOT / "reports/training_logs/summary.json").read_text()),
            "epochs": table("training_logs/ridge_epochs.csv"),
            "check": (ROOT / "reports/ridge_epochs_check.txt").read_text()}


@app.post("/api/predict")
def predict(load: Load):
    for city in (load.pickup, load.delivery):
        if city not in places.index:
            raise HTTPException(422, f"Unknown city: {city}")
    if load.pickup == load.delivery:
        raise HTTPException(422, "Pickup and delivery must be different cities.")
    chosen = pd.Timestamp(load.date)
    if chosen not in market.index:
        raise HTTPException(422, "Choose a date from November 1 to December 31, 2025.")

    miles, source = lane_distance(load.pickup, load.delivery)
    a, b = places.loc[load.pickup], places.loc[load.delivery]
    rows = pd.DataFrame({
        "pickup": load.pickup, "delivery": load.delivery, "pickup_lat": a["lat"], "pickup_lon": a["lon"],
        "delivery_lat": b["lat"], "delivery_lon": b["lon"], "distance": miles, "equipment": load.equipment,
        "weight": load.weight, "date": market.index, "market_index": market.to_numpy()})
    prices = pd.DataFrame({
        "ridge": final.predict(rows).to_numpy(),
        "lightgbm": np.exp(saved["trees"].predict(tree_features(rows, True))) * miles,
        "arima": saved["daily"]["arima"].to_numpy() * miles,
        "smoothing": saved["daily"]["smoothing"].to_numpy() * miles}, index=market.index)
    scores = pd.read_csv(ROOT / "reports/model_comparison.csv", index_col="model")["MAE"]
    return {
        "miles": round(miles, 1), "distance_source": source,
        "new_cities": [c for c in (load.pickup, load.delivery) if places.loc[c, "new"]],
        "models": [{"id": key, "name": name, "price": round(prices.loc[chosen, key], 2),
                    "per_mile": round(prices.loc[chosen, key] / miles, 3), "average_error": round(scores[row], 1)}
                   for key, (name, row) in MODELS.items()],
        "daily": [{"date": f"{day:%Y-%m-%d}", **row.round(2).to_dict()} for day, row in prices.iterrows()]}


app.mount("/figures", StaticFiles(directory=ROOT / "reports/figures"), name="figures")
app.mount("/december", StaticFiles(directory=ROOT / "scorer_results"), name="december")
if (ROOT / "app/frontend/dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "app/frontend/dist", html=True), name="site")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8050)
