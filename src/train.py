"""Stage 4 - train the final Ridge Regression for 1,000 epochs on the GPU, on all ten labeled months.

Run from the project root:  python src/train.py
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from data import clean, is_corrupted, load, typical_rate_per_mile
from ridge_gpu import RidgeGPU

MODEL_PATH = Path("models/ridge.joblib")
LOGS = Path("reports/training_logs")


def plot_curve(history):
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(history["epoch"], history["train_error_percent"], color="#257de0", linewidth=2)
    axis.set_yscale("log")
    axis.set_yticks([1.5, 1.75, 2, 2.5, 3], ["1.5%", "1.75%", "2%", "2.5%", "3%"])
    axis.minorticks_off()
    axis.set_title("Ridge Regression: average training error by epoch", loc="left", fontweight="bold", color="#191919")
    axis.set_xlabel("Epoch", color="#666666")
    axis.set_ylabel("Error (log scale)", color="#666666")
    axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(colors="#666666", length=0)
    figure.tight_layout()
    figure.savefig("reports/figures/07_training_curve.png", dpi=180)
    plt.close(figure)


def main():
    raw = load("data/train_test.csv")
    weight_fill = raw["weight"].abs().median()
    train = clean(raw, weight_fill)
    train = train[~is_corrupted(train, typical_rate_per_mile(train))]
    began = time.perf_counter()
    model = RidgeGPU().fit(train)
    seconds = time.perf_counter() - began

    history = pd.DataFrame(model.history)
    for row in history[history["epoch"].isin([1, 2, 5, 10, 50, 100, 200, 400, 600, 800, 1000])].itertuples():
        print(f"epoch {row.epoch:4d}/{len(history)}  loss {row.ridge_loss:.5f}  "
              f"error {row.train_error_percent:.3f}%  learning rate {row.learning_rate:.5f}")
    summary = {
        "model": "Ridge Regression", **model.config,
        "learning_rate_schedule": "cosine, down to 0", "region_width_degrees": model.width,
        "loss": "mean squared error + L2 penalty", "target": "log of rate per mile",
        "device": torch.cuda.get_device_name(0) if model.device == "cuda" else "cpu",
        "features": len(model.columns), "training_loads": len(train),
        "corrupted_prices_removed": len(raw) - len(train),
        "final_ridge_loss": history["ridge_loss"].iloc[-1],
        "final_train_error_percent": history["train_error_percent"].iloc[-1],
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    history.to_csv(LOGS / "ridge_epochs.csv", index=False)
    (LOGS / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_curve(history)
    joblib.dump({"model": model, "weight_fill": weight_fill}, MODEL_PATH)
    print(json.dumps(summary, indent=2), f"\ntrained in {seconds:.0f} seconds")


if __name__ == "__main__":
    main()
