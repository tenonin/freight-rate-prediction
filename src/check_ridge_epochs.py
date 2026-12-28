"""Stage 4 - does Ridge trained in 1,000 epochs match the Stage 3 result? Same folds.

Run from the project root:  python src/check_ridge_epochs.py
"""
from data import load
from models import ridge
from ridge_gpu import ridge_gpu
from validation import evaluate

if __name__ == "__main__":
    raw = load("data/train_test.csv")
    for name, model in (("direct solution (Stage 3)", ridge), ("1,000 epochs on the GPU", ridge_gpu)):
        scores = evaluate(raw, model)
        clean = scores[scores["test_rows"] == "clean"]
        print(f"\n{name}\n{clean.round(2).to_string(index=False)}\naverage MAE: {clean['MAE'].mean():.2f}", flush=True)
