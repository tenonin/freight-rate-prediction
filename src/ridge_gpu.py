"""Ridge Regression trained in epochs on the GPU.

Same model as Stage 3: a linear function of the same features, with the same L2 penalty.
scikit-learn solves it in one calculation; here the weights are learned step by step.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable GPU results

import numpy as np
import pandas as pd

from models import LoadFeatures, log_rate

CONFIG = {
    "epochs": 1000,
    "batch_size": 1024,
    "learning_rate": 0.01,  # falls to zero along a cosine curve
    "alpha": 1.0,           # strength of the L2 penalty
    "optimizer": "Adam",
    "seed": 42,
}


class RidgeGPU(LoadFeatures):
    def __init__(self, device=None, **config):
        import torch  # loaded only for training: it is slow to start and predictions do not need it

        super().__init__()
        self.config = CONFIG | config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, train):
        import torch

        c = self.config
        torch.manual_seed(c["seed"])
        torch.use_deterministic_algorithms(True)
        self.learn_cities(train)
        table, target = self.features(train), log_rate(train)
        self.columns = list(table.columns)
        self.mean, self.scale = table.mean().to_numpy(), table.std(ddof=0).to_numpy()
        self.target_mean, self.target_scale = target.mean(), target.std(ddof=0)
        x = torch.as_tensor((table.to_numpy() - self.mean) / self.scale, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(((target - self.target_mean) / self.target_scale).to_numpy(),
                            dtype=torch.float32, device=self.device)

        weights = torch.zeros(x.shape[1], device=self.device, requires_grad=True)
        bias = torch.zeros((), device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam([weights, bias], lr=c["learning_rate"])
        steps = int(np.ceil(len(x) / c["batch_size"]))
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, c["epochs"] * steps)

        self.history = []
        for epoch in range(1, c["epochs"] + 1):
            rate = schedule.get_last_lr()[0]
            for rows in torch.randperm(len(x), device=self.device).split(c["batch_size"]):
                optimizer.zero_grad()
                error = x[rows] @ weights + bias - y[rows]
                # Ridge objective: squared error plus alpha times the squared weights.
                loss = (error**2).mean() + c["alpha"] / len(x) * (weights**2).sum()
                loss.backward()
                optimizer.step()
                schedule.step()
            with torch.no_grad():
                error = x @ weights + bias - y
                loss = (error**2).mean() + c["alpha"] / len(x) * (weights**2).sum()
                percent = (torch.expm1((error * self.target_scale).abs())).mean() * 100
            self.history.append({"epoch": epoch, "learning_rate": rate, "ridge_loss": loss.item(),
                                 "train_error_percent": percent.item()})
        self.weights, self.bias = weights.detach().cpu().numpy(), bias.item()
        return self

    def predict(self, frame):
        x = (self.features(frame).to_numpy() - self.mean) / self.scale
        log_prediction = (x @ self.weights + self.bias) * self.target_scale + self.target_mean
        return pd.Series(np.exp(log_prediction), index=frame.index) * frame["distance"]


def ridge_gpu(train, test, **config):
    return RidgeGPU(**config).fit(train).predict(test)
