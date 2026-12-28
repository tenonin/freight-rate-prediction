"""Loading and cleaning. The same functions prepare training, validation and December rows."""
import numpy as np
import pandas as pd

TARGET = "posted_rate"
# quote_signal copies the rate in some months and mirrors it in others, so it is never a feature.
DROPPED = ["quote_signal"]
PRICE_LIMITS = (0.5, 2.0)
DISTANCE_EDGES = [0, 100, 150, 200, 300, 400, 600, 800, 1000, 1400, 1800, 2400, np.inf]


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def clean(frame, weight_fill):
    """Fix input columns only. It never looks at the target."""
    out = frame.drop(columns=DROPPED, errors="ignore").copy()
    out["weight"] = out["weight"].abs().fillna(weight_fill)
    daily = out.groupby("date")["market_index"].transform("median")
    out["market_index"] = out["market_index"].fillna(daily)
    return out


def typical_rate_per_mile(train):
    """Median rate per mile by distance band and equipment."""
    rate = train[TARGET] / train["distance"]
    band = pd.cut(train["distance"], DISTANCE_EDGES, labels=False)
    return rate.groupby([band.rename("band"), train["equipment"]], observed=True).median().rename("typical")


def lookup_typical(frame, typical):
    keys = pd.DataFrame({
        "band": pd.cut(frame["distance"], DISTANCE_EDGES, labels=False),
        "equipment": frame["equipment"],
    })
    return keys.join(typical, on=["band", "equipment"])["typical"]


def is_corrupted(frame, typical):
    """True when the recorded price is under half or over twice the typical price."""
    ratio = frame[TARGET] / frame["distance"] / lookup_typical(frame, typical)
    return ~ratio.between(*PRICE_LIMITS)
