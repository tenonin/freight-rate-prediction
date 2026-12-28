"""Candidate models. Each one learns log(rate per mile) and returns dollars."""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import TARGET

EPOCH = pd.Timestamp("2025-01-01")
TIME_FEATURES = ("market", "trend", "quarter_end")


def log_rate(train):
    return np.log(train[TARGET] / train["distance"])


def quarter_end_progress(dates):
    """0 outside Mar/Jun/Sep/Dec; inside them it climbs from about 0 to 1 at the end of the month."""
    return np.where(dates.dt.month % 3 == 0, dates.dt.day / dates.dt.days_in_month, 0.0)


def daily_market(frame):
    return frame.groupby("date")["market_index"].transform("median")


class LoadFeatures:
    """Builds the engineered features used by Ridge Regression, both direct and in epochs."""

    def __init__(self, time=TIME_FEATURES, equipment_quarter=True, region="map", width=2.0):
        self.time, self.equipment_quarter = time, equipment_quarter
        self.region, self.width = region, width

    def learn_cities(self, train):
        places = pd.concat([train[[f"{s}", f"{s}_lat", f"{s}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
                            for s in ("pickup", "delivery")]).drop_duplicates("city").sort_values("city")
        self.cities, self.centers = list(places["city"]), places[["lat", "lon"]].to_numpy()

    def region_features(self, frame, side):
        """How close a city is to each training city, so a new city borrows from its neighbors."""
        points = frame[[f"{side}_lat", f"{side}_lon"]].to_numpy()
        square = ((points[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-square / (2 * self.width**2))

    def features(self, frame):
        log_distance = np.log(frame["distance"]) - 6.8
        quarter = quarter_end_progress(frame["date"])
        flatbed = (frame["equipment"] == "Flatbed").astype(float)
        reefer = (frame["equipment"] == "Reefer").astype(float)
        market = daily_market(frame)
        columns = {f"log_distance^{k}": log_distance**k for k in range(1, 5)}
        columns |= {"flatbed": flatbed, "reefer": reefer, "weight": frame["weight"] / 10_000,
                    "market_vs_day": frame["market_index"] - market}
        if "market" in self.time:
            columns["market_day"] = market
        if "trend" in self.time:
            columns["trend_years"] = (frame["date"] - EPOCH).dt.days / 365
        if "curve" in self.time:
            columns["trend_years^2"] = columns["trend_years"] ** 2
        if "quarter_end" in self.time:
            columns["quarter_end"] = quarter
        if self.equipment_quarter:
            in_quarter_month = (quarter > 0).astype(float)
            columns |= {"flatbed_x_quarter_month": flatbed * in_quarter_month,
                        "reefer_x_quarter_month": reefer * in_quarter_month}
        table = pd.DataFrame(columns)
        if self.region == "map":
            for side in ("pickup", "delivery"):
                near = self.region_features(frame, side)
                names = [f"{side}_near_{i}" for i in range(near.shape[1])]
                table = pd.concat([table, pd.DataFrame(near, index=frame.index, columns=names)], axis=1)
        elif self.region == "names":
            for side in ("pickup", "delivery"):
                names = pd.Categorical(frame[side], categories=self.cities)
                dummies = pd.get_dummies(names, prefix=side, dtype=float).set_index(frame.index)
                table = pd.concat([table, dummies], axis=1)
        return table


class RidgeModel(LoadFeatures):
    """Ridge regression on features that can be read and explained one by one."""

    def __init__(self, alpha=1.0, **options):
        super().__init__(**options)
        self.alpha = alpha

    def fit(self, train):
        self.learn_cities(train)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.model.fit(self.features(train), log_rate(train))
        return self

    def predict_log(self, frame):
        return self.model.predict(self.features(frame))

    def predict(self, frame):
        return np.exp(self.predict_log(frame)) * frame["distance"]


def tree_features(frame, with_time):
    table = frame[["distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].copy()
    table["equipment"] = pd.Categorical(frame["equipment"], ["Dry Van", "Reefer", "Flatbed"])
    if with_time:
        table["market_index"] = frame["market_index"]
        table["day"] = (frame["date"] - EPOCH).dt.days
        table["weekday"] = frame["date"].dt.weekday
        table["quarter_end"] = quarter_end_progress(frame["date"])
    return table


def boosted_trees(**overrides):
    settings = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                    subsample=0.8, subsample_freq=1, random_state=0, verbose=-1, n_jobs=4)
    return lgb.LGBMRegressor(**(settings | overrides))


def ridge(train, test, **options):
    return RidgeModel(**options).fit(train).predict(test)


def lightgbm(train, test, **settings):
    model = boosted_trees(**settings).fit(tree_features(train, True), log_rate(train))
    return np.exp(model.predict(tree_features(test, True))) * test["distance"]


def lightgbm_dollars(train, test):
    return boosted_trees().fit(tree_features(train, True), train[TARGET]).predict(tree_features(test, True))


def daily_series(train, test, method):
    """A classic time series model on its own: one rate per mile per day, the same for every load."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    level = log_rate(train).groupby(train["date"]).mean().asfreq("D").interpolate()
    days = pd.date_range(level.index[-1] + pd.Timedelta(days=1), test["date"].max())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "ets":
            fitted = ExponentialSmoothing(level, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit()
            forecast = fitted.forecast(len(days))
        else:
            # Same outside information as Ridge Regression: market level and quarter end.
            inputs = pd.concat([train, test]).groupby("date")["market_index"].median().asfreq("D").interpolate().to_frame()
            inputs["quarter_end"] = quarter_end_progress(inputs.index.to_series())
            fitted = SARIMAX(level, exog=inputs.loc[level.index], order=(1, 1, 1), seasonal_order=(1, 0, 0, 7)).fit(disp=False)
            forecast = fitted.forecast(len(days), exog=inputs.loc[days])
    return np.exp(test["date"].map(forecast)) * test["distance"]


def arima(train, test):
    return daily_series(train, test, "arima")


def exponential_smoothing(train, test):
    return daily_series(train, test, "ets")
