"""Next-day PM2.5 forecasts using the fitted ridge model and 34 recent-history features."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Load the fitted model once so each forecast only needs to build features.
MODEL = joblib.load(HERE / "model.pkl")
STATIONS = pd.read_csv(HERE / "bihar_stations.csv", dtype={"sensor_id": str}).set_index("sensor_id")


def _geometry(stations):
    """Find neighbouring stations using the assignment's approximate km projection."""
    x = (stations.longitude.to_numpy() - 85.5) * 100.3
    y = (stations.latitude.to_numpy() - 25.7) * 110.6
    distance = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    np.fill_diagonal(distance, np.inf)  # A station is not its own neighbour.
    return {
        "NB10": np.argsort(distance, axis=1)[:, :10],
        "R25": (distance <= 25).astype(float),
        "R50": (distance <= 50).astype(float),
    }


# The station locations stay fixed, so there is no need to find neighbours on every call.
GEOM = _geometry(STATIONS)


def _rmean(neighbours, values):
    """Mean over nearby stations; NaN when there are no neighbours."""
    count = neighbours.sum(axis=1)
    total = neighbours @ values
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def build_features(history, geometry):
    """Build one row per station, in the same feature order used during training."""
    hours, station_count = history.shape
    current = history[-1]
    last24 = history[-24:]
    mean24 = last24.mean(axis=0)
    nearest = geometry["NB10"]

    # G1: hourly readings, from newest to oldest.
    lags = last24[::-1].T

    # G3: nearby-station levels now and over the last day.
    nearest_now = current[nearest].mean(axis=1)
    # Fall back to the ten nearest stations when the 25 km circle is empty.
    within25 = _rmean(geometry["R25"], current)
    within25 = np.where(geometry["R25"].sum(axis=1) > 0, within25, nearest_now)
    neighbourhood = np.column_stack(
        [
            nearest_now,
            mean24[nearest].mean(axis=1),
            within25,
            _rmean(geometry["R50"], current),
            _rmean(geometry["R50"], mean24),
        ]
    )

    # G4: the same five network summaries for every station.
    previous_day = history[max(hours - 25, 0)]
    network = np.tile(
        [
            current.mean(),
            mean24.mean(),
            previous_day.mean(),
            history[-168:].mean(),
            current.std(),
        ],
        (station_count, 1),
    )
    return np.column_stack([lags, neighbourhood, network])


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """Predict PM2.5 at issue_time + 24 h, indexed by station ID."""
    # Eight days cover all the feature windows; ignore anything after the issue time.
    recent = history.loc[:issue_time].iloc[-24 * 8 :].copy()
    recent.columns = recent.columns.astype(str)
    # The model expects the same station order used during training.
    recent = recent.reindex(columns=STATIONS.index)
    # The supplied data have no gaps, but handle missing values if they appear.
    if recent.isna().any().any():
        recent = recent.ffill()
        recent = recent.apply(lambda row: row.fillna(row.mean()), axis=1).fillna(0.0)

    features = build_features(recent.to_numpy(dtype=float), GEOM)
    # Reuse the training means and scales; do not fit anything on the new history.
    scaled = (features - MODEL["mean"]) / MODEL["scale"]
    prediction = np.clip(scaled @ MODEL["coef"] + MODEL["intercept"], 0, None)
    return pd.Series(prediction, index=STATIONS.index, name="pm25_forecast")
