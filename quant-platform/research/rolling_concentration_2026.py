"""Extend R28's original three-calendar-year stock-ranking rule to 2026."""
import argparse
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

from research import adaptive_window_research as rolling
from research import trial16_2026
from research.common import read_json, write_json
from research.factor_census import cache_data, labels
from research.nonlinear_factor_research import MODEL, daily_sample_weights
from research.regularized_factor_research import OUT as LINEAR, purge_cutoff


OUT = Path("reports/iter-v2/two-strategies-2026-20261124/concentration-model")
HISTORY = rolling.OUT / "rolling"
ABSENT = np.iinfo(np.int16).max
HORIZON = 20
TRAINING_YEARS = 3


def forecast(model, features, eligible):
    ranks = np.full(len(eligible), ABSENT, dtype=np.int16)
    orders = np.full(60, -1, dtype=np.int16)
    ids = np.flatnonzero(eligible)
    if len(ids):
        values = model.predict(features[ids])
        sorted_ids = ids[np.argsort(-values, kind="stable")]
        ranks[sorted_ids] = np.arange(1, len(sorted_ids) + 1)
        orders[:min(len(sorted_ids), len(orders))] = sorted_ids[:len(orders)]
    return ranks, orders


def fit():
    rule = read_json(HISTORY / "prepared.json")
    assert rule["training_years"] == TRAINING_YEARS
    assert rule["horizon"] == HORIZON and not rule["open_exit"]
    assert rule["hyperparameters"] == MODEL

    meta, daily = cache_data()
    dates = np.asarray(meta["calendar"][meta["start"]:])
    cube = np.load(LINEAR / "cache/rank-features.npy", mmap_mode="r")
    eligible = np.load(LINEAR / "cache/valid.npy", mmap_mode="r")
    assert cube.shape[:2] == eligible.shape and len(cube) == len(dates)

    saved_model = HISTORY / "cache/model-2025.joblib"
    saved_ranks = np.load(HISTORY / "cache/prediction-ranks.npy", mmap_mode="r")
    saved_orders = np.load(HISTORY / "cache/orders.npy", mmap_mode="r")
    old_model = joblib.load(saved_model)
    january = int(np.searchsorted(dates, "2025-01-01"))
    checkpoints = [january, (january + len(dates) - 1) // 2, len(dates) - 1]
    for row in checkpoints:
        r, o = forecast(old_model, cube[row], eligible[row])
        np.testing.assert_array_equal(r, saved_ranks[row])
        np.testing.assert_array_equal(o, saved_orders[row])

    begin = int(np.searchsorted(dates, "2023-01-01"))
    year_end = int(np.searchsorted(dates, "2026-01-01"))
    stop = purge_cutoff(year_end, HORIZON)
    full_labels = labels(meta, daily, HORIZON)
    targets = np.full(eligible[begin:stop].shape, np.nan, dtype=np.float32)
    counts = np.zeros(stop - begin, dtype=int)
    for row in range(begin, stop):
        selection = np.flatnonzero(eligible[row] & np.isfinite(full_labels[row]))
        counts[row-begin] = len(selection)
        if len(selection):
            targets[row-begin, selection] = (rankdata(full_labels[row, selection]) - .5) / len(selection) - .5

    mask = np.isfinite(targets)
    last_signal = begin + np.flatnonzero(counts)[-1]
    last_exit = last_signal + HORIZON + 1
    assert last_exit < year_end
    model = HistGradientBoostingRegressor(**MODEL)
    model.fit(cube[begin:stop][mask], targets[mask], sample_weight=daily_sample_weights(counts))
    model_path = OUT / "model-2026.joblib"
    joblib.dump(model, model_path)
    fits = pd.read_csv(HISTORY / "fit-calendar.csv")
    fit_2025 = fits.loc[fits.year.eq(2025)].iloc[0]
    assert fit_2025.first_training_signal == "2022-01-04" and fit_2025.last_training_exit == "2024-12-31"
    write_json(OUT / "training.json", {
        "start": str(dates[begin]),
        "last_signal": str(dates[last_signal]),
        "last_exit": str(dates[last_exit]),
        "trading_days": int(np.count_nonzero(counts)),
        "training_rows": int(mask.sum()),
        "training_years": TRAINING_YEARS,
        "label_horizon": HORIZON,
        "label_exit": "close",
        "new_year_targets_in_training": 0,
        "hyperparameters": MODEL,
        "original_model_replay_dates": [str(dates[t]) for t in checkpoints],
        "all_original_ranks_and_first_60_orders_match": True,
        "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "model_2025_sha256": sha256(saved_model.read_bytes()).hexdigest(),
    })
    print("2026 rolling fit", str(dates[begin]), str(dates[last_signal]), str(dates[last_exit]),
          int(np.count_nonzero(counts)), int(mask.sum()), flush=True)


def predict(price_features):
    source = read_json(price_features / "daily-ready.json")
    base = read_json(trial16_2026.OUT / "daily-ready.json")
    feature_dates = np.asarray(source["dates"])
    assert len(feature_dates) and pd.DatetimeIndex(feature_dates).is_monotonic_increasing
    model_path = OUT / "model-2026.joblib"
    training = read_json(OUT / "training.json")
    assert str(training["last_exit"]) < feature_dates[0]
    model = joblib.load(model_path)
    cube = np.load(price_features / "cache/features.npy", mmap_mode="r")
    eligible = np.load(price_features / "cache/valid.npy", mmap_mode="r")
    assert cube.shape[:2] == eligible.shape and len(eligible) == len(feature_dates)

    common = min(len(feature_dates), len(base["dates"]))
    np.testing.assert_array_equal(feature_dates[:common], base["dates"][:common])
    old_cube = np.load(trial16_2026.OUT / "cache/features.npy", mmap_mode="r")
    old_eligible = np.load(trial16_2026.OUT / "cache/valid.npy", mmap_mode="r")
    for t in range(common):
        np.testing.assert_array_equal(cube[t], old_cube[t])
        np.testing.assert_array_equal(eligible[t], old_eligible[t])

    ranks = np.full(eligible.shape, ABSENT, dtype=np.int16)
    orders = np.full((len(eligible), 60), -1, dtype=np.int16)
    for t, on_day in enumerate(eligible):
        ranks[t], orders[t] = forecast(model, cube[t], on_day)

    cutoff = OUT / str(feature_dates[-1])
    cutoff.mkdir(exist_ok=True)
    np.save(cutoff / "dates.npy", feature_dates)
    np.save(cutoff / "ranks-2026.npy", ranks)
    np.save(cutoff / "orders-2026.npy", orders)
    write_json(cutoff / "prediction.json", {
        "start": str(feature_dates[0]),
        "end": str(feature_dates[-1]),
        "days": len(feature_dates),
        "features_path": str(price_features),
        "source_version": source["source_version"],
        "model_sha256": training["model_sha256"],
        "common_feature_rows_reproduced": common,
        "first_valid_stocks": int(eligible[0].sum()),
        "last_valid_stocks": int(eligible[-1].sum()),
    })
    print("2026 rolling forecasts", cutoff, len(feature_dates), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "predict"))
    parser.add_argument("--features-source", type=Path, default=trial16_2026.OUT)
    request = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if request.stage == "fit":
        fit()
    else:
        predict(request.features_source)
