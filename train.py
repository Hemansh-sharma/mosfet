"""Train and evaluate the synthetic MOSFET regression surrogate."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from config import (
    DATASET_COLUMNS,
    DATASET_PATH,
    DEFAULT_TEST_SIZE,
    FEATURE_COLUMNS,
    LOG_EPSILON_A,
    METRICS_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    SEED,
)


def validate_dataset(frame: pd.DataFrame) -> None:
    """Validate training schema, numeric values, and group identifiers."""
    if list(frame.columns) != DATASET_COLUMNS:
        raise ValueError(f"Dataset columns must be exactly {DATASET_COLUMNS}")
    if frame.empty or frame["design_id"].isna().any():
        raise ValueError("Dataset must contain rows with design IDs")
    numeric = frame[[*FEATURE_COLUMNS, "id_a"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Dataset contains non-finite numeric values")
    if (frame["id_a"] < 0).any():
        raise ValueError("Dataset drain current must be non-negative")
    if frame["design_id"].nunique() < 2:
        raise ValueError("At least two unique designs are required for grouped evaluation")


def split_by_design(
    frame: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows while keeping every bias point for a design in one partition."""
    validate_dataset(frame)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_indices, test_indices = next(
        splitter.split(frame, groups=frame["design_id"])
    )
    train_frame = frame.iloc[train_indices].copy()
    test_frame = frame.iloc[test_indices].copy()
    if set(train_frame["design_id"]) & set(test_frame["design_id"]):
        raise RuntimeError("Grouped split unexpectedly put a design in both partitions")
    return train_frame, test_frame


def fit_surrogate(
    frame: pd.DataFrame,
    seed: int = SEED,
    test_size: float = DEFAULT_TEST_SIZE,
) -> tuple[dict[str, Any], dict[str, float], dict[str, list[str]]]:
    """Fit the log-current model and return its artifact, metrics, and split."""
    train_frame, test_frame = split_by_design(frame, test_size=test_size, seed=seed)
    model = ExtraTreesRegressor(
        n_estimators=160,
        min_samples_leaf=2,
        max_features=1.0,
        n_jobs=-1,
        random_state=seed,
    )
    y_train = np.log10(np.abs(train_frame["id_a"].to_numpy()) + LOG_EPSILON_A)
    model.fit(train_frame[FEATURE_COLUMNS], y_train)

    predicted_log = model.predict(test_frame[FEATURE_COLUMNS])
    predicted_current = np.maximum(10**predicted_log - LOG_EPSILON_A, 0.0)
    actual_current = test_frame["id_a"].to_numpy(dtype=float)
    actual_log = np.log10(np.abs(actual_current) + LOG_EPSILON_A)
    metrics = {
        "mae_a": float(mean_absolute_error(actual_current, predicted_current)),
        "rmse_a": float(np.sqrt(mean_squared_error(actual_current, predicted_current))),
        "r2": float(r2_score(actual_current, predicted_current)),
        "log10_current_mae_decades": float(mean_absolute_error(actual_log, predicted_log)),
    }
    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "target_transform": "log10(abs(id_a) + epsilon)",
        "log_epsilon_a": LOG_EPSILON_A,
        "inverse_transform": "max(10**prediction - epsilon, 0)",
    }
    split = {
        "train_design_ids": sorted(train_frame["design_id"].unique().tolist()),
        "test_design_ids": sorted(test_frame["design_id"].unique().tolist()),
    }
    return artifact, metrics, split


def train_and_save(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, float]:
    """Train, evaluate, and save the complete model and evaluation metadata."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}; run `python generate_data.py` first"
        )
    frame = pd.read_csv(dataset_path)
    validate_dataset(frame)
    artifact, metrics, split = fit_surrogate(frame)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    metadata = {
        "model": "ExtraTreesRegressor",
        "hyperparameters": {
            "n_estimators": 160,
            "min_samples_leaf": 2,
            "random_state": SEED,
        },
        "features": FEATURE_COLUMNS,
        "target_transform": artifact["target_transform"],
        "log_epsilon_a": LOG_EPSILON_A,
        "split_method": "GroupShuffleSplit grouped on design_id",
        "test_size": DEFAULT_TEST_SIZE,
        "split_design_ids": split,
        "near_zero_current_handling": (
            f"Log metrics use log10(abs(Id) + {LOG_EPSILON_A:g} A); this epsilon "
            "sets the floor for zero and near-zero current observations."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    metrics = train_and_save()
    print("Held-out-design metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.6g}")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
