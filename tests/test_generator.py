import numpy as np
import pandas as pd
import pytest

from config import DATASET_COLUMNS, DEVICE_COLUMNS, PARAMETER_RANGES
from generate_data import generate_dataset, mosfet_current


def test_generator_is_reproducible_and_has_expected_schema():
    first = generate_dataset(seed=17, n_designs=4, vgs_values=[0.0, 0.4, 0.8], vds_values=[0.1, 0.8])
    second = generate_dataset(seed=17, n_designs=4, vgs_values=[0.0, 0.4, 0.8], vds_values=[0.1, 0.8])
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == DATASET_COLUMNS
    assert first["design_id"].nunique() == 4
    assert first.groupby("design_id").size().eq(18).all()


def test_generated_values_are_finite_and_in_range():
    frame = generate_dataset(seed=9, n_designs=3, vgs_values=[0.0, 0.6, 1.2], vds_values=[0.05, 1.0])
    assert np.isfinite(frame.select_dtypes(include="number").to_numpy()).all()
    assert (frame[DEVICE_COLUMNS] > 0).all().all()
    for name, (low, high) in PARAMETER_RANGES.items():
        assert frame[name].between(low, high).all()
    assert (frame["id_a"] >= 0).all()
    assert frame.groupby("design_id")[DEVICE_COLUMNS].nunique().le(1).all().all()


def test_invalid_generator_input_is_rejected():
    with pytest.raises(ValueError, match="channel_length_nm"):
        mosfet_current(-10, 1, 2, 1e17, 0.5, 0.5, 300)
