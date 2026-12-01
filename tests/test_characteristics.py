import numpy as np
import pandas as pd
import pytest

from characteristics import extract_characteristics


def test_extracts_characteristics_from_known_transfer_curve():
    vgs = np.arange(0.0, 1.01, 0.1)
    curve = pd.DataFrame({
        "vgs_v": vgs,
        "id_a": np.logspace(-12, -2, len(vgs)),
    })
    result = extract_characteristics(curve, channel_length_nm=100, channel_width_um=0.01)
    assert result["ss_mv_per_dec"] == pytest.approx(100.0)
    assert result["vth_v"] == pytest.approx(0.4)
    assert result["gm_a_per_v"] is not None
    assert result["ioff_a"] == pytest.approx(1e-12)
    assert result["ion_a"] == pytest.approx(1e-2)


def test_characteristics_report_unavailable_when_sweep_is_insufficient():
    curve = pd.DataFrame({"vgs_v": [0.2, 0.3], "id_a": [0.0, 1e-12]})
    result = extract_characteristics(curve, channel_length_nm=100, channel_width_um=1)
    assert result["vth_v"] is None
    assert result["ss_mv_per_dec"] is None
    assert result["gm_a_per_v"] is None
