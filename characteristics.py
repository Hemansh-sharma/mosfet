"""Extract standard transfer-curve characteristics using explicit conventions."""

import numpy as np
import pandas as pd

from config import (
    IOFF_VGS_V,
    ION_VGS_V,
    SS_CURRENT_FLOOR_A,
    VTH_CURRENT_A_PER_W_OVER_L,
)


def _interpolate_current(curve: pd.DataFrame, vgs_v: float) -> float | None:
    x = curve["vgs_v"].to_numpy(dtype=float)
    y = curve["id_a"].to_numpy(dtype=float)
    if len(x) < 2 or vgs_v < x.min() or vgs_v > x.max():
        return None
    return float(np.interp(vgs_v, x, y))


def extract_characteristics(
    curve: pd.DataFrame,
    channel_length_nm: float,
    channel_width_um: float,
) -> dict[str, float | None]:
    """Extract Vth, peak gm, SS, Ion, and Ioff from one transfer sweep.

    Vth uses a constant current of 100 nA * (W/L), with L and W converted
    to the same units. SS is a least-squares slope of VGS against log10(Id)
    for positive currents from 1 pA through the Vth criterion.
    """
    required = {"vgs_v", "id_a"}
    if not required.issubset(curve.columns):
        raise ValueError(f"Curve must contain columns: {', '.join(sorted(required))}")
    if not np.isfinite(curve[["vgs_v", "id_a"]].to_numpy(dtype=float)).all():
        raise ValueError("Curve must contain only finite values")
    if (curve["id_a"] < 0).any():
        raise ValueError("Curve currents must be non-negative")
    ordered = curve.sort_values("vgs_v").drop_duplicates("vgs_v")
    if len(ordered) < 2:
        raise ValueError("Curve must contain at least two unique VGS points")
    if channel_length_nm <= 0 or channel_width_um <= 0:
        raise ValueError("Channel dimensions must be positive")

    vgs = ordered["vgs_v"].to_numpy(dtype=float)
    current = ordered["id_a"].to_numpy(dtype=float)
    width_over_length = channel_width_um * 1e3 / channel_length_nm
    vth_current_a = VTH_CURRENT_A_PER_W_OVER_L * width_over_length
    crossings = np.flatnonzero((current[:-1] < vth_current_a) & (current[1:] >= vth_current_a))
    vth = None
    if crossings.size:
        index = int(crossings[0])
        vth = float(np.interp(vth_current_a, current[index:index + 2], vgs[index:index + 2]))

    if len(vgs) >= 3:
        gm = float(np.max(np.gradient(current, vgs)))
    else:
        gm = None

    ss_mask = (current >= SS_CURRENT_FLOOR_A) & (current <= vth_current_a)
    ss = None
    if np.count_nonzero(ss_mask) >= 2:
        log_current = np.log10(current[ss_mask])
        slope, _ = np.polyfit(log_current, vgs[ss_mask], 1)
        if np.isfinite(slope) and slope > 0:
            ss = float(slope * 1000.0)

    return {
        "vth_v": vth,
        "gm_a_per_v": gm,
        "ss_mv_per_dec": ss,
        "ion_a": _interpolate_current(ordered, ION_VGS_V),
        "ioff_a": _interpolate_current(ordered, IOFF_VGS_V),
        "vth_current_criterion_a": float(vth_current_a),
    }
