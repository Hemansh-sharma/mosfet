"""Generate reproducible synthetic MOSFET data from a teaching-level model.

The equations are intentionally simplified and are not a BSIM, foundry,
TCAD, or silicon-calibrated model. See README.md for assumptions and limits.
"""

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from config import (
    DATASET_COLUMNS,
    DATASET_METADATA_PATH,
    DATASET_PATH,
    DEFAULT_DESIGN_COUNT,
    DEVICE_COLUMNS,
    GENERATOR_VERSION,
    PARAMETER_RANGES,
    SEED,
    VDS_SWEEP_V,
    VGS_SWEEP_V,
)

Q_C = 1.602176634e-19
K_B_J_PER_K = 1.380649e-23
EPSILON_0_F_PER_M = 8.8541878128e-12
EPSILON_OX = 3.9 * EPSILON_0_F_PER_M
EPSILON_SI = 11.7 * EPSILON_0_F_PER_M
INTRINSIC_CARRIER_CM3 = 1e10


def _validate_device(device: Mapping[str, float]) -> None:
    missing = set(DEVICE_COLUMNS) - set(device)
    if missing:
        raise ValueError(f"Missing device parameters: {', '.join(sorted(missing))}")
    for name in DEVICE_COLUMNS:
        value = float(device[name])
        low, high = PARAMETER_RANGES[name]
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be finite and in [{low}, {high}]")


def mosfet_current(
    channel_length_nm: float,
    channel_width_um: float,
    oxide_thickness_nm: float,
    channel_doping_cm3: float,
    vgs_v: float,
    vds_v: float,
    temperature_k: float,
) -> float:
    """Return positive drain current in amperes for one synthetic bias point."""
    device = {
        "channel_length_nm": channel_length_nm,
        "channel_width_um": channel_width_um,
        "oxide_thickness_nm": oxide_thickness_nm,
        "channel_doping_cm3": channel_doping_cm3,
    }
    _validate_device(device)
    for name, value in (("vgs_v", vgs_v), ("vds_v", vds_v), ("temperature_k", temperature_k)):
        low, high = PARAMETER_RANGES[name]
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be finite and in [{low}, {high}]")

    length_m = channel_length_nm * 1e-9
    width_m = channel_width_um * 1e-6
    oxide_m = oxide_thickness_nm * 1e-9
    doping_m3 = channel_doping_cm3 * 1e6
    thermal_voltage_v = K_B_J_PER_K * temperature_k / Q_C
    oxide_capacitance_f_per_m2 = EPSILON_OX / oxide_m

    # A body-effect-style threshold estimate with a fixed flat-band offset.
    phi_f_v = thermal_voltage_v * np.log(channel_doping_cm3 / INTRINSIC_CARRIER_CM3)
    gamma = np.sqrt(2 * Q_C * EPSILON_SI * doping_m3) / oxide_capacitance_f_per_m2
    threshold_v_300k = -0.2 + 2 * phi_f_v + gamma * np.sqrt(2 * phi_f_v)
    threshold_v = threshold_v_300k - 0.0007 * (temperature_k - 300.0)

    # Mobility is reduced by doping and temperature; this is a simple trend only.
    mobility_m2_per_vs = (
        0.045
        / (1 + (channel_doping_cm3 / 1e17) ** 0.25)
        * (300.0 / temperature_k) ** 1.5
    )
    aspect_ratio = width_m / length_m
    overdrive_v = max(vgs_v - threshold_v, 0.0)
    channel_factor = mobility_m2_per_vs * oxide_capacitance_f_per_m2 * aspect_ratio

    # Long-channel linear/saturation square-law current with mild channel-length
    # modulation. Both branches meet continuously at VDS = VOV.
    if vds_v < overdrive_v:
        strong_inversion_a = channel_factor * (
            overdrive_v * vds_v - 0.5 * vds_v**2
        )
    else:
        strong_inversion_a = 0.5 * channel_factor * overdrive_v**2
    strong_inversion_a *= 1 + 0.04 * vds_v

    # A soft-capped weak-inversion exponential approaches its threshold scale
    # smoothly, rather than continuing to grow into strong inversion.
    subthreshold_factor = 1.5
    exponent = np.clip(
        (vgs_v - threshold_v) / (subthreshold_factor * thermal_voltage_v),
        -80,
        40,
    )
    subthreshold_a = (
        1e-7
        * aspect_ratio
        * np.exp(-np.logaddexp(0.0, -exponent))
        * (1 - np.exp(-vds_v / thermal_voltage_v))
    )
    current_a = float(strong_inversion_a + subthreshold_a)
    if not np.isfinite(current_a) or current_a < 0:
        raise ValueError("Synthetic current calculation produced an invalid value")
    return current_a


def generate_dataset(
    seed: int = SEED,
    n_designs: int = DEFAULT_DESIGN_COUNT,
    vgs_values: list[float] | None = None,
    vds_values: list[float] | None = None,
) -> pd.DataFrame:
    """Create one row per bias point and one design ID per device."""
    if n_designs < 2:
        raise ValueError("n_designs must be at least 2 for grouped model evaluation")
    rng = np.random.default_rng(seed)
    gate_values = VGS_SWEEP_V if vgs_values is None else vgs_values
    drain_values = VDS_SWEEP_V if vds_values is None else vds_values
    rows = []

    for design_index in range(n_designs):
        device = {
            "channel_length_nm": float(rng.uniform(*PARAMETER_RANGES["channel_length_nm"])),
            "channel_width_um": float(rng.uniform(*PARAMETER_RANGES["channel_width_um"])),
            "oxide_thickness_nm": float(rng.uniform(*PARAMETER_RANGES["oxide_thickness_nm"])),
            "channel_doping_cm3": float(
                np.exp(rng.uniform(np.log(1e16), np.log(1e18)))
            ),
        }
        _validate_device(device)
        design_id = f"design_{design_index:04d}"
        for temperature_k in (250.0, 300.0, 400.0):
            for vds_v in drain_values:
                for vgs_v in gate_values:
                    row = {
                        "design_id": design_id,
                        **device,
                        "vgs_v": float(vgs_v),
                        "vds_v": float(vds_v),
                        "temperature_k": temperature_k,
                    }
                    row["id_a"] = mosfet_current(**{k: row[k] for k in (*DEVICE_COLUMNS, "vgs_v", "vds_v", "temperature_k")})
                    rows.append(row)

    frame = pd.DataFrame(rows, columns=DATASET_COLUMNS)
    validate_generated_dataset(frame)
    return frame


def validate_generated_dataset(frame: pd.DataFrame) -> None:
    """Fail if generated rows violate the schema, ranges, or finiteness rules."""
    if list(frame.columns) != DATASET_COLUMNS:
        raise ValueError(f"Dataset columns must be exactly {DATASET_COLUMNS}")
    if frame.empty or frame["design_id"].isna().any():
        raise ValueError("Dataset must contain rows with non-empty design IDs")
    numeric_columns = [*DEVICE_COLUMNS, "vgs_v", "vds_v", "temperature_k", "id_a"]
    values = frame[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Dataset contains non-finite numeric values")
    if (frame[["channel_length_nm", "channel_width_um", "oxide_thickness_nm"]] <= 0).any().any():
        raise ValueError("Device geometry must be positive")
    if (frame["id_a"] < 0).any():
        raise ValueError("Generated drain currents must be non-negative")
    for name, (low, high) in PARAMETER_RANGES.items():
        if not frame[name].between(low, high).all():
            raise ValueError(f"Dataset values for {name} are outside [{low}, {high}]")
    if frame.groupby("design_id")[DEVICE_COLUMNS].nunique().gt(1).any().any():
        raise ValueError("Each design_id must identify exactly one device parameter set")


def dataset_metadata(frame: pd.DataFrame, seed: int) -> dict:
    """Describe the generated dataset and the model assumptions."""
    return {
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "ranges": {name: {"min": low, "max": high} for name, (low, high) in PARAMETER_RANGES.items()},
        "units": {
            "channel_length_nm": "nm",
            "channel_width_um": "um",
            "oxide_thickness_nm": "nm",
            "channel_doping_cm3": "cm^-3",
            "vgs_v": "V",
            "vds_v": "V",
            "temperature_k": "K",
            "id_a": "A",
        },
        "assumptions": [
            "Long-channel square-law linear and saturation regions with mild channel-length modulation.",
            "Threshold estimate uses a body-effect-style doping and oxide-capacitance approximation.",
            "Subthreshold current is a smooth, soft-capped exponential tail normalized to 100 nA times W/L.",
            "Mobility and threshold voltage use simple temperature trends; short-channel and parasitic effects are omitted.",
            "Labels are synthetic outputs, not TCAD results or measured silicon data.",
        ],
        "design_count": int(frame["design_id"].nunique()),
        "row_count": int(len(frame)),
    }


def main() -> None:
    frame = generate_dataset()
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DATASET_PATH, index=False)
    DATASET_METADATA_PATH.write_text(
        json.dumps(dataset_metadata(frame, SEED), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(frame):,} bias points across {frame['design_id'].nunique()} designs to {DATASET_PATH}")
    print(f"Wrote dataset metadata to {DATASET_METADATA_PATH}")


if __name__ == "__main__":
    main()
