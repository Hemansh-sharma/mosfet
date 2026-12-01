"""Load the trained surrogate, validate inputs, and produce predictions/curves."""

import argparse
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from characteristics import extract_characteristics
from config import (
    DEFAULT_TEMPERATURE_K,
    FEATURE_COLUMNS,
    MODEL_PATH,
    PARAMETER_RANGES,
    TRANSFER_VDS_V,
    TRANSFER_VGS_POINTS,
)
from generate_data import mosfet_current


def validate_inputs(inputs: Mapping[str, float]) -> dict[str, float]:
    """Require the complete feature schema and enforce finite values/ranges."""
    missing = set(FEATURE_COLUMNS) - set(inputs)
    extra = set(inputs) - set(FEATURE_COLUMNS)
    if missing:
        raise ValueError(f"Missing input fields: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"Unexpected input fields: {', '.join(sorted(extra))}")
    validated = {}
    for name in FEATURE_COLUMNS:
        try:
            value = float(inputs[name])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be a finite number") from error
        low, high = PARAMETER_RANGES[name]
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be finite and in [{low}, {high}]")
        validated[name] = value
    return validated


def load_model(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load a saved model artifact or raise an actionable error."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}; run `python generate_data.py` and "
            "`python train.py` first"
        )
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or not {"model", "feature_columns", "log_epsilon_a"} <= set(artifact):
        raise ValueError(f"Invalid model artifact at {model_path}")
    if artifact["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Model artifact feature order does not match this application")
    return artifact


def predict_current(inputs: Mapping[str, float], model_path: Path = MODEL_PATH) -> float:
    """Predict drain current in amperes for one validated operating point."""
    values = validate_inputs(inputs)
    artifact = load_model(model_path)
    row = pd.DataFrame([[values[name] for name in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    predicted_log = float(artifact["model"].predict(row)[0])
    predicted_current = max(10**predicted_log - float(artifact["log_epsilon_a"]), 0.0)
    if not np.isfinite(predicted_current):
        raise ValueError("Model produced a non-finite current prediction")
    return predicted_current


def generate_transfer_curve(
    device: Mapping[str, float],
    vds_v: float = TRANSFER_VDS_V,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
    model_path: Path = MODEL_PATH,
    points: int = TRANSFER_VGS_POINTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return predicted and synthetic reference curves under the same biases."""
    if points < 3:
        raise ValueError("A transfer sweep requires at least three VGS points")
    fixed_device = {name: float(device[name]) for name in (
        "channel_length_nm", "channel_width_um", "oxide_thickness_nm", "channel_doping_cm3"
    )}
    gate_min, gate_max = PARAMETER_RANGES["vgs_v"]
    gate_values = np.linspace(gate_min, gate_max, points)
    predicted_inputs = [
        validate_inputs({
            **fixed_device,
            "vgs_v": float(vgs),
            "vds_v": vds_v,
            "temperature_k": temperature_k,
        })
        for vgs in gate_values
    ]
    artifact = load_model(model_path)
    matrix = pd.DataFrame(predicted_inputs, columns=FEATURE_COLUMNS)
    predicted_log = artifact["model"].predict(matrix)
    predicted_current = np.maximum(10**predicted_log - artifact["log_epsilon_a"], 0.0)
    predicted = pd.DataFrame({"vgs_v": gate_values, "id_a": predicted_current})
    reference = pd.DataFrame({
        "vgs_v": gate_values,
        "id_a": [
            mosfet_current(**{**fixed_device, "vgs_v": float(vgs), "vds_v": vds_v, "temperature_k": temperature_k})
            for vgs in gate_values
        ],
    })
    return predicted, reference


def _plot_curve(predicted: pd.DataFrame, reference: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.semilogy(reference["vgs_v"], reference["id_a"], label="Synthetic reference")
    axis.semilogy(predicted["vgs_v"], np.maximum(predicted["id_a"], 1e-20), label="Surrogate")
    axis.set(xlabel="VGS (V)", ylabel="ID (A)", title="Synthetic reference vs surrogate")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel-length-nm", type=float, default=90.0)
    parser.add_argument("--channel-width-um", type=float, default=2.0)
    parser.add_argument("--oxide-thickness-nm", type=float, default=2.5)
    parser.add_argument("--channel-doping-cm3", type=float, default=1e17)
    parser.add_argument("--vgs-v", type=float, default=0.8)
    parser.add_argument("--vds-v", type=float, default=0.6)
    parser.add_argument("--temperature-k", type=float, default=300.0)
    parser.add_argument("--curve", action="store_true", help="Generate and plot a transfer curve")
    parser.add_argument("--plot-path", type=Path, default=Path("results/transfer_curve.png"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    inputs = validate_inputs({
        "channel_length_nm": args.channel_length_nm,
        "channel_width_um": args.channel_width_um,
        "oxide_thickness_nm": args.oxide_thickness_nm,
        "channel_doping_cm3": args.channel_doping_cm3,
        "vgs_v": args.vgs_v,
        "vds_v": args.vds_v,
        "temperature_k": args.temperature_k,
    })
    current_a = predict_current(inputs)
    print("Inputs:")
    for name, value in inputs.items():
        print(f"  {name}: {value:g}")
    print(f"Predicted id_a: {current_a:.8e} A")

    if args.curve:
        predicted, reference = generate_transfer_curve(
            inputs,
            vds_v=inputs["vds_v"],
            temperature_k=inputs["temperature_k"],
        )
        characteristics = extract_characteristics(
            predicted,
            inputs["channel_length_nm"],
            inputs["channel_width_um"],
        )
        _plot_curve(predicted, reference, args.plot_path)
        print(f"Transfer curve written to {args.plot_path}")
        print("Predicted transfer-curve characteristics:")
        for name, value in characteristics.items():
            print(f"  {name}: {value if value is not None else 'unavailable'}")


if __name__ == "__main__":
    main()
