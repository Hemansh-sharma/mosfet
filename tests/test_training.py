import joblib
import pytest

from generate_data import generate_dataset
from predict import predict_current, validate_inputs
from train import fit_surrogate, split_by_design, train_and_save


def _small_dataset():
    return generate_dataset(
        seed=3,
        n_designs=10,
        vgs_values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        vds_values=[0.1, 0.6],
    )


def test_split_keeps_designs_in_one_partition():
    train_frame, test_frame = split_by_design(_small_dataset(), test_size=0.3, seed=10)
    assert set(train_frame["design_id"]).isdisjoint(test_frame["design_id"])
    assert len(train_frame) + len(test_frame) == len(_small_dataset())


def test_train_save_load_predict_round_trip(tmp_path):
    data_path = tmp_path / "synthetic.csv"
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "model_metadata.json"
    metrics_path = tmp_path / "metrics.json"
    _small_dataset().to_csv(data_path, index=False)

    metrics = train_and_save(data_path, model_path, metadata_path, metrics_path)
    artifact = joblib.load(model_path)
    prediction = predict_current(
        {
            "channel_length_nm": 90,
            "channel_width_um": 2,
            "oxide_thickness_nm": 2.5,
            "channel_doping_cm3": 1e17,
            "vgs_v": 0.8,
            "vds_v": 0.6,
            "temperature_k": 300,
        },
        model_path,
    )
    assert set(metrics) == {"mae_a", "rmse_a", "r2", "log10_current_mae_decades"}
    assert artifact["feature_columns"]
    assert prediction >= 0
    assert metadata_path.exists()
    assert metrics_path.exists()


def test_invalid_prediction_inputs_are_rejected():
    with pytest.raises(ValueError, match="Missing input"):
        validate_inputs({"vgs_v": 0.5})
    values = {
        "channel_length_nm": 90,
        "channel_width_um": 2,
        "oxide_thickness_nm": 2.5,
        "channel_doping_cm3": 1e17,
        "vgs_v": float("nan"),
        "vds_v": 0.6,
        "temperature_k": 300,
    }
    with pytest.raises(ValueError, match="vgs_v"):
        validate_inputs(values)
