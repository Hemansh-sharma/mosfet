"""Shared configuration for the synthetic MOSFET surrogate."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

DATASET_PATH = DATA_DIR / "synthetic_mosfet.csv"
DATASET_METADATA_PATH = DATA_DIR / "dataset_metadata.json"
MODEL_PATH = MODEL_DIR / "mosfet_surrogate.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"

SEED = 42
GENERATOR_VERSION = "1.0.0"
DEFAULT_DESIGN_COUNT = 80
DEFAULT_TEST_SIZE = 0.2
LOG_EPSILON_A = 1e-15

FEATURE_COLUMNS = [
    "channel_length_nm",
    "channel_width_um",
    "oxide_thickness_nm",
    "channel_doping_cm3",
    "vgs_v",
    "vds_v",
    "temperature_k",
]
DEVICE_COLUMNS = [
    "channel_length_nm",
    "channel_width_um",
    "oxide_thickness_nm",
    "channel_doping_cm3",
]
DATASET_COLUMNS = ["design_id", *FEATURE_COLUMNS, "id_a"]

# These are model sampling/inference ranges, not manufacturing design rules.
PARAMETER_RANGES = {
    "channel_length_nm": (45.0, 180.0),
    "channel_width_um": (0.5, 10.0),
    "oxide_thickness_nm": (1.5, 5.0),
    "channel_doping_cm3": (1e16, 1e18),
    "vgs_v": (0.0, 1.2),
    "vds_v": (0.05, 1.0),
    "temperature_k": (250.0, 400.0),
}

VGS_SWEEP_V = [i / 25 for i in range(31)]
VDS_SWEEP_V = [0.05, 0.6, 1.0]
DEFAULT_TEMPERATURE_K = 300.0
TRANSFER_VDS_V = 1.0
TRANSFER_VGS_POINTS = 61

VTH_CURRENT_A_PER_W_OVER_L = 1e-7
ION_VGS_V = 1.0
IOFF_VGS_V = 0.0
SS_CURRENT_FLOOR_A = 1e-12

