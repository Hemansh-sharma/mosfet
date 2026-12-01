# MOSFET Transfer Lab

A small, local-first project for generating a reproducible synthetic MOSFET dataset, training a grouped-split regression surrogate, and exploring predicted transfer curves in a React UI.

> **Scientific scope:** the model learns the simplified synthetic equation documented below. It is not trained on measured silicon or TCAD, is not a calibrated compact model, and does not establish real-device accuracy.

## What is included

- Deterministic device and bias-point generation with per-device `design_id` values.
- An Extra Trees regressor trained on `log10(abs(Id) + epsilon)`.
- A held-out evaluation split grouped by device design to prevent sweep-point leakage.
- A CLI for current prediction and transfer-curve plotting.
- A local FastAPI service and compact React interface for predictions, curves, and derived characteristics.
- Tests for reproducibility, validation, grouped splitting, model persistence, and curve extraction.

## Project layout

```text
.
├── api.py
├── characteristics.py
├── config.py
├── generate_data.py
├── predict.py
├── train.py
├── requirements.txt
├── data/                 # generated CSV/metadata; ignored by git
├── models/               # trained model/metadata; ignored by git
├── results/              # metrics/plots; ignored by git
├── tests/
└── frontend/             # Vite + React
```

See [PROJECT_GUIDE.md](./PROJECT_GUIDE.md) for a direct, Windows-friendly setup and run-through.

## Python CLI workflow

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_data.py
python train.py
python predict.py --vgs-v 0.8 --vds-v 0.6
python predict.py --curve --vds-v 1.0
python -m pytest
```

The generator writes `data/synthetic_mosfet.csv` and `data/dataset_metadata.json`. Training writes `models/mosfet_surrogate.joblib`, `models/model_metadata.json`, and `results/metrics.json`. The optional curve command saves a reference-versus-surrogate plot at `results/transfer_curve.png`.

Inputs and ranges are centralized in `config.py`; they describe this prototype's sampling and inference domain, not foundry design rules.

## Local UI workflow

After generating data and training the model, use two terminals from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn api:app --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open the local URL printed by Vite (normally `http://127.0.0.1:5173`). The API is intended for local development and binds to loopback; do not expose it to an untrusted network. API schema documentation is available at `http://127.0.0.1:8000/docs`.

## Synthetic equation and assumptions

The generator converts geometry to SI units before calculating oxide capacitance:

\[
C_{ox}=\frac{3.9\epsilon_0}{t_{ox}}
\]

It estimates threshold voltage with a body-effect-style approximation:

\[
\phi_F=V_T\ln(N_{ch}/n_i),\quad
\gamma=\frac{\sqrt{2q\epsilon_{si}N_{ch}}}{C_{ox}},\quad
V_{th,300}=-0.2+2\phi_F+\gamma\sqrt{2\phi_F}
\]

The temperature adjustment is `Vth = Vth,300 - 0.0007 * (T - 300 K)`. Mobility follows a simple doping and temperature trend defined in `generate_data.py`. With `Vov = max(VGS - Vth, 0)`, current uses the long-channel square-law linear expression below `VDS = Vov`, and the saturation expression otherwise, with mild channel-length modulation. A clipped exponential weak-inversion current is added smoothly to the strong-inversion current.

These are educational approximations. The equations omit short-channel effects, body bias, process variation, parasitics, self-heating, quantum effects, and calibration. Synthetic labels and metrics must not be presented as silicon or TCAD validation.

## Model, metrics, and characteristics

- Inputs: channel length (nm), channel width (µm), oxide thickness (nm), channel doping (cm⁻³), `VGS` (V), `VDS` (V), and temperature (K).
- Output: drain current `Id` in A.
- Training target: `log10(abs(Id) + 1e-15 A)`; inversion clips the result to non-negative current.
- Evaluation: MAE, RMSE, R², and mean absolute log-current error on held-out designs. The epsilon defines the floor used for zero and near-zero log-current values.
- `Vth`: constant current of `100 nA × (W/L)`, with `W` and `L` in the same units.
- `gm`: maximum numerical derivative of `Id` with respect to `VGS`.
- `SS`: least-squares slope of `VGS` against `log10(Id)` between 1 pA and the threshold-current criterion, reported in mV/dec.
- `Ion` / `Ioff`: linearly interpolated current at `VGS = 1.0 V` / `VGS = 0.0 V`; unavailable when the sweep does not cover that bias.

Characteristic values are derived from transfer curves, not independently measured targets. An unavailable or unextractable value is returned as `null` in the API and displayed as `—` in the UI.

## API

- `GET /api/health` — model availability and scientific-scope notice.
- `POST /api/predict` — predict current at one bias point.
- `POST /api/curve` — return surrogate and synthetic reference transfer curves and extracted characteristics.

Invalid, missing, non-finite, or out-of-range values are rejected instead of silently predicted.
