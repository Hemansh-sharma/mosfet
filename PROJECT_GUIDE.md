# Project guide: what was built and how to run it

## What I did

- Implemented a deterministic synthetic MOSFET data generator with explicit SI unit conversion, a documented simplified current equation, range checks, and dataset metadata.
- Added Extra Trees training on transformed current, with a reproducible test split grouped by `design_id` so bias sweeps from one device cannot leak between training and evaluation.
- Added JSON evaluation/model metadata, model loading, strict prediction-input validation, CLI point prediction, and transfer-curve plotting against the synthetic reference.
- Implemented consistent `Vth`, `gm`, `SS`, `Ion`, and `Ioff` extraction with unavailable values reported explicitly.
- Added a loopback FastAPI service and minimalist responsive React interface for entering device parameters, viewing a transfer sweep, and reading extracted characteristics.
- Added automated tests and ignored generated datasets, models, plots, Python environments, and frontend build outputs.
- Updated `README.md`, `architecture.md`, and `AGENTS.md` to document the implemented project and its limitations.

**Important:** this model approximates the project's synthetic equation only. It has not been validated against TCAD or real silicon. Its metrics measure agreement with held-out synthetic designs, not physical accuracy.

## Requirements

- Python 3.10 or later (the installed project interpreter may be newer).
- Node.js and npm for the React interface.
- No TCAD, database, network service, or external data source is needed for tests or data generation.

## Windows setup

Run these commands in PowerShell from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell script execution is restricted, use the venv executables directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Generate, train, and predict

```powershell
python generate_data.py
python train.py
python predict.py --vgs-v 0.8 --vds-v 0.6
```

To generate a transfer-curve plot and derive characteristics:

```powershell
python predict.py --curve --vds-v 1.0 --temperature-k 300
```

The default plot is `results/transfer_curve.png`. Override it with `--plot-path`.

Generated files:

- `data/synthetic_mosfet.csv` and `data/dataset_metadata.json`
- `models/mosfet_surrogate.joblib` and `models/model_metadata.json`
- `results/metrics.json` and, on curve plotting, `results/transfer_curve.png`

These outputs are ignored by git and are recreated by the commands above.

## Start the React interface

Generate and train first. Start the API in one PowerShell terminal from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn api:app --host 127.0.0.1 --port 8000
```

Start Vite in another terminal:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open the address printed by Vite (typically `http://127.0.0.1:5173`). The browser requests the local API through the development proxy. The health indicator shows whether the trained model file is available. The API's interactive schema page is at `http://127.0.0.1:8000/docs`.

The local API has no authentication and is intended to bind to loopback only. Do not change the host to a public or untrusted network interface.

## Run tests

From the project root with dependencies installed:

```powershell
python -m pytest
```

Tests create only temporary model/data artifacts. They do not download data or contact TCAD.

## What the UI reports

- The sweep plots both surrogate predictions and the analytical synthetic reference on a logarithmic current axis.
- `Vth` uses a constant current criterion of `100 nA × W/L`.
- `gm` is the maximum numerical `dId/dVGS`.
- `SS` is a linear fit of `VGS` against `log10(Id)` from 1 pA through the threshold criterion, in mV/dec.
- `Ion` and `Ioff` are interpolated at `VGS = 1.0 V` and `VGS = 0.0 V`.

Metrics that cannot be extracted from the selected sweep are shown as unavailable, not fabricated.
