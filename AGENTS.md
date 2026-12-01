# MOSFET Transfer Lab — Project Instructions

## Mission

Maintain a small local-first project that:
1. Generates a reproducible synthetic MOSFET dataset.
2. Trains and evaluates a regression model on unseen device designs.
3. Predicts drain current (`Id`) for supported device and bias parameters.
4. Produces transfer curves and derives `Vth`, `gm`, `SS`, `Ion`, and `Ioff`.
5. Provides a minimal React interface connected to a local FastAPI service.

Do not add a database, cloud deployment, Docker, TCAD integration, or unrelated infrastructure.

## Scientific honesty

- Initial training labels must come from the documented synthetic generator.
- State clearly that the model approximates the synthetic equation, not real silicon or TCAD.
- Strong synthetic test accuracy does not validate real-device prediction.
- Do not describe this model as a calibrated compact model.
- Document equations, assumptions, units, valid ranges, and how metrics are calculated.
- Do not invent simulation data or benchmark results.

## Python modules

Keep the initial workflow in these focused modules:
- `config.py`: paths, feature schema, ranges, sweep settings, and shared constants.
- `generate_data.py`: synthetic equations, deterministic data generation, and dataset metadata.
- `train.py`: dataset validation, grouped split, training, held-out metrics, and artifacts.
- `predict.py`: model loading, input validation, CLI current prediction, and transfer curves.
- `characteristics.py`: documented extraction of `Vth`, `gm`, `SS`, `Ion`, and `Ioff`.
- `api.py`: local HTTP interface required to connect the React frontend to Python inference.

Use Python and scikit-learn. Keep tests lightweight under `tests/`.

## Synthetic dataset

Input features (with units):
- `channel_length_nm`
- `channel_width_um`
- `oxide_thickness_nm`
- `channel_doping_cm3`
- `vgs_v`
- `vds_v`
- `temperature_k`

Output: `id_a`.

- Assign one `design_id` to each unique device parameter combination and generate multiple bias/temperature points per design.
- Use a documented simplified analytical model with explicit unit conversion, a threshold approximation, linear and saturation regions, smooth subthreshold current, and simple temperature behavior.
- Validate inputs, positive geometry, configured ranges, and finite outputs; avoid singularities, invalid logarithms, and negative currents.
- Save `data/synthetic_mosfet.csv` and `data/dataset_metadata.json` with seed, version, ranges, units, assumptions, design count, and row count.

Do not describe the equations as a full BSIM, foundry compact model, TCAD, or silicon measurement.

## Training

- Train a `RandomForestRegressor` or `ExtraTreesRegressor` on `log10(abs(id_a) + epsilon)` and invert at inference.
- Persist the complete model and preprocessing/transform configuration with joblib.
- Use a fixed random seed.
- Split by `design_id`, never by row; all sweeps for one device must remain in one partition.
- Report MAE, RMSE, R², and a log-current metric on held-out designs. Document the epsilon floor for near-zero values.
- Save `models/mosfet_surrogate.joblib`, `models/model_metadata.json`, and `results/metrics.json`.

## Prediction and API

- Validate all required feature names, units, finite values, and supported ranges; reject missing/invalid input explicitly.
- Return current in amperes.
- Support a transfer sweep at fixed device parameters, `VDS`, and temperature.
- Compare predicted curves with the synthetic generator using the same bias conditions and extraction conventions.
- Bind the development API to loopback; do not introduce auth/cloud/deployment systems for this local prototype.

## Characteristic extraction

- `Vth`: constant-current criterion of `100 nA × W/L`.
- `gm`: maximum numerical derivative of `Id` versus `VGS`.
- `SS`: linear slope of `VGS` versus `log10(Id)` from 1 pA through the threshold-current criterion, returned in mV/dec.
- `Ion` and `Ioff`: interpolated current at `VGS = 1.0 V` and `0.0 V`.
- Handle non-positive current safely. Return an explicit unavailable value when a metric cannot be extracted; do not fabricate one.

## Frontend

- Keep the React/Vite app minimal, responsive, keyboard accessible, and honest about model scope.
- Use the local API for predictions; do not create client-side synthetic predictions that look like model output.
- Clearly show when the model artifact is missing and how to generate/train it.
- Keep dependencies lean and do not require a hosted service.

## Tests and hygiene

Test reproducibility, schema/ranges, finite output, per-design grouping, train/save/load/predict, characteristic extraction, and invalid input rejection. Tests must work without TCAD, generated tracked artifacts, or network access.

Ignore generated CSVs, model artifacts, plots, virtual environments, node modules, and frontend build output. Keep scripts runnable from the repository root.

