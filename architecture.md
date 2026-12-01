# Architecture — MOSFET Transfer Lab

## Purpose and scientific boundary

This prototype demonstrates a complete, local workflow for generating synthetic MOSFET data, learning the generator with a regression model, predicting drain current, and deriving transfer-curve characteristics.

The labels are produced only by the simplified analytical generator in `generate_data.py`. The model approximates that synthetic equation; it is not trained or validated against TCAD or measured silicon. It is not a calibrated compact model, and synthetic test accuracy does not establish real-device prediction quality.

## System flow

```text
config.py
    │ ranges, sweep, constants
    ▼
generate_data.py ──► data/synthetic_mosfet.csv + dataset metadata
                                │
                                ▼
train.py ──► grouped design split ──► ExtraTrees model + metrics
                                            │
                              ┌─────────────┴────────────┐
                              ▼                          ▼
                         predict.py                 local api.py
                    CLI / curve plot            React Transfer Lab
                              └─────────────┬────────────┘
                                            ▼
                                characteristics.py
                                Vth, gm, SS, Ion, Ioff
```

## Modules

- `config.py`: project paths, feature schema, units/ranges, sweep settings, and characteristic conventions.
- `generate_data.py`: deterministic device sampling, synthetic current equations, dataset checks, and metadata output.
- `train.py`: schema validation, `GroupShuffleSplit` by `design_id`, Extra Trees fitting, held-out metrics, and joblib/JSON persistence.
- `predict.py`: strict input checks, artifact loading, current prediction, transfer sweeps, and optional reference comparison plot.
- `characteristics.py`: shared curve-based extraction conventions used by CLI and API.
- `api.py`: loopback-friendly FastAPI endpoints consumed by the browser UI; no database, cloud, or external simulator.
- `frontend/`: Vite + React UI, communicating with the local API for sweeps and predictions.

## Data schema and splitting

Each dataset row contains `design_id`, seven input features, and `id_a`. One `design_id` identifies a single geometry/doping combination; all bias points and temperatures for that device stay together in the train or test set. The deterministic grouped split uses a fixed random seed.

The model learns `log10(abs(id_a) + epsilon)` with `epsilon = 1e-15 A`. Inference applies the inverse transform and clips to non-negative current. Reported log-current error uses the same floor to make zero/near-zero values finite.

## Synthetic model

Oxide capacitance is `Cox = 3.9 * epsilon0 / tox`, with explicit conversion of oxide thickness to meters. Doping is converted from cm⁻³ to m⁻³ for the body-effect coefficient. Threshold voltage is approximated using:

```text
phi_f = Vthermal * ln(Nchannel / ni)
gamma = sqrt(2 * q * epsilon_si * Nchannel_m3) / Cox
Vth_300K = -0.2 + 2 * phi_f + gamma * sqrt(2 * phi_f)
Vth(T) = Vth_300K - 0.0007 * (T - 300 K)
```

Mobility has a simple doping reduction and temperature power law. Strong-inversion current uses the long-channel square-law linear region below `VDS = Vov` and saturation region at/above it, multiplied by a mild channel-length-modulation factor. The model adds a smoothly soft-capped exponential subthreshold current with ideality factor 1.5, normalized to `100 nA × W/L` so the weak-inversion term does not grow without bound in strong inversion. Current remains non-negative and finite over the configured range.

This deliberately omits short-channel behavior, body bias, process variation, parasitics, self-heating, quantum effects, and foundry calibration.

## Characteristics

The same extraction code is used for model and synthetic reference curves:

- `Vth`: interpolated crossing at `100 nA × W/L`.
- `gm`: maximum `dId/dVGS` from the numerical gradient.
- `SS`: least-squares `dVGS/dlog10(Id)` over current values from 1 pA through the `Vth` criterion, in mV/dec.
- `Ion`, `Ioff`: current interpolated at 1.0 V and 0.0 V gate bias.

An unextractable metric is represented as unavailable rather than estimated. The generator and prediction sweep use the same device geometry and bias conventions for curve comparison.

## Local service and interface

The API exposes health, single-point prediction, and transfer-curve endpoints. It validates feature ranges and rejects missing or unexpected fields. The Vite development server proxies `/api` to the loopback API. The service is a development convenience, not a secured or production deployment; it has no authentication and should not be exposed outside the local machine.

## Run order

1. Install Python dependencies and generate the dataset.
2. Train and save the surrogate and held-out metrics.
3. Use `predict.py` for CLI prediction or start the API and React development server for the UI.
4. Run pytest to check reproducibility, schema/ranges, split isolation, model round trip, validation, and characteristics.

See `PROJECT_GUIDE.md` for exact commands.
