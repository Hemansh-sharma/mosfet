import { useEffect, useMemo, useState } from "react";

const initialValues = {
  channel_length_nm: 90,
  channel_width_um: 2,
  oxide_thickness_nm: 2.5,
  channel_doping_cm3: 1e17,
  vds_v: 1,
  temperature_k: 300,
};

const fields = [
  { key: "channel_length_nm", label: "Channel length", unit: "nm", min: 45, max: 180, step: 1 },
  { key: "channel_width_um", label: "Channel width", unit: "µm", min: 0.5, max: 10, step: 0.1 },
  { key: "oxide_thickness_nm", label: "Oxide thickness", unit: "nm", min: 1.5, max: 5, step: 0.1 },
  { key: "channel_doping_cm3", label: "Channel doping", unit: "cm⁻³", min: 1e16, max: 1e18, step: 1e15 },
  { key: "vds_v", label: "Drain bias", unit: "V", min: 0.05, max: 1, step: 0.05 },
  { key: "temperature_k", label: "Temperature", unit: "K", min: 250, max: 400, step: 1 },
];

function CurvePlot({ predicted, reference }) {
  const paths = useMemo(() => {
    if (!predicted?.length || !reference?.length) return null;
    const box = { left: 58, top: 20, width: 690, height: 260 };
    const pointPath = (rows) => rows.map((row, index) => {
      const x = box.left + (row.vgs_v / 1.2) * box.width;
      const logI = Math.max(-15, Math.min(-1, Math.log10(Math.max(row.id_a, 1e-15))));
      const y = box.top + ((-1 - logI) / 14) * box.height;
      return `${index ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    return { predicted: pointPath(predicted), reference: pointPath(reference), box };
  }, [predicted, reference]);

  if (!paths) {
    return <div className="plot-empty">Run a sweep to see the transfer response.</div>;
  }

  return (
    <svg className="plot" viewBox="0 0 800 340" role="img" aria-label="Drain current versus gate voltage">
      {Array.from({ length: 7 }, (_, index) => {
        const x = paths.box.left + (index / 6) * paths.box.width;
        return <g key={`x${index}`}><line x1={x} x2={x} y1="20" y2="280" className="gridline" /><text x={x} y="307" className="axis-label" textAnchor="middle">{(index * 0.2).toFixed(1)}</text></g>;
      })}
      {Array.from({ length: 8 }, (_, index) => {
        const y = paths.box.top + (index / 7) * paths.box.height;
        return <g key={`y${index}`}><line x1="58" x2="748" y1={y} y2={y} className="gridline" /><text x="49" y={y + 4} className="axis-label" textAnchor="end">{10 ** (-1 - index * 2)} A</text></g>;
      })}
      <path d={paths.reference} className="curve-reference" />
      <path d={paths.predicted} className="curve-predicted" />
      <text x="403" y="333" className="axis-title" textAnchor="middle">Gate voltage · VGS (V)</text>
      <text x="14" y="150" className="axis-title axis-y" textAnchor="middle">Drain current · ID (A)</text>
    </svg>
  );
}

function formatMetric(value, digits = 3) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return Number(value).toPrecision(digits);
}

export default function App() {
  const [values, setValues] = useState(initialValues);
  const [data, setData] = useState(null);
  const [health, setHealth] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/api/health")
      .then(async (response) => {
        if (!response.ok) throw new Error("Local service did not respond.");
        return response.json();
      })
      .then(setHealth)
      .catch(() => setHealth({ model_available: false }));
  }, []);

  function updateField(key, value) {
    setValues((current) => ({ ...current, [key]: Number(value) }));
  }

  async function runSweep(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/curve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...values, points: 61 }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "The transfer sweep could not be calculated.");
      setData(result);
    } catch (requestError) {
      setError(requestError.message || "Could not reach the local model service.");
    } finally {
      setBusy(false);
    }
  }

  const metrics = data?.characteristics;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="/" aria-label="Transfer Lab home"><span className="mark">μ</span> MOSFET <span className="wordmark-divider">/</span> TRANSFER LAB</a>
        <div className={`service-state ${health?.model_available ? "online" : "offline"}`}>
          <span className="state-dot" />
          {health?.model_available ? "MODEL READY" : "MODEL NOT TRAINED"}
        </div>
      </header>

      <section className="intro">
        <div className="intro-copy">
          <p className="eyebrow"><span className="eyebrow-line" /> SYNTHETIC DEVICE EXPLORER</p>
          <h1>Read the shape<br />of a <em>transfer curve.</em></h1>
          <p className="intro-note">Adjust device geometry and bias. The local surrogate predicts a sweep against its synthetic reference.</p>
        </div>
        <div className="scope-stamp" aria-hidden="true">
          <span>MODEL SCOPE</span>
          <strong>synthetic<br />only</strong>
          <span className="stamp-rule" />
          <span>NOT TCAD · NOT SILICON</span>
        </div>
      </section>

      <section className="workbench" aria-label="MOSFET transfer sweep controls and results">
        <form className="controls-panel" onSubmit={runSweep}>
          <div className="panel-heading">
            <div><p className="panel-kicker">DEVICE SETUP</p><h2>Operating point</h2></div>
            <span className="panel-index">01 — 06</span>
          </div>
          <div className="field-list">
            {fields.map((field) => (
              <label className="field" key={field.key}>
                <span className="field-label">{field.label} <small>{field.unit}</small></span>
                <input
                  type="number"
                  min={field.min}
                  max={field.max}
                  step={field.step}
                  value={values[field.key]}
                  onChange={(event) => updateField(field.key, event.target.value)}
                  required
                />
              </label>
            ))}
          </div>
          <div className="sweep-note"><span className="sweep-glyph">↗</span><span>VGS sweep <strong>0.00 → 1.20 V</strong><br />61 points · transfer mode</span></div>
          <button className="run-button" type="submit" disabled={busy || !health?.model_available}>
            <span>{busy ? "Calculating sweep…" : "Run transfer sweep"}</span><span aria-hidden="true">↗</span>
          </button>
          {!health?.model_available && <p className="hint">Generate the dataset and train the model, then restart the API.</p>}
          {error && <p className="error-message" role="alert">{error}</p>}
        </form>

        <div className="results-panel">
          <div className="chart-header">
            <div><p className="panel-kicker">TRANSFER CHARACTERISTICS</p><h2>ID <span>versus</span> VGS</h2></div>
            {data && <div className="bias-tag">VDS {data.vds_v.toFixed(2)} V <i /> {data.temperature_k.toFixed(0)} K</div>}
          </div>
          <div className="chart-legend">
            <span><i className="legend-line prediction" /> SURROGATE</span>
            <span><i className="legend-line reference" /> SYNTHETIC REFERENCE</span>
            <span className="log-label">LOG SCALE</span>
          </div>
          <div className="chart-frame"><CurvePlot predicted={data?.predicted} reference={data?.reference} /></div>
          <div className="metrics-strip" aria-live="polite">
            <div className="metric"><span>Vth <small>V</small></span><strong>{formatMetric(metrics?.vth_v)}</strong></div>
            <div className="metric"><span>gm <small>A/V</small></span><strong>{formatMetric(metrics?.gm_a_per_v)}</strong></div>
            <div className="metric"><span>SS <small>mV/dec</small></span><strong>{formatMetric(metrics?.ss_mv_per_dec, 4)}</strong></div>
            <div className="metric"><span>Ion <small>A</small></span><strong>{formatMetric(metrics?.ion_a)}</strong></div>
            <div className="metric"><span>Ioff <small>A</small></span><strong>{formatMetric(metrics?.ioff_a)}</strong></div>
          </div>
        </div>
      </section>

      <footer className="footer">
        <span>TRANSFER LAB <b>·</b> LOCAL PROTOTYPE</span>
        <span>Predictions approximate a simplified synthetic equation—not real-device performance.</span>
      </footer>
    </main>
  );
}
