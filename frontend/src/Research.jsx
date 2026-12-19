import React from "react";
export const fmt = (x, n = 3) => (x == null ? "—" : x.toFixed(n));
export function download(data) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  a.download = "hydrograph.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 500);
}
export function Chart({ title, series, unit }) {
  const values = series.flat(),
    lo = Math.min(...values),
    hi = Math.max(...values);
  const xy = (v, i) => [
    59 + (i * 360) / (series[0].length - 1),
    155 - (132 * (v - lo)) / (hi - lo || 1),
  ];
  return (
    <section>
      <h3>{title}</h3>
      <div className="row key">
        <span>
          <i />
          Training
        </span>
        {series.length > 1 && (
          <span>
            <i style={{ background: "#dd8352" }} />
            Validation
          </span>
        )}
        <small>{unit}</small>
      </div>
      <svg viewBox="0 0 435 188" role="img" aria-label={title}>
        {[0, 1, 2, 3].map((i) => (
          <g key={i}>
            <text x="3" y={27 + i * 44}>
              {fmt(hi - (i * (hi - lo)) / 3)}
            </text>
            <path d={"M59 " + (23 + i * 44) + "h360"} stroke="#dce5e7" />
          </g>
        ))}
        {series.map((s, j) => (
          <g key={j} stroke={["#05857f", "#dd8352"][j]}>
            <polyline
              points={s.map(xy).join(" ")}
              strokeWidth="2.4"
              fill="none"
            />
            {s.map((v, i) => (
              <circle
                key={i}
                cx={xy(v, i)[0]}
                cy={xy(v, i)[1]}
                r="3"
                fill="white"
              >
                <title>
                  Epoch {i + 1} · {fmt(v, 6)}
                </title>
              </circle>
            ))}
          </g>
        ))}
        <text x="55" y="178">
          1
        </text>
        <text x="208" y="178">
          Epoch
        </text>
        <text x="406" y="178">
          {series[0].length}
        </text>
      </svg>
    </section>
  );
}
export function Evaluation({ data }) {
  const h = data.history;
  return (
    <>
      <div className="grid">
        <Chart
          title="Energy MAE"
          unit="eV"
          series={[h.train_energy_mae, h.val_energy_mae]}
        />
        <Chart
          title="Force component MAE"
          unit="eV/Å"
          series={[h.train_force_mae, h.val_force_mae]}
        />
      </div>
      <div className="grid">
        <Chart
          title="Training loss"
          unit="Joint objective"
          series={[h.train_loss]}
        />
        <section>
          <h3>Validation protocol</h3>
          <p>
            15 epochs · 200,000 training structures · 20,000 validation
            structures from OC20 val_id.
          </p>
          <p>
            These curves come from the original checkpoint. Model selection used
            validation energy MAE. No independent test split or unseen-catalyst
            score is available.
          </p>
          <button onClick={() => download(data)}>Export training record</button>
        </section>
      </div>
      <section>
        <h3>Prediction sample</h3>
        <p>Ten displayed rows from the original notebook. Values in eV.</p>
        <table>
          <thead>
            <tr>
              <th>Frame</th>
              <th>Reference</th>
              <th>Predicted</th>
              <th>Residual</th>
            </tr>
          </thead>
          <tbody>
            {data.preview.map((r) => (
              <tr key={r.id}>
                <td>{r.id}</td>
                <td>{fmt(r.actual)}</td>
                <td>{fmt(r.predicted)}</td>
                <td>{fmt(r.predicted - r.actual)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
export function Compare({ data }) {
  return (
    <>
      <section>
        <h3>Cu/H periodic surfaces · ASE EMT</h3>
        <p>
          48 training structures and 12 held-out examples generated with an
          empirical potential. The OC20 checkpoint uses a different target and
          is excluded here.
        </p>
        <table>
          <thead>
            <tr>
              {[
                "Model",
                "Energy MAE",
                "95% interval",
                "Force MAE",
                "Force cosine",
                "Median ms",
              ].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(data.models).map(([name, r]) => (
              <tr key={name}>
                <td>
                  {
                    {
                      Mean: "Mean / zero force",
                      schnet: "SchNet-style",
                      v2: "Periodic V2",
                    }[name]
                  }
                </td>
                <td>{fmt(r.energy_mae)}</td>
                <td>{r.ci95.map((x) => fmt(x)).join(" – ")}</td>
                <td>{fmt(r.force_mae)}</td>
                <td>{fmt(r.cosine)}</td>
                <td>{fmt(r.median_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p>
          Energy in eV, force components in eV/Å. Intervals use 1,000 bootstrap
          resamples of structure errors. The zero-force baseline has no
          direction.
        </p>
        <p>
          V2 has the smallest component error here, but its negative mean cosine
          indicates poor force direction agreement. Neither experimental model
          has been validated for relaxation.
        </p>
        <button onClick={() => download(data)}>Export benchmark</button>
      </section>
      <div className="grid">
        <Chart title="SchNet-style loss" series={[data.models.schnet.loss]} />
        <Chart title="Periodic V2 loss" series={[data.models.v2.loss]} />
      </div>
    </>
  );
}
export function Architecture() {
  return (
    <>
      <section>
        <h3>V1 · Inference pipeline</h3>
        <div className="flow">
          {[
            "Atomic numbers + coordinates",
            "7 Å radius graph",
            "48 radial basis functions",
            "5 residual message layers",
            "Energy sum + vector forces",
          ].map((x, i) => (
            <div key={x}>
              <small>0{i + 1}</small>
              {x}
            </div>
          ))}
        </div>
        <p>
          The energy head sums per-atom contributions before reversing
          normalization. A separate head scales edge directions to predict
          forces. Their consistency with the energy gradient is not guaranteed.
        </p>
      </section>
      <div className="grid">
        <section>
          <h3>Periodic V2</h3>
          <p>
            ASE finds neighboring periodic images. Each message uses the source
            atom and the radial features with a smooth cutoff. Forces come from
            the negative energy gradient.
          </p>
        </section>
        <section>
          <h3>Limits of inference</h3>
          <p>
            V1 omits periodic images. A cell outline is visual context only.
            Small fragments and unseen chemistry may give unreliable values.
            Predictions have no calibrated confidence interval.
          </p>
        </section>
      </div>
    </>
  );
}
