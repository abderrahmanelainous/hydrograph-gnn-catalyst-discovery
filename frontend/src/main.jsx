import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Atom,
  Blocks,
  LayoutDashboard,
  FlaskConical,
  ChartSpline,
  GitCompare,
  History,
  Network,
  Download,
  ArrowUpRight,
  ChevronRight,
} from "lucide-react";
import Viewer from "./Viewer";
import {
  Chart,
  Evaluation,
  Compare,
  Architecture,
  download,
  fmt,
} from "./Research";
import "./styles.css";
const pages = [
  "Overview",
  "Structure explorer",
  "Screening",
  "Evaluation",
  "Benchmarks",
  "History",
  "Architecture",
];
const icons = [
  LayoutDashboard,
  Blocks,
  FlaskConical,
  ChartSpline,
  GitCompare,
  History,
  Network,
];
const keys = ["surface", "hydrogen", "copper-h"];
async function api(path, body) {
  const file = body instanceof FormData;
  const res = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          body: file ? body : JSON.stringify(body),
          headers: file ? {} : { "Content-Type": "application/json" },
        }
      : {},
  );
  const data = await res.json();
  if (!res.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : "Check the input format and size.",
    );
  return data;
}
function File({ change }) {
  return (
    <input
      aria-label="Structure file"
      type="file"
      accept=".xyz,.extxyz,.cif,.traj"
      onChange={(e) => change(e.target.files[0])}
    />
  );
}
function App() {
  const [page, go] = useState(0),
    [db, load] = useState(null),
    [r, show] = useState(null),
    [error, fail] = useState(""),
    [busy, wait] = useState(false),
    [history, save] = useState(() =>
      JSON.parse(localStorage.getItem("hydrograph-v1") || "[]"),
    ),
    [txt, edit] = useState(""),
    [single, file] = useState(null),
    [inputs, update] = useState([]),
    [screen, setScreen] = useState(null),
    [query, search] = useState(""),
    [mode, switchMode] = useState(false),
    [files, setFiles] = useState({});
  function navigate(n) {
    if (n !== page) {
      file(null);
      setFiles({});
    }
    go(n);
    fail("");
    window.scrollTo(0, 0);
  }
  useEffect(() => {
    (async () => {
      const [health, research, examples] = await Promise.all(
        ["health", "research", "examples"].map((p) => api(p)),
      );
      if (!health.ok) throw Error("Checkpoint unavailable");
      const text = examples["copper-h"];
      edit(text);
      update(keys.map((k) => examples[k]));
      show(
        await api("predict/xyz", { xyz_text: text, name: "Copper (111) + H" }),
      );
      load({ ...research, health, examples });
    })().catch((e) => fail(e.message));
  }, []);
  if (!db)
    return <section role="status">{error || "Loading HydroGraph…"}</section>;
  const h = db.training.history;
  function remember(item) {
    const rows = [
      { ...item, time: new Date().toISOString() },
      ...history,
    ].slice(0, 25);
    save(rows);
    try {
      localStorage.setItem("hydrograph-v1", JSON.stringify(rows));
    } catch {
      fail("Storage full. Export this result before leaving.");
    }
  }
  async function run(triple) {
    fail("");
    wait(true);
    try {
      let body, path;
      if (triple) {
        path = "adsorption/";
        if (mode) {
          body = new FormData();
          ["clean_surface", "adsorbate", "adsorbed_surface"].forEach((k, i) => {
            if (!files[i]) throw Error("Choose all three files.");
            body.append(k, files[i]);
          });
        } else
          body = {
            clean_surface_xyz: inputs[0],
            adsorbate_xyz: inputs[1],
            adsorbed_surface_xyz: inputs[2],
          };
      } else {
        path = "predict/";
        if (mode) {
          if (!single) throw Error("Choose a structure file.");
          body = new FormData();
          body.append("file", single);
        } else
          body = {
            xyz_text: txt,
            name: "XYZ · " + txt.split("\n")[0] + " atoms",
          };
      }
      const res = await api(path + (mode ? "upload" : "xyz"), body);
      if (triple) {
        setScreen(res);
        remember({ id: "Three-structure review", screen: res });
      } else {
        show(res);
        remember({ id: res.id, result: res });
      }
    } catch (e) {
      fail(e.message);
    } finally {
      wait(false);
    }
  }
  const viewer = (
    <section className="viewer">
      <div className="row">
        <h3>{r.id}</h3>
        <button aria-label="Export prediction" onClick={() => download(r)}>
          <Download /> JSON
        </button>
      </div>
      <Viewer key={JSON.stringify(r)} result={r} />
    </section>
  );
  const stats = (
    <section>
      <h3>V1 prediction</h3>
      {[
        ["Atoms", r.natoms],
        ["Energy", fmt(r.energy_eV, 4) + " eV"],
        ["Mean |F|", fmt(r.force_summary.mean_eV_A, 4) + " eV/Å"],
        ["Peak |F|", fmt(r.force_summary.max_eV_A, 4) + " eV/Å"],
      ].map(([k, v]) => (
        <div key={k} className="datum row">
          {k}
          <b>{v}</b>
        </div>
      ))}
      <p>
        {r.warnings.join(" ")} {r.note}
      </p>
    </section>
  );
  const tabs = (
    <div className="tabs">
      {["Paste XYZ", "Upload files"].map((t, i) => (
        <button
          key={t}
          className={i === +mode ? "active" : ""}
          onClick={() => {
            if (mode !== !!i) {
              file(null);
              setFiles({});
            }
            switchMode(!!i);
            fail("");
            setScreen(null);
          }}
        >
          {t}
        </button>
      ))}
    </div>
  );
  return (
    <div className="shell">
      <aside>
        <strong>
          <Atom />
          HydroGraph
        </strong>
        <small>Workspace</small>
        <nav>
          {pages.map((n, i) => {
            const Icon = icons[i];
            return (
              <button
                key={n}
                className={page === i ? "active" : ""}
                onClick={() => navigate(i)}
              >
                <Icon />
                {n}
              </button>
            );
          })}
        </nav>
        <footer>
          OC20 · S2EF
          <br />
          Research workspace
        </footer>
      </aside>
      <main>
        <header className="row">
          <span>
            Laboratory <ChevronRight /> {pages[page]}
          </span>
          <span className="status">
            <i />
            V1 ready · {db.health.device.toUpperCase()}
          </span>
        </header>
        <div className="wrap">
          <div className="row title">
            <div>
              <small>HydroGraph / 0{page + 1}</small>
              <h1>{page === 0 ? "Catalyst laboratory" : pages[page]}</h1>
            </div>
            {page === 0 && (
              <button className="primary" onClick={() => navigate(1)}>
                Explore structure <ArrowUpRight />
              </button>
            )}
          </div>
          {error && <p role="alert">{error}</p>}
          {page === 0 && (
            <>
              <div className="metrics">
                {[
                  ["Validation energy MAE", fmt(h.val_energy_mae.at(-1)), "eV"],
                  [
                    "Force component MAE",
                    fmt(h.val_force_mae.at(-1), 5),
                    "eV/Å",
                  ],
                  ["Training structures", "200,000", ""],
                  [
                    "Parameters",
                    db.training.parameters.toLocaleString("en-US"),
                    "",
                  ],
                ].map(([k, v, u]) => (
                  <section key={k}>
                    {k}
                    <div>
                      {v} <em>{u}</em>
                    </div>
                  </section>
                ))}
              </div>
              <div className="grid wide">
                {viewer}
                <div>
                  {stats}
                  <section>
                    <h3>Inspect the evidence</h3>
                    <p>
                      Explore 15 epochs of training and 20,000 validation
                      structures.
                    </p>
                    <button onClick={() => navigate(3)}>
                      View evaluation <ChevronRight />
                    </button>
                  </section>
                </div>
              </div>
            </>
          )}
          {page === 1 && (
            <>
              <div className="grid wide">
                {viewer}
                <section>
                  <h3>Input structure</h3>
                  {tabs}
                  {mode ? (
                    <File change={file} />
                  ) : (
                    <textarea
                      aria-label="XYZ structure"
                      value={txt}
                      onChange={(e) => edit(e.target.value)}
                    />
                  )}
                  <p>
                    One frame · Up to 256 atoms · XYZ, EXTXYZ, CIF or TRAJ.
                    Results update after a successful run.
                  </p>
                  <button
                    disabled={busy}
                    className="primary"
                    onClick={() => run(false)}
                  >
                    {busy ? "Running…" : "Run prediction"}
                  </button>
                </section>
              </div>
              {stats}
              <section>
                <h3>Coordinates (Å) and forces (eV/Å)</h3>
                <table>
                  <thead>
                    <tr>
                      {["Atom", "x", "y", "z", "Fx", "Fy", "Fz"].map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {r.atoms.map((a) => (
                      <tr key={a.index}>
                        <td>
                          {a.element} {a.index + 1}
                        </td>
                        {["x", "y", "coord_z", "fx", "fy", "fz"].map((k) => (
                          <td key={k}>{fmt(a[k], 4)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            </>
          )}
          {page === 2 && (
            <>
              <section>
                <h3>Three-structure review</h3>
                <p>
                  Check composition and cell consistency before inspecting model
                  outputs. OC20 reference energies cannot establish hydrogen
                  binding from this subtraction.
                </p>
                {tabs}
                <div className="triple">
                  {["Clean surface", "Adsorbate", "Combined structure"].map(
                    (name, i) => (
                      <div key={i}>
                        <h4>{name}</h4>
                        {mode ? (
                          <File
                            change={(v) => {
                              setFiles({ ...files, [i]: v });
                              setScreen(null);
                            }}
                          />
                        ) : (
                          <textarea
                            aria-label={name}
                            value={inputs[i]}
                            onChange={(e) => {
                              update(
                                inputs.map((x, j) =>
                                  i === j ? e.target.value : x,
                                ),
                              );
                              setScreen(null);
                            }}
                          />
                        )}
                      </div>
                    ),
                  )}
                </div>
                <button
                  disabled={busy}
                  className="primary"
                  onClick={() => run(true)}
                >
                  Check structures
                </button>
              </section>
              {screen && (
                <section>
                  <h3>Reference check</h3>
                  <p>{screen.note}</p>
                  {screen.structures.map((v, i) => (
                    <div className="row datum" key={i}>
                      {v.id} · {fmt(v.energy_eV)} eV
                      <button
                        onClick={() => {
                          show(v);
                          navigate(1);
                        }}
                      >
                        Inspect
                      </button>
                    </div>
                  ))}
                  <button onClick={() => download(screen)}>
                    Export review
                  </button>
                </section>
              )}
            </>
          )}
          {page === 3 && <Evaluation data={db.training} />}
          {page === 4 && <Compare data={db.benchmark} />}
          {page === 5 && (
            <section>
              <h3>Local runs</h3>
              <p>
                The last 25 runs are stored in this browser. Opening a result
                changes the viewer only.
              </p>
              <input
                placeholder="Search by name"
                value={query}
                onChange={(e) => search(e.target.value)}
              />
              {!history.length && (
                <p>Run a prediction to save your first structure.</p>
              )}
              {history
                .filter((x) => x.id.toLowerCase().includes(query.toLowerCase()))
                .map((x) => (
                  <div className="row datum" key={x.time}>
                    <span>
                      {x.id} · {new Date(x.time).toLocaleString()}
                    </span>
                    <button
                      onClick={() => {
                        if (x.screen) {
                          setScreen(x.screen);
                          navigate(2);
                        } else {
                          show(x.result);
                          navigate(1);
                        }
                      }}
                    >
                      Open
                    </button>
                    <button onClick={() => download(x)}>JSON</button>
                  </div>
                ))}
              {history.length > 0 && (
                <button
                  onClick={() => {
                    if (confirm("Clear all saved runs?")) {
                      save([]);
                      localStorage.removeItem("hydrograph-v1");
                    }
                  }}
                >
                  Clear history
                </button>
              )}
            </section>
          )}
          {page === 6 && <Architecture />}
        </div>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
