import React, { useRef, useState } from "react";
import { Vector3, Euler } from "three";
import { RotateCcw, Plus, Minus } from "lucide-react";
const colors = {
  Cu: "#ea9059",
  H: "#65e1c9",
  O: "#fd665b",
  Pt: "#b7c4d4",
  C: "#777f99",
  N: "#5b9eff",
  Ni: "#9cdc96",
  S: "#fdcc5b",
  Au: "#efb23b",
};
const color = (e) =>
  colors[e] || "hsl(" + ((e.charCodeAt(0) * 53) % 360) + " 64% 68%)";
const init = [-1.02, 0.14, -0.35, 1];
export default function Viewer({ result }) {
  const [camera, set] = useState(init),
    drag = useRef(null),
    [selected, select] = useState([]),
    [flags, toggle] = useState({ Neighbors: true, Forces: false, Cell: false });
  const points = result.atoms.map((a) => new Vector3(a.x, a.y, a.coord_z));
  const center = points
    .reduce((a, v) => a.add(v), new Vector3())
    .divideScalar(points.length);
  const scale =
    (132 * camera[3]) / Math.max(1, ...points.map((p) => p.distanceTo(center)));
  const rotation = new Euler(...camera.slice(0, 3), "ZXY");
  function project(p) {
    const v = p.clone().sub(center).applyEuler(rotation).multiplyScalar(scale);
    return [240 + v.x, 160 - v.y, v.z];
  }
  const ps = points.map(project);
  const lines = [];
  function line(a, b, key, cell = false) {
    return (
      <line
        key={key}
        x1={a[0]}
        y1={a[1]}
        x2={b[0]}
        y2={b[1]}
        stroke={cell ? "#8ef4ce" : "#afbbca"}
        strokeDasharray={cell ? "4 3" : ""}
        strokeWidth={cell ? 1 : 2}
        opacity=".53"
      />
    );
  }
  if (flags.Cell) {
    const corners = Array.from({ length: 8 }, (_, i) =>
      project(
        result.cell.reduce(
          (v, c, j) => (i & (1 << j) ? v.add(new Vector3(...c)) : v),
          new Vector3(),
        ),
      ),
    );
    corners.forEach((a, i) =>
      [1, 2, 4].forEach((j) => {
        if (!(i & j)) lines.push(line(a, corners[i + j], "cell" + i + j, true));
      }),
    );
  }
  if (flags.Neighbors)
    points.forEach((p, i) => {
      for (let j = 0; j < i; j++)
        if (p.distanceTo(points[j]) < 3)
          lines.push(line(ps[i], ps[j], i + "-" + j));
    });
  function zoom(v) {
    set((c) => [...c.slice(0, 3), Math.min(5, Math.max(0.22, c[3] * v))]);
  }
  const chosen = selected
    .map((i) => result.atoms[i].element + " " + (i + 1))
    .join(" → ");
  return (
    <>
      <div className="stage">
        <svg
          aria-label="Rotatable atomic structure"
          viewBox="0 0 480 320"
          onPointerDown={(e) => {
            drag.current = [e.clientX, e.clientY, camera];
          }}
          onPointerMove={(e) => {
            if (!drag.current || (!e.buttons && e.pointerType === "mouse"))
              return;
            let [x, y, c] = drag.current;
            set([
              c[0] - (e.clientY - y) * 0.012,
              c[1] + (e.clientX - x) * 0.012,
              c[2],
              c[3],
            ]);
          }}
          onPointerUp={() => (drag.current = null)}
          onPointerLeave={() => (drag.current = null)}
        >
          <defs>
            {result.elements.map((e) => (
              <radialGradient key={e} id={"g" + e} cx=".32" cy=".25" r=".78">
                <stop stopColor="#fff" />
                <stop offset=".38" stopColor={color(e)} />
                <stop offset=".85" stopColor={color(e)} />
                <stop offset="1" stopColor="#243642" />
              </radialGradient>
            ))}
            <marker
              id="arrow"
              markerWidth="5"
              markerHeight="5"
              refX="4"
              refY="2.5"
              orient="auto"
            >
              <path d="M0 0L5 2.5L0 5Z" fill="#b2ffe3" />
            </marker>
          </defs>
          {lines}
          {result.atoms
            .slice()
            .sort((a, b) => ps[a.index][2] - ps[b.index][2])
            .map((a) => {
              const i = a.index,
                [x, y] = ps[i],
                r =
                  Math.min(30, Math.max(5, scale * 0.65)) *
                  (a.element === "H" ? 0.65 : 1);
              return (
                <circle
                  key={i}
                  cx={x}
                  cy={y}
                  r={r}
                  stroke={selected.includes(i) ? "white" : "#ffffff36"}
                  strokeWidth={selected.includes(i) ? 2 : 0.65}
                  fill={"url(#g" + a.element + ")"}
                  onClick={() =>
                    select((s) =>
                      s.includes(i)
                        ? s.filter((j) => j !== i)
                        : [...s.slice(-1), i],
                    )
                  }
                >
                  <title>
                    {a.element} {i + 1}
                  </title>
                </circle>
              );
            })}
          {flags.Forces &&
            result.atoms.map((a, i) => {
              const v = new Vector3(a.fx, a.fy, a.fz);
              if (v.length() < 1e-8) return null;
              const [x, y] = project(
                points[i]
                  .clone()
                  .addScaledVector(
                    v,
                    1.6 / Math.max(0.00001, result.force_summary.max_eV_A),
                  ),
              );
              return (
                <line
                  key={i}
                  x1={ps[i][0]}
                  y1={ps[i][1]}
                  x2={x}
                  y2={y}
                  stroke="#b2ffe3"
                  strokeWidth="1.6"
                  markerEnd="url(#arrow)"
                />
              );
            })}
        </svg>
        <div className="zoom">
          <button aria-label="Zoom in" onClick={() => zoom(1.2)}>
            <Plus />
          </button>
          <button aria-label="Zoom out" onClick={() => zoom(0.83)}>
            <Minus />
          </button>
          <button
            aria-label="Reset view"
            onClick={() => {
              set(init);
              select([]);
            }}
          >
            <RotateCcw />
          </button>
        </div>
        <div className="legend">
          {result.elements.map((e) => (
            <span key={e}>
              <i style={{ background: color(e) }} />
              {e} × {result.composition[e]}
            </span>
          ))}
        </div>
        <div className="hint">
          {chosen || "Drag to rotate · Select two atoms"}{" "}
          {selected.length === 2 &&
            points[selected[0]].distanceTo(points[selected[1]]).toFixed(3) +
              " Å"}
        </div>
      </div>
      <div className="row switches">
        {Object.entries(flags).map(([k, on]) => (
          <label key={k}>
            <input
              type="checkbox"
              checked={on}
              onChange={() => toggle({ ...flags, [k]: !on })}
            />
            {k}
          </label>
        ))}
        <small title="Direct distances, without periodic images. Force arrows are scaled to the largest force.">
          Links &lt; 3 Å
        </small>
      </div>
    </>
  );
}
