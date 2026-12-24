// Power: the one-line diagram with live values on it, and what the bus has done.
import { el, put, num, clamp, Calm } from "../util.js";
import { S, bus, JOINTS, NAMES } from "../store.js";
import { link } from "../link.js";
import { H, SPAN } from "../history.js";
import { Plot } from "../plot.js";
import { Split, Rows } from "../ui/split.js";

const NS = "http://www.w3.org/2000/svg";
function draw(tag, at, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(at)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

/** Boxes and wires. Each value is a text that is written ten times a second. The powers add up: supply = electronics + motors.
    upright: the motors under the supply, for a place that is narrow and high. */
const LEAST = 0.76;              // of the size it is drawn at: smaller, and its words are under 11 px (.oneline in drawer.css)
const SHAPE = { wide: [640, 292], upright: [400, 482] };
/** px that the diagram needs beside something else in a place of this height, to be read whole. */
export const diagramWidth = h => h >= SHAPE.upright[1] * LEAST + 20 ? 0 : SHAPE.wide[0] * LEAST + 26 + (h < SHAPE.wide[1] * LEAST + 20 ? 12 : 0);      // 12: it scrolls
function diagram(upright) {
  const [w0, h0] = SHAPE[upright ? "upright" : "wide"];
  const s = draw("svg", { viewBox: `0 0 ${w0} ${h0}`, class: "oneline" + (upright ? " upright" : ""), role: "img", "aria-label": "Power diagram" }), V = {}, W = {};
  const wire = (k, d) => { const p = W[k] = draw("path", { d, class: "wire" }); s.append(p); };
  const box = (x, y, w, h, title, note) => {
    s.append(draw("rect", { x, y, width: w, height: h, rx: 7, class: "box" }), draw("text", { x: x + 11, y: y + 19, class: "h" }, title));
    if (note) { const t = draw("text", { x: x + w - 11, y: y + 19, class: "u", "text-anchor": "end" }, note); s.append(t); return t; }
  };
  const val = (k, x, y, unit, cls = "v") => {
    const t = draw("text", { x, y, class: cls, "text-anchor": "end" }), n = draw("tspan", {}), u = draw("tspan", { class: "u", dx: 3 }, unit);
    t.append(n, u); s.append(t); V[k] = n;
    return t;
  };
  // where the three small boxes and the motors stand, and how the wires get to them
  const small = upright ? [[210, 8], [210, 56], [210, 104]] : [[8, 138], [8, 186], [8, 234]], motor = i => upright ? [40, 208 + i * 68, 352] : [364, 8 + i * 70, 268];
  if (upright) {
    wire("trunk", "M99 130V174");
    ["idle", "caps", "clamp"].forEach((k, i) => wire(k, `M210 ${small[i][1] + 20}H200V174`));
    JOINTS.forEach((j, i) => wire(j, `M22 184V${motor(i)[1] + 30}H40`));
    s.append(draw("rect", { x: 8, y: 174, width: 384, height: 10, rx: 4, class: "bar" }), draw("text", { x: 392, y: 200, class: "u", "text-anchor": "end" }, "Bus"));
    val("bv", 160, 158, "V");
  } else {
    wire("trunk", "M190 66H276");
    ["idle", "caps", "clamp"].forEach((k, i) => wire(k, `M276 140V${small[i][1] + (i === 2 ? 22 : 20 - 2 * i)}H190`));
    JOINTS.forEach((j, i) => wire(j, `M276 ${38 + i * 70}H364`));
    s.append(draw("rect", { x: 271, y: 14, width: 10, height: 258, rx: 4, class: "bar" }), draw("text", { x: 276, y: 288, class: "u", "text-anchor": "middle" }, "Bus"));
    val("bv", 264, 58, "V");
  }
  V.model = box(8, 8, 182, 122, "Supply", "Ideal");
  val("sv", 96, 52, "V"); val("si", 179, 52, "A"); val("sp", 96, 78, "W"); val("state", 179, 78, "", "s");
  const real = [draw("text", { x: 19, y: 101, class: "u" }, "Average"), draw("text", { x: 19, y: 120, class: "u" }, "Overload"), val("avg", 179, 101, "W", "v2"), val("over", 179, 120, "s", "v2")];
  s.append(real[0], real[1]);
  const [[ex, ey], [cx, cy], [rx, ry]] = small;
  box(ex, ey, 182, 40, "Electronics"); val("idle", ex + 171, ey + 26, "W", "v2");
  box(cx, cy, 182, 40, "Capacitors"); val("caps", cx + 171, cy + 26, "J", "v2");
  box(rx, ry, 182, 48, "Regen clamp"); val("ct", rx + 92, ry + 39, "\u00b0C", "v2"); val("cp", rx + 171, ry + 39, "W", "v2");
  JOINTS.forEach((j, i) => {
    const [x, y, w] = motor(i), r = x + w - 11;
    box(x, y, w, 60, NAMES[j]);
    s.append(draw("rect", { x, y: y + 9, width: 4, height: 42, rx: 2, fill: `var(--${j})` }));
    val(j + "v", x + 84, y + 46, "V", "v2"); val(j + "i", x + w * 0.657, y + 46, "A bus", "v2"); val(j + "p", r, y + 46, "W");
    val(j + "h", r, y + 20, "W heat", "v2");
  });
  return { s, V, W, real };
}

/** The diagram, live or at the replay's cursor. {node, step} */
export function powerDiagram(stage) {
  // drawn both ways; the one that comes out larger in its place is shown. Where neither can be read, one that fits the width scrolls
  const both = [diagram(false), diagram(true)], fit = (k, w, h) => Math.min(w / SHAPE[k][0], h / SHAPE[k][1]);
  let D = both[0], next = 0;
  const one = el("div.one", {}, D.s);
  new ResizeObserver(() => { const w = one.offsetWidth - 24, h = one.offsetHeight - 18, up = fit("upright", w, h), wide = fit("wide", w, h), n = both[+(Math.max(up, wide) < LEAST ? w < SHAPE.wide[0] * LEAST : up > wide * 1.05)]; if (n !== D) { D = n; one.replaceChildren(D.s); next = 0; } }).observe(one);
  const calm = new Calm();                                   // the motors tremble as they hold the arm; the numbers stand still
  const text = (k, v, d) => { const n = D.V[k], t = num(v, d); if (n._t !== t) n.textContent = n._t = t; };
  return { node: one, step({ now }) {
    if (now < next) return;
    next = now + 0.066;
    const R = stage.replay, C = S.details?.channels, val = R ? n => R.value(n) : n => C ? C[n] : NaN;
    const still = (k, v, band, step) => R ? v : calm.at(k, v, now, band, step);
    text("sv", val("supply.v"), 1); text("si", still("si", val("supply.i"), 0.3, 0.1), 1); text("sp", still("sp", val("supply.p"), 12, 1), 0); text("avg", val("supply.p_avg"), 0); text("over", val("supply.overload_timer"), 2);
    text("bv", val("bus.v"), 1); text("caps", val("bus.e_caps"), 1); text("ct", val("clamp.t_resistor"), 0); text("cp", val("clamp.p"), 0);
    const real = R ? R.hit.limits.sag : S.limits.sag;        // a supply with limits of its own is only there when its model is on
    put(D.V.model, real ? "Real" : "Ideal");
    for (const n of D.real) n.style.display = real || (R ? R.hit.limits : S.limits).overload ? "" : "none";
    put(D.V.state, ["OK", "At limit", "Off"][val("supply.state")] ?? "\u2013");
    const idle = val("supply.state") === 2 ? 0 : S.idle;     // the computers and the like: with it the powers add up
    text("idle", idle, 0); flow(D.W.idle, idle / 48);
    flow(D.W.trunk, val("supply.i")); flow(D.W.clamp, val("clamp.i")); flow(D.W.caps, 0);
    for (const j of JOINTS) {
      text(j + "v", val(`j.${j}.v`), 1); text(j + "i", still(j + "i", val(`j.${j}.i_branch`), 0.3, 0.1), 1); text(j + "p", still(j + "p", val(`j.${j}.p_elec`), 12, 1), 0); text(j + "h", still(j + "h", val(`j.${j}.p_cu`) + val(`j.${j}.p_gear`), 8, 1), 0);
      flow(D.W[j], val(`j.${j}.i_branch`));
    }
  } };
}

/** What the bus has done: the last seconds, or the hit that is replayed. key: under which the height of the charts is kept. */
export function powerPlots(stage, key) {
  const xText = v => stage.replay ? `${num(v)} ms` : v === 0 ? "now" : `${num(v)} s`, LINE = "#cdd5dd";
  // the voltage of an ideal supply never moves: the switch for that stands where it is missed
  const sag = el("input.switch", { type: "checkbox", "aria-label": "Voltage sag", onchange: () => link.send("limits", { sag: sag.checked }) }), sags = () => { sag.checked = !!S.limits.sag; };
  link.on("limits", sags); bus.on("ready", sags); sags();
  const plots = {
    v: new Plot([{ name: "", color: LINE }], { xText, title: "Bus voltage", unit: "V", low: true, extra: el("label.onplot", { title: "The real supply and wiring: the voltage falls under load" }, "Voltage sag", sag), range: (u, a, b) => [Math.min(a ?? 47, 47), Math.max(b ?? 49, 49)] }),
    i: new Plot([{ name: "", color: LINE }], { xText, title: "Supply current", unit: "A", span: 5, zero: true }),
    p: new Plot([{ name: "", color: LINE }, { name: "Limit", color: "#7f8994", dash: true }], { xText, title: "Supply power", unit: "kW", span: 0.5, zero: true }),
    clamp: new Plot([{ name: "", color: LINE }], { xText, title: "Regen clamp", unit: "W", span: 20, zero: true }),
    caps: new Plot([{ name: "", color: LINE }], { xText, title: "Capacitors", unit: "J", span: 10, zero: true }),
  };
  const grid = el("div.powerplots"), rows = new Rows(key, grid);
  grid.append(...Object.values(plots).map(p => rows.add(p.node)));
  let next = 0, shown = null;
  const plain = () => { shown = null; for (const p of Object.values(plots)) { p.marks = []; p.cursor = null; p.still = null; } };
  return { node: grid, show: plain, step({ now }) {
    if (now < next) return;
    next = now + 0.066;
    const R = stage.replay, L = (R ? R.hit.limits : S.limits) || {}, aim = L.budget && L.budget <= Math.min(L.max_power ?? Infinity, (L.max_current ?? Infinity) * 48);
    put(plots.p.vals[1].node.childNodes[1], aim ? "Target" : "Limit");
    if (R) {                                             // the hit itself, every quarter of a millisecond
      if (shown !== R) {
        shown = R;
        const x = Array.from(R.d.t, t => t * 1000), c = n => R.d.ch[n], view = [R.start * 1000, R.end * 1000], k = a => Array.from(a, v => v / 1000);
        plots.v.set(x, [c("bus.v")], view); plots.i.set(x, [c("supply.i")], view);
        const cap = R.hit.limits, lim = Math.min(cap.max_power ?? Infinity, cap.budget ?? Infinity);
        plots.p.set(x, [k(c("supply.p")), x.map(() => Number.isFinite(lim) ? lim / 1000 : null)], view);
        plots.clamp.set(x, [c("clamp.p")], view); plots.caps.set(x, [c("bus.e_caps")], view);
        for (const p of Object.values(plots)) { p.marks = [{ x: 0 }]; p.still = (n, d) => d[R.i]; }
      }
      for (const p of Object.values(plots)) p.at(R.t * 1000, true);
      return;
    }
    if (shown) plain();
    const T = H.power.t, end = T[T.length - 1] || 0, x = T.map(t => t - end), view = [-SPAN.power + 1, 0];
    plots.v.set(x, [H.power.v], view); plots.i.set(x, [H.power.i], view); plots.p.set(x, [H.power.p, H.power.cap], view);
    const xs = H.slow.t.map(t => t - end);
    if (xs.length) { plots.clamp.set(xs, [H.slow.clamp], view); plots.caps.set(xs, [H.slow.caps], view); }
  } };
}

export function powerTab({ stage }) {
  const one = powerDiagram(stage), plots = powerPlots(stage, "power.row");
  const node = el("div.tab");
  node.append(new Split("power", "x", [{ id: "diagram", label: "Diagram", node: one.node, size: (W, rem) => Math.max(Math.min(Math.max(59 * rem, diagramWidth(node.clientHeight)), W * 0.62), W * 0.4), min: 30 },
    { id: "plots", label: "Plots", node: plots.node, size: () => null, min: 24, w0: 116, hi: 1.3 }]).node);
  return { node, show: plots.show, step(x) { plots.step(x); one.step(x); } };
}

/** Thicker with more current, another colour when it flows back. */
function flow(w, i) {
  const a = Math.abs(i) || 0, k = `${(1.5 + clamp(Math.sqrt(a) * 1.3, 0, 9)).toFixed(1)}|${a < 0.15 ? "" : i < 0 ? "back" : "on"}`;
  if (w._k === k) return;
  w._k = k;
  const [n, c] = k.split("|");
  w.setAttribute("stroke-width", n);
  w.setAttribute("class", "wire " + c);
}
