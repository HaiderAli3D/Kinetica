// Power: where the power goes and what stops it. One figure at the top answers both: a bar split by motor, against the limits.
import { el, put, num, clamp, Calm } from "../util.js";
import { link, get, want, hitData } from "../link.js";
import { S, bus, JOINTS, NAMES, hitOf, hitName, swatch } from "../store.js";
import { hitButton, strikeButtons, punchList } from "../ui/actions.js";
import { powerRows } from "../ui/powerfields.js";
import { MODES, seg } from "../ui/topbar.js";
import { Split } from "../ui/split.js";
import { deepen } from "../history.js";
import { powerDiagram, powerPlots, diagramWidth } from "../tabs/power.js";

const PARTS = [...JOINTS, "idle"], NEED = ["supply.p", "bus.v", ...JOINTS.map(j => `j.${j}.p_elec`)];

/** The lines the supply may not go past, W, and what each is. rated: what it gives for ever. */
function lines(l, v, rated) {
  const out = [];
  if (l.max_power !== null) out.push([l.max_power, "Supply power"]);
  if (l.max_current !== null) out.push([l.max_current * v, "Supply current"]);
  if (l.budget !== null) out.push([l.budget, "Firmware target"]);
  if (l.overload) out.push([rated, "Overload"]);
  return out.sort((a, b) => a[0] - b[0]);
}

function powerBar() {
  const row = label => { const name = el("span.what", {}, label), kw = el("span"), fills = PARTS.map(k => { const i = el("i"); i.style.background = k === "idle" ? "#8a949f" : `var(--${k})`; return i; }), bar = el("u", {}, ...fills); return { name, kw, fills, bar, node: el("div.flow", {}, name, el("b", {}, kw, el("span.unit", {}, "kW")), bar) }; };
  const now = row("Now"), top = row("Last hit"), marks = el("div.marks"), stop = el("b"), stopT = el("span.unit"), low = el("b"), over = el("b"), overBox = el("div.stops", { hidden: true, title: "How long this hit drew more than the firmware aims at. It works the torques out once per control cycle from the speeds it expects, and a blow is quicker" }, el("span", {}, "Above target"), over, el("span.unit", {}, " ms")), key = {};
  const legend = el("div.legend4", {}, ...JOINTS.map(j => el("span", {}, swatch(j), NAMES[j], key[j] = el("b"))), el("span", {}, Object.assign(el("i.sw"), { style: "background:#8a949f" }), "Electronics", key.idle = el("b")));
  const node = el("div.powerbar", {}, now.node, top.node, marks, el("div.under", {}, el("div.stops", { title: "How much of this hit the supply and its limits held back" }, el("span", {}, "Held back by supply"), stop, stopT), el("div.stops", { title: "The lowest the bus went in this hit" }, el("span", {}, "Lowest bus"), low, el("span.unit", {}, " V")), overBox, legend));
  let L = [], most = 1000, peak = null;
  const draw = (r, parts, total) => {
    put(r.kw, num(total / 1000, 2));
    r.fills.forEach((f, i) => { const w = `${clamp(Math.max(parts[i], 0) / most * 100, 0, 100).toFixed(2)}%`; if (f._w !== w) f.style.width = f._w = w; });
  };
  const scale = () => {
    // the two or three lines that stand far off to the right would only squeeze what matters
    const near = L.filter(([w]) => w < Math.max(peak?.total || 0, 600) * 2.5);
    most = Math.max(600, peak?.total || 0, ...near.map(x => x[0])) * 1.12;
    marks.replaceChildren(...near.map(([w, name], i) => { const m = el("div.mark", {}, el("span", {}, name, " ", el("b", {}, num(w / 1000, 2)), el("span.unit", {}, " kW"))); m.style.left = w / most * 100 + "%"; m.style.setProperty("--row", near.length - 1 - i); if (w / most > 0.6) m.classList.add("left"); return m; }));
    node.style.setProperty("--rows", near.length);
    if (!near.length) marks.append(el("div.free", {}, L.length ? "Limit far off" : "No limit"));
  };
  return { node,
    limits(l, v, rated) { L = lines(l, v, rated); scale(); if (peak) draw(top, peak.parts, peak.total); },
    /** The hit at its most powerful moment. null: there is none. */
    hit(h, p) {
      peak = p; scale();
      put(top.name, h ? `${hitName(h)}, peak` : "Last hit");
      draw(top, p ? p.parts : PARTS.map(() => 0), p ? p.total : NaN);
      PARTS.forEach((k, i) => put(key[k], p ? `${num(Math.max(p.parts[i], 0) / 1000, 2)} kW` : ""));
      put(low, num(p ? p.low : NaN, 1)); overBox.hidden = !(p && h.limits.budget); put(over, num(p?.over));
      const back = h ? JOINTS.reduce((a, j) => a + (h.limited_by.joints[j]?.supply || 0), 0) : NaN;
      put(stop, h ? back < 0.005 ? "Nothing" : `${num(back * 100)} %` : "\u2013"); put(stopT, h && back >= 0.005 ? ` of ${h.pressed ? "push" : "punch"}` : "");
    },
    now(parts, total, past) { put(now.name, past ? "At cursor" : "Now"); draw(now, parts, total); },
  };
}

export const power = { id: "power", label: "Power", width: 272, make({ stage, punches }) {
  const mode = seg("seg.small.wide", "Power", MODES, m => link.send("limits", { mode: m }));
  const menu = el("div.menu", {}, hitButton(), ...strikeButtons(), el("h4", {}, "Power"), mode.box, ...powerRows().nodes, el("h4", {}, "Punch"), punchList(punches, true));

  const bar = powerBar(), one = powerDiagram(stage), plots = powerPlots(stage, "powerview.row"), slot = el("div.slot");
  const across = new Split("powerview.x", "x", [{ id: "arm", label: "Arm", node: slot, size: W => Math.min(W * 0.34, W - diagramWidth(across.node.clientHeight)), min: 17 }, { id: "diagram", label: "Diagram", node: one.node, size: () => null, min: 40.5 }]);
  const split = new Split("powerview", "y", [{ id: "top", label: "Diagram", node: across.node, size: () => null, min: 24 }, { id: "plots", label: "Plots", node: plots.node, size: H => H * 0.4, min: 12, w0: 116, hi: 1.3 }]);
  const node = el("div.view.withhead", {}, el("div.headbox", {}, bar.node), split.node);

  let volts = 48, open = false, R = null, shown = null;
  const rated = () => S.power.fields.find(f => f.name === "max_power").suggest;
  const limits = () => { mode.set(S.limits.mode); bar.limits(R ? R.hit.limits : S.limits, volts, rated()); };
  link.on("limits", limits);
  const fetchPower = async () => { try { S.power = await get("/api/power"); volts = S.changed["supply.v_set"] ?? S.labels["supply.v_set"]?.base ?? 48; limits(); } catch { /* the old ones will do */ } };
  link.on("params", () => { if (open) fetchPower(); });

  const peakOf = (d, h) => {
    const P = d.ch["supply.p"], V = d.ch["bus.v"];
    let k = 0, l = 0;
    for (let i = 1; i < P.length; i++) { if (P[i] > P[k]) k = i; if (V[i] < V[l]) l = i; }
    const aim = h.limits.budget ?? Infinity, dt = (d.t[d.t.length - 1] - d.t[0]) / (d.t.length - 1);
    return { over: P.reduce((a, v) => a + (v > aim), 0) * dt * 1000, low: V[l], lowAt: d.t[l], at: d.t[k], total: P[k], parts: [...JOINTS.map(j => d.ch[`j.${j}.p_elec`][k]), S.idle] };
  };
  async function hit() {
    const h = hitOf(S.shown);
    if (!open || R) return;
    if (!h) { shown = null; return bar.hit(null, null); }
    if (!h.ready || shown === h.id) return;
    const id = shown = h.id;
    try { const d = await hitData(id, NEED); if (shown !== id) return; const p = peakOf(d, h); bar.hit(h, p); if (h.saved !== h.id) { deepen(h.t + p.lowAt, { v: p.low }); deepen(h.t + p.at, { p: p.total / 1000 }); } } catch { if (shown === id) shown = null; }
  }
  bus.on("hits", hit);

  const calm = new Calm();
  let next = 0;
  return { menu, node, slot,
    show() { open = true; want("power", true); plots.show(); fetchPower(); hit(); },
    hide() { open = false; want("power", false); },
    replay(r) { R = r; plots.show(); if (r) { shown = r.hit.id; bar.hit(r.hit, peakOf(r.d, r.hit)); } limits(); },
    step(x) {
      one.step(x); plots.step(x);
      if (x.now < next) return;
      next = x.now + 0.05;
      const C = S.details?.channels, val = R ? n => R.value(n) : n => C ? C[n] : 0;
      bar.now([...JOINTS.map(j => val(`j.${j}.p_elec`)), S.idle], R ? val("supply.p") : calm.at("p", S.frame.power, x.now, 15, 10), !!R);
    } };
} };
