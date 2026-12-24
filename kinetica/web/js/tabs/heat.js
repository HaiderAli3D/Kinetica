// Heat: each motor against its limits, how long it has left, and what each hit put in.
import { el, put, num } from "../util.js";
import { coolButton } from "../ui/actions.js";
import { S, bus, JOINTS, NAMES, hitName, swatch } from "../store.js";
import { H, SPAN } from "../history.js";
import { Plot } from "../plot.js";
import { Split, Rows } from "../ui/split.js";
import { heatColor, heatSteps, heatBar } from "../stage/arm.js";
import { forecast, about } from "../forecast.js";

/** A chart for each motor against its limits, with how long it has left. */
export function heatCharts(key) {
  const plots = JOINTS.map((j, i) => {
    const temp = el("b"), left = el("b"), p = new Plot([{ name: "Winding", color: `var(--${j})` }, { name: "Case", color: `var(--${j})`, dash: true }], {
      title: NAMES[j], range: () => [14, Math.max(S.heat.fault[j] + 10, ...H.heat["w" + i].slice(-400)) + 2], xText: v => v === 0 ? "now" : num(v) + " s",
      levels: [{ y: S.heat.warn, text: "Warm", color: "#e8a93c" }, { y: S.heat.hold, text: "Hot", color: "#f26a1b" }, { y: S.heat.fault[j], text: "Limit", color: "#e0201c" }],
    });
    const what = el("span");
    return { p, temp, left, what, j, i, node: el("div.motor", {}, el("div.top", {}, temp, el("span.unit", {}, "\u00b0C"), el("span.ttl", {}, what, " ", left)), p.node) };
  });
  const grid = el("div.motors"), rows = new Rows(key, grid, 15);
  grid.append(...plots.map(p => rows.add(p.node)));
  let next = 0;
  return { node: grid, step({ now }) {
    if (now < next) return;
    next = now + 0.25;
    const T = H.heat.t, end = S.frame?.t ?? 0, x = [...T.map(t => t - end), 0], view = [-Math.min(SPAN.heat, Math.max(60, end - (T[0] || 0))), 0];
    for (const { p, temp, left, what, j, i } of plots) {
      const w = S.frame.winding[i];
      p.set(x, [[...H.heat["w" + i], w], [...H.heat["c" + i], S.frame.case[i]]], view);
      put(temp, num(w, 1)); temp.style.color = w > heatSteps()[0] + 2 ? "#" + heatColor(w).getHexString() : "";
      const { label, value, hot } = tell(i);
      put(what, label); put(left, value); left.style.color = hot ? "#ff6f66" : "";
    }
  } };
}

const free = [0, 0, 0, 0], LASTS = 1.2;                       // s: when each was last under no such load. A punch is one for a moment only, and does not count
/** s that motor i can go on under the load it is under now, standing still, null: for ever. */
function still(i) {
  const s = S.details?.time_to_limit?.[JOINTS[i]] ?? null;
  if (s === null || S.frame.t < free[i]) free[i] = S.frame.t;
  return s === null || S.frame.t - free[i] < LASTS ? null : s;
}
const timeText = s => s > 3600 ? "over 1 h" : s > 120 ? `${num(s / 60)} min` : `${num(s, s < 10 ? 1 : 0)} s`;

/** Of motor i: how long it has, or how far over it is, in the words of the headline: {s, label, value, hot}. The hits count while
    they come and after them, a load that is held when there is one (hold), and "Never" stands only where nothing is asked of the arm. */
export function tell(i) {
  const over = S.frame.winding[i] - S.heat.fault[JOINTS[i]], P = forecast.left(), hits = P?.all[i], hold = forecast.on ? null : still(i);
  if (over > 0) return { s: 0, label: "Over limit by", value: `${num(Math.max(over, 1))} \u00b0C`, hot: true };
  if (forecast.over[i]) return { s: 0, label: "Peak", value: `${num(forecast.over[i])} \u00b0C`, hot: true };
  if (hold !== null) return { s: hold, label: "Time to limit", value: timeText(hold), hold: true };
  if (P) return { s: hits.s, label: "Time to limit", value: Number.isFinite(hits.s) ? about(hits.s) : "Never" };
  return forecast.on ? { s: null, label: "Time to limit", value: "\u2013" } : { s: Infinity, label: "Time to limit", value: "Never" };
}

/** What each hit put into each motor. {nodes, show()} */
export function heatByHit() {
  const list = el("div.heats");
  const show = () => {
    const top = Math.max(1, ...S.live.map(h => JOINTS.reduce((a, j) => a + h.heat[j], 0)));
    list.replaceChildren(...S.live.slice(0, 30).map(h => {
      const sum = JOINTS.reduce((a, j) => a + h.heat[j], 0);
      return el("p", { title: JOINTS.map(j => `${NAMES[j]} ${num(h.heat[j])} J`).join("\n") }, el("span", {}, hitName(h)), el("u", {}, ...JOINTS.map(j => { const i = el("i"); i.style.cssText = `width:${h.heat[j] / top * 100}%;background:var(--${j})`; return i; })), el("b", {}, num(sum)), el("span.unit", {}, "J"));
    }));
    if (!S.live.length) list.replaceChildren(el("p.none", {}, "No hits yet"));
  };
  bus.on("hits", () => { if (list.isConnected) show(); });
  return { nodes: [el("h4", {}, "Heat by hit"), el("div.keys4", {}, ...JOINTS.map(j => el("span", {}, swatch(j), NAMES[j]))), list], show };
}

export function heatTab() {
  const ramp = el("div.ramp", { title: "Winding temperature, as coloured on the arm" }, el("i"), el("div", {}, ...heatSteps().map(t => el("span", {}, `${t}`)), el("span.unit", {}, "\u00b0C")));
  ramp.firstChild.style.background = heatBar(1);
  const charts = heatCharts("heat.row"), hits = heatByHit(), side = el("aside.heatside", {}, coolButton("button.btn.act"), ramp, ...hits.nodes);
  const node = el("div.tab", {}, new Split("heat", "x", [{ id: "motors", label: "Motor charts", node: charts.node, size: () => null, min: 26, w0: 118, hi: 1.3 },
    { id: "side", label: "Heat by hit", node: side, size: (W, rem) => 29 * rem, min: 17, w0: 28.8, hi: 1.4 }]).node);
  return { node, show: hits.show, step: charts.step };
}
