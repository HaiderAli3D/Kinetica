// Heat: how long the arm can go on. The arm with its heat on it, a chart for each motor, and Repeat to find out.
import { el, put, num, flip } from "../util.js";
import { want } from "../link.js";
import { S, bus, JOINTS, NAMES, keep, swatch } from "../store.js";
import { coolButton } from "../ui/actions.js";
import { powerRows } from "../ui/powerfields.js";
import { Split } from "../ui/split.js";
import { heatCharts, heatByHit, tell } from "../tabs/heat.js";
import { heatColor } from "../stage/arm.js";
import { R as run, start, stop } from "../repeat.js";
import { forecast } from "../forecast.js";

/** One answer for the whole arm: how long, how many hits, and the hottest it has been. What went over the limit is told until
    the motors are cooled or another run begins: a run that was too much never looks like one that was not. */
function headline() {
  const fig = (label, cls, title) => { const v = el("b" + cls), why = el("span.why"); return { v, why, node: el("div.fig", { title }, el("span", {}, label), v, why) }; };
  const time = fig("Time to limit", ".answer", "At the pace of the last hits, or under the load that is held"), hits = fig("Hits to limit", "", "Worked out from how the last hits warmed the motors"), hot = fig("Hottest so far", "", "Since the motors were last cooled");
  const joint = (n, i, text) => { if (n._k !== i + text) { n._k = i + text; n._t = null; n.replaceChildren(swatch(JOINTS[i]), NAMES[JOINTS[i]] + text); } };
  return { node: el("div.headline", {}, time.node, hits.node, hot.node), step() {
    const W = S.frame.winding, F = forecast, T = JOINTS.map((j, i) => tell(i)), P = F.left(), over = F.passed, first = T.reduce((a, t, i) => (t.s ?? Infinity) < (T[a].s ?? Infinity) ? i : a, 0), top = F.most.indexOf(Math.max(...F.most));
    const says = (f, value, why, red) => { put(f.v, value); if (Array.isArray(why)) joint(f.why, ...why); else { put(f.why, why); f.why._k = null; } flip(f.v, "hot", red); };
    const every = F.done.length ? `, every ${num(F.every, F.every < 10 ? 1 : 0)} s` : "", to = run.on && run.times ? run.times - run.done : 0;
    if (over) {
      says(time, "Over limit", [over.i, over.hit ? `, from hit ${over.hit}` : ""], true);
      says(hits, over.hit ? num(over.hit) : "\u2013", over.hit ? `of ${num(F.count)} thrown` : "", !!over.hit);
    } else {
      const s = T[first].s;
      says(time, T[first].value, s === null ? "measuring" : Number.isFinite(s) ? [first, F.on || !P || T[first].hold ? " first" : " first" + every] : P ? `at this pace${every}` : S.frame.contact ? "at this load" : "at rest");
      // a run that will go past it says so before it does
      says(hits, !P ? "\u2013" : P.hits === Infinity ? "Never" : `about ${num(P.hits)}`, to ? `${num(to)} to go` : P ? "at this pace" : F.on ? "measuring" : "", !!P && to > P.hits);
    }
    says(hot, `${num(F.most[top] || W[top])} \u00b0C`, [top, `, now ${num(W[top])} \u00b0C`], F.most[top] > S.heat.fault[JOINTS[top]]);
    if (!hot.v._hot) hot.v.style.color = F.most[top] > 62 ? "#" + heatColor(F.most[top]).getHexString() : ""; else hot.v.style.color = "";
  } };
}

/** The ordinary hit again and again, to see how hot it gets. */
function repeatBox(punches) {
  const last = { what: "hit", every: 2, times: 20, ...S.ui.repeat };
  const what = el("select.field", { "aria-label": "What to throw" }, el("option", { value: "hit" }, "Hit pad"), ...[...S.held, ...punches].map(p => el("option", { value: p.name }, p.label)));
  what.value = last.what; if (!what.value) what.value = "hit";
  const number = (v, lo, hi, step, label) => { const i = el("input.field", { type: "number", min: lo, max: hi, step, value: v, "aria-label": label }); i.onchange = () => { const x = parseFloat(i.value); i.value = Number.isFinite(x) ? Math.min(Math.max(x, lo), hi) : v; }; i.onkeydown = e => { if (e.key === "Enter") i.blur(); }; return i; };
  const every = number(last.every, 0.5, 120, 0.5, "Seconds from one to the next"), times = number(last.times, 1, 999, 1, "How many times");
  const go = el("button.btn.act.big", { type: "button", onclick: () => {
    if (run.on) return stop();
    const r = { what: what.value, every: +every.value, times: Math.round(+times.value) };
    keep({ repeat: r }); start(r);
  } }), count = el("b"), fill = el("i");
  const show = () => {
    put(go, run.on ? "Stop" : "Start"); go.classList.toggle("act", !run.on);
    put(count, run.done ? `${run.done} of ${run.times}` : ""); fill.style.width = `${run.times ? run.done / run.times * 100 : 0}%`;
    for (const n of [what, every, times]) n.disabled = run.on;
  };
  bus.on("repeat", show); show();
  return [el("h4", {}, "Repeat", count), what, el("div.pair", {}, el("label.q", {}, "Every, s", every), el("label.q", {}, "Times", times)), el("u.progress", {}, fill), go];
}

export const heat = { id: "heat", label: "Heat", width: 212, make({ stage, punches }) {
  const menu = el("div.menu", {}, coolButton("button.btn.act.big.cool"), ...repeatBox(punches), el("h4", {}, "Limit"), ...powerRows(["heat_cutoff"]).nodes);
  const charts = heatCharts("heatview.row"), hits = heatByHit(), head = headline(), slot = el("div.slot");
  const right = new Split("heatview.y", "y", [{ id: "charts", label: "Motor charts", node: charts.node, size: () => null, min: 20, w0: 74, hi: 1.4 }, { id: "hits", label: "Heat by hit", node: el("aside.heatside.flat", {}, ...hits.nodes), size: (H, rem) => Math.min(22 * rem, H * 0.28), min: 9, w0: 60, hi: 1.3 }]);
  const split = new Split("heatview", "x", [{ id: "arm", label: "Arm", node: slot, size: W => W * 0.42, min: 22 }, { id: "right", label: "Charts", node: el("div.withhead", {}, el("div.headbox", {}, head.node), right.node), size: () => null, min: 40 }]);
  let next = 0;
  return { menu, node: el("div.view", {}, split.node), slot,
    show() { want("heat", true); stage.toLive(); stage.box.classList.add("bigtags"); hits.show(); },
    hide() { want("heat", false); stage.box.classList.remove("bigtags"); },
    step(x) { charts.step(x); if (x.now < next) return; next = x.now + 0.2; head.step(); } };
} };
