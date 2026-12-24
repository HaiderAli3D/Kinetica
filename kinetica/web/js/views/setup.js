// Setup: change a value and feel it. The table is the page; beside it the arm is made again as the value changes, and under
// the arm stands what the next hit is worked out to give, before the change and after it.
import { el, put, num, flip } from "../util.js";
import { link } from "../link.js";
import { S, bus, forceIn, hitName } from "../store.js";
import { R as run, start, stop } from "../repeat.js";
import { hitButton } from "../ui/actions.js";
import { padParts } from "../ui/padcard.js";
import { Split } from "../ui/split.js";
import { settingsParts, fistChoice } from "../tabs/settings.js";

/** The forecast of a hit on the middle of the pad: as it was before the last change, and as it is. */
function effect() {
  const was = el("b"), now = el("b"), by = el("b.by"), what = el("span.what"), rows = el("div.before", {}, el("span", {}, "Before"), was, el("span", {}, "Next hit"), el("span.now", {}, now, by));
  let old = null, held = null, since = 0, waits = false;
  return { node: el("div.effect", { title: "What a hit on the middle of the pad is worked out to give" }, what, rows, hitButton({ bare: true })),
    /** Something is about to change. */
    change(name) { if (held !== null) old = held; held = null; waits = true; put(what, name); },
    /** Another pad, another hit: nothing to compare with. */
    fresh() { old = null; put(what, ""); },
    step(t) {
      const f = S.frame, e = f.expect;
      // the old plan is told for a moment more after a change: the new one comes when the arm has been made again
      if (Number.isFinite(e) && !(waits && old !== null && Math.abs(e - old.n) < 1e-6 && t - since < 0.6)) { held = { n: e, d: f.expect_depth }; waits = false; } else if (!waits) since = t;
      const say = v => v ? forceIn(v.n, v.d, true) : "\u2013", d = old && held ? held.n - old.n : null, share = d === null ? 0 : Math.abs(d) / old.n;
      flip(rows, "one", !old);
      put(was, say(old)); put(now, f.tooFar ? "out of reach" : say(held));
      put(by, d === null || f.tooFar ? "" : Math.abs(d) < 5 ? "Same" : `${d > 0 ? "+" : "\u2212"}${num(share * 100, share < 0.1 ? 1 : 0)} %`);
    } };
}

/** What each punch gave with the one fist and with the other, the last of each: thrown by hand, or all the punches at once. */
function byFist() {
  const cell = () => { const force = el("b"), depth = el("small"); return { force, depth, node: el("td", {}, force, depth) }; };
  const rows = ["Hit pad", ...S.held.map(p => p.label), ...S.punches.map(p => p.label)].map(label => ({ label, cells: S.fists.map(cell) }));
  const all = el("button.btn.small", { type: "button", title: `${S.punches.map(p => p.label).join(", ")}, with the fist that is on`, onclick: () => run.on ? stop() : start({ what: "all", every: 1.6, times: S.punches.length }) }, "Throw every punch");
  const node = el("div.byfist", {}, el("table.dense", {}, el("thead", {}, el("tr", {}, el("th.l", {}, "Last with"), ...S.fists.map(f => el("th", {}, f.label.replace(/ fist$/i, ""))))),
    el("tbody", {}, ...rows.map(r => el("tr", {}, el("td.l", {}, r.label), ...r.cells.map(c => c.node))))), all);
  const show = () => {
    const mode = S.limits.mode;                              // two power modes are not to be compared here
    for (const { label, cells } of rows) S.fists.forEach((f, i) => {
      const h = S.live.find(x => (x.params_changed?.["fist.fitted"] ?? S.fists[0].name) === f.name && x.limits.mode === mode && hitName(x).replace(/ \d+$/, "") === label), c = cells[i];
      put(c.force, h ? `${num(h.force)} N` : "\u2013"); put(c.depth, h ? `${num(h.depth * 1000)} mm` : "");
      c.node.title = h ? forceIn(h.force, h.depth) : "";
    });
    put(all, run.on ? "Stop" : "Throw every punch");
  };
  bus.on("hits", show); bus.on("repeat", show); link.on("limits", show); show();
  return node;
}

export const setup = { id: "setup", label: "Setup", width: 232, make({ stage }) {
  const E = effect(), F = byFist(), P = settingsParts({ first: "motor.pitch", key: "setup", onChange: k => E.change(k ? S.labels[k]?.label || k : "Several settings"), cols: [[22, 13], [12, 8], [6, 5.8], [11, 11.6], [null, 9, 70], [8.8, 5]] }), pad = padParts(stage), slot = el("div.slot");
  const menu = el("div.menu.setupmenu", {}, P.search, el("div.pair", {}, P.changed, P.all), P.preset, el("h4", {}, "Groups"), P.groups, el("h4", {}, "Fist"), fistChoice(), el("h4", {}, "Rotor inertia", el("span", {}, "kg\u00b7m\u00b2")), P.rotor, el("h4", {}, "Printed parts"), P.infill, el("h4", {}, "Pad"), pad.place, pad.angle, pad.end);
  const right = new Split("setupview.y", "y", [{ id: "arm", label: "Arm", node: slot, size: () => null, min: 22 }, { id: "effect", label: "Next hit", node: el("div.effects", {}, E.node, F), size: (H, rem) => Math.min(45 * rem, H * 0.52), min: 11, w0: 40, hi: 1.4 }]);
  const split = new Split("setupview", "x", [{ id: "table", label: "Settings", node: P.table, size: () => null, min: 34, w0: 92, hi: 1.35 }, { id: "right", label: "Arm", node: right.node, size: W => W * 0.36, min: 26 }]);
  link.on("pad", pad.show);
  link.on("fist", m => E.change(S.fists.find(f => f.name === m.fist)?.label || "Fist"));
  // the power is one of the things that can be changed and felt too
  const where = p => JSON.stringify([p.kind, p.pos, p.normal]), power = l => JSON.stringify({ ...l, mode: 0 });
  let stood = where(S.pad), fed = power(S.limits);
  link.on("pad", m => { const w = where(m.pad); if (w !== stood) E.fresh(); stood = w; });
  link.on("limits", m => { const w = power(m.limits); if (w !== fed) E.change("Power"); fed = w; });
  let next = 0;
  return { menu, node: el("div.view.setupview", {}, split.node), slot, go: P.go, show() { stage.toLive(); P.show(); pad.show(); },
    step({ now }) { if (now < next) return; next = now + 0.1; E.step(now); } };
} };
