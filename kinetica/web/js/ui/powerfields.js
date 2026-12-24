// The limits of Custom power, each a row with a switch and, where it has a size, a slider and a number. Used by the
// Custom card and by the menus of the tabs. A slider that is moved is a limit that is wanted: its switch comes on by itself.
import { el, clamp } from "../util.js";
import { link } from "../link.js";
import { S, bus } from "../store.js";

const HELP = { torque: "Share of each motor's peak torque", max_power: "Most the supply gives", max_current: "Most current from the supply", budget: "What the controller aims to keep the motors at, worked out once per control cycle from the speeds it expects. A blow goes over it for a moment", sag: "The real supply, wiring and regen clamp",
  overload: "The supply trips when it has been over its rating for too long", heat_cutoff: "Torque falls as a motor nears its heat limit" };
const FIELDS = ["torque", "max_power", "max_current", "budget", "sag", "overload", "heat_cutoff"];

// a supply with a limit is a real one, whose voltage falls under load: ask for the limit and both come on. Off again is one click
const REAL = ["max_power", "max_current"];

/** Rows for these limits, which follow what the engine says until off(). */
export function powerRows(names = FIELDS) {
  const rows = names.map(n => row(S.power.fields.find(f => f.name === n))), show = () => { for (const r of rows) r.show(); }, ends = [link.on("limits", show), bus.on("ready", show)];
  show();
  return { nodes: rows.map(r => r.node), off: () => { for (const f of ends) f(); } };
}

function row(f) {
  const now = () => S.limits[f.name];                          // what is in force, whatever the mode
  const sw = el("input.switch", { type: "checkbox", "aria-label": f.label }), node = el("div.row", { title: HELP[f.name] }, el("label", {}, sw, el("span", {}, f.label)));
  if (f.type === "switch") {
    sw.onchange = () => link.send("limits", { [f.name]: sw.checked });
    return { node, show: () => {
      if (now() && !sw.checked && document.activeElement !== sw && node.isConnected) { node.classList.remove("bump"); void node.offsetWidth; node.classList.add("bump"); }       // something else has put it on
      sw.checked = now(); node.classList.toggle("on", sw.checked);
    } };
  }
  const log = f.max / f.min > 100, lo = f.min, hi = f.name === "torque" ? 100 : f.name === "max_current" ? 200 : 8000;
  const to = v => log ? Math.log(v / lo) / Math.log(hi / lo) : (v - lo) / (hi - lo);
  const from = s => { const v = log ? lo * (hi / lo) ** s : lo + s * (hi - lo), k = v < 100 ? 1 : v < 1000 ? 10 : 50; return Math.round(v / k) * k; };
  const slide = el("input", { type: "range", min: 0, max: 1, step: 0.001, "aria-label": f.label });
  const box = el("input.field", { type: "number", min: f.min, max: f.max, step: "any", "aria-label": `${f.label}, ${f.unit}` });
  const set = v => v !== null && v !== undefined && v !== f.off;
  let last = set(now()) ? now() : set(S.custom?.[f.name]) ? S.custom[f.name] : f.name === "torque" ? 60 : f.suggest, sent = 0, wait = null;
  const send = v => {
    last = v;
    clearTimeout(wait);
    const real = REAL.includes(f.name) && !set(now()) && !S.limits.sag && v !== f.off;
    const go = () => { sent = performance.now(); link.send("limits", { [f.name]: v, ...(real ? { sag: true } : {}) }); };
    performance.now() - sent > 60 ? go() : wait = setTimeout(go, 60);
  };
  const paint = () => slide.style.setProperty("--at", slide.value * 100 + "%");
  slide.oninput = () => { const v = clamp(from(+slide.value), f.min, f.max); box.value = v; paint(); node.classList.add("on"); sw.checked = true; send(v); };
  const show = () => {
    const v = now(), on = set(v);
    if (on) last = v;
    if (document.activeElement !== slide || !on) { sw.checked = on; node.classList.toggle("on", on); }
    if (document.activeElement !== slide) { slide.value = clamp(to(on ? v : last), 0, 1); paint(); }
    if (document.activeElement !== box) box.value = +(on ? v : last).toFixed(1);
  };
  box.onchange = () => { const v = parseFloat(box.value); Number.isFinite(v) ? send(clamp(v, f.min, f.max)) : show(); };
  sw.onchange = () => sw.checked ? send(last) : link.send("limits", { [f.name]: f.off });
  node.append(el("span.num", {}, box, el("span.unit", {}, f.unit)), slide);
  return { node, show };
}
