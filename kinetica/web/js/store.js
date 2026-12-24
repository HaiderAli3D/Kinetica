// What the window knows, and what it remembers between launches (kept by the server under "ui").
import { Bus, cap, el, num, svg, shown, shownUnit } from "./util.js";
import { post } from "./link.js";

export const JOINTS = ["pitch", "abduction", "rotation", "elbow"];
/** What each joint does, in the words of a body. */
export const DOES = { pitch: "Shoulder, forwards and back", abduction: "Shoulder, out to the side", rotation: "Upper arm roll", elbow: "Elbow bend" };
export const PADLOCK = { on: '<rect x="5" y="11" width="14" height="10" rx="2" fill="currentColor"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>', off: '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 7.500-2"/>' };
/** With one of these locked the elbow has nowhere to swing while the fist stays. */
export const swings = () => !["pitch", "abduction", "rotation"].some(j => j in S.locks);
export const NAMES = { pitch: "Pitch", abduction: "Abduction", rotation: "Rotation", elbow: "Elbow" };
// what can hold a joint back. One grey for all of them, so that a colour always means a joint or heat
export const LIMIT = {
  none: { word: "FREE", icon: "", title: "" },
  torque: { word: "TORQUE", icon: '<path d="M19.500 12.500a7.500 7.500 0 1 1-2.700-6.200M17.500 2v4.700h-4.700"/>', title: "The motor's peak torque" },
  speed: { word: "SPEED", icon: '<path d="M4 17.500a8.500 8.500 0 1 1 16 0M12 15.500l4-6"/>', title: "The motor's top speed at this voltage" },
  supply: { word: "SUPPLY", icon: '<path d="M13.500 3L6 13.500h5L10.500 21 18 10.500h-5z"/>', title: "The power or current limit" },
  heat: { word: "HEAT", icon: '<path d="M12 3c.5 4 5 5.500 5 10.500a5 5 0 0 1-10 0c0-2 1-3 2-4 .3 1.300 1 2 1.800 2C11.500 9 11 6 12 3z"/>', title: "Torque cut to keep the motor cool" },
  range: { word: "RANGE", icon: '<path d="M4.500 5v14M19.500 5v14M8 12h8"/>', title: "The end of the joint's range" },
};
export function limiterWord(k) { const L = LIMIT[k] || LIMIT.none; return el("span.word", { title: L.title }, L.icon ? svg(L.icon) : null, L.word); }
/** Put a limiter's word into a node that is written many times a second. */
export function setWord(node, k) { if (node._k !== k) { node._k = k; node.replaceChildren(...limiterWord(k).childNodes); node.title = (LIMIT[k] || LIMIT.none).title; } }
export const swatch = j => { const i = el("i.sw"); i.style.background = `var(--${j})`; return i; };

export const bus = new Bus();
export const S = {
  frame: null,        // newest live frame
  view: null,         // what the stage shows now: live or replay, interpolated
  limits: null, custom: null, power: null,
  pad: null, kinds: [],
  live: [], saved: [],   // hits, newest first
  shown: null,        // the hit on the card
  picked: new Set(),  // hits ticked to compare: two of them are a comparison, until a hit is made or chosen
  labels: {},         // what each parameter is called, its unit, and where its value comes from
  presets: [],        // the named sets of parameters: {name, label, note, set}
  punches: [],        // the named ones: {name, label, group, about, back, hit, ...}
  held: [],           // those that push for as long as their button is down: Strike
  ahead: {},          // punch: what it will give at this pad, thrown by an arm nobody sees: {force, depth}, or {force: null, why} where it misses
  locks: {},          // {joint: rad} of the motors that are locked: no hand, pose or punch turns them
  changed: {},        // parameters that are not as they come
  speed: 1,
  heat: null,
  details: null,      // newest details message
  engine: { state: "starting" }, ready: false,
  ui: {},
};

/** What a parameter is now. undefined: the window has not been told. */
export const par = k => S.changed[k] ?? S.labels[k]?.base;
/** m, upper arm and forearm. */
export const lengths = () => ["upper_arm", "forearm"].map(k => par(`geometry.${k}_length`) ?? S.reach / 2);
/** m, the height of the floor: what the base of the post stands on. */
export const ground = () => (par("geometry.post_bottom_z") ?? -S.reach) - (par("geometry.base_thickness") ?? 0);

let later = null, waiting = {};
/** Remember window settings. null removes one. */
export function keep(values) {
  for (const [k, v] of Object.entries(values)) { if (v === null) delete S.ui[k]; else S.ui[k] = v; waiting[k] = v; }
  clearTimeout(later);
  later = setTimeout(() => { const w = waiting; waiting = {}; post("/api/ui", w).catch(() => {}); }, 300);
}

export const hitOf = id => S.live.find(h => h.id === id) || S.saved.find(h => h.id === id) || null;

// ------------------------------------------------------------------ what a hit is called
// By what was pressed, and the how manyth of its kind it is: "Hit pad 3" is the third press of Hit pad. Kept for as long as
// the page's own tab is open, because the engine drops all but the last 50 hits
const KIND = { strike: "Hit pad", flick: "Flick", drag: "Drag" }, store = globalThis.sessionStorage;
const kindOf = h => h.source === "strike" && Math.hypot(...(h.aim || [0, 0])) > 1e-3 ? "Pad click" : h.pressed ? h.name : KIND[h.source] || h.name;
let tally = { of: {}, count: {}, gave: {}, last: 0 };
/** Counts the hits there are, newest first, and keeps what each kind gave last. met: this is what a server has that was just met,
    which may be another one than before, counting from 1. */
export function countHits(list, met = false) {
  if (met) {
    if (!tally.last) try { tally = JSON.parse(store.kinetica) || tally; } catch { /* the first time */ }
    if (list.length ? list[0].id < tally.last && list.some(h => tally.of[h.id]?.[0] !== kindOf(h)) : tally.last) tally = { of: {}, count: {}, gave: {}, last: 0 };
  }
  for (const h of [...list].reverse()) {
    const kind = kindOf(h), was = tally.of[h.id];
    if (was?.[0] !== kind) {                                 // new, or a drag that turned out to press
      if (was && tally.count[was[0]] === was[1]) tally.count[was[0]]--;
      tally.of[h.id] = [kind, tally.count[kind] = (tally.count[kind] || 0) + 1];
    }
    if (h.id >= (tally.gave[kind]?.id ?? 0)) tally.gave[kind] = { id: h.id, force: h.force, depth: h.depth };
    tally.last = Math.max(tally.last, h.id);
  }
  const kept = new Set(list.map(h => String(h.id)));         // a punch may be kept for a hundred drags and more
  for (const id in tally.of) if (id < tally.last - 60 && !kept.has(id)) delete tally.of[id];
  try { store.kinetica = JSON.stringify(tally); } catch { /* it lasts as long as the page */ }
}
/** {force N, depth m} of the newest hit of a kind, however long ago, or undefined. */
export const lastOf = kind => tally.gave[kind];
export const hitName = h => { if (!h) return ""; const n = h.saved === h.id ? null : tally.of[h.id]; return h.label || (n ? `${n[0]} ${n[1]}` : kindOf(h)); };
/** A peak force is never told without the way it was stopped in. */
export const forceIn = (force, depth, about = false) => `${about ? "about " : ""}${num(about ? Math.round(force / 10) * 10 : force)} N in ${num(depth * 1000)} mm`;
/** How far a forecast may be off, "900 to 1,100 N", or nothing. */
export const rangeOf = (lo, hi) => Number.isFinite(lo) && Number.isFinite(hi) ? `${num(Math.round(lo / 10) * 10)} to ${num(Math.round(hi / 10) * 10)} N` : "";

const kw = w => w >= 1000 ? `${num(w / 1000, w % 1000 && w < 1e4 ? 1 : 0)} kW` : `${num(w)} W`;
/** The limits in force, in a few words. short: the first two and how many more, "one": the first and how many more, for a list. */
export function limitsText(l, short = false) {
  if (l.mode === "unlimited") return short ? "Unlimited" : "No power or heat limits";
  if (l.mode === "real" && short) return "Real supply";
  const out = [];
  if (l.max_power !== null) out.push(`${kw(l.max_power)} supply`);
  if (l.budget !== null) out.push(`${kw(l.budget)} target`);      // aimed at, not held: a blow goes over it for a moment
  if (l.max_current !== null) out.push(`${num(l.max_current, l.max_current % 1 ? 1 : 0)} A`);
  if (l.torque < 100) out.push(`${num(l.torque)} % torque`);
  if (l.sag) out.push("sag");
  if (l.overload) out.push("trips");
  if (l.heat_cutoff) out.push("heat cutoff");
  if (short === "one" && out.length > 1) return `${out[0]} +${out.length - 1}`;
  if (short && out.length > 2) return `${out[0]}, ${out[1]} +${out.length - 2}`;
  return out.length ? out.join(", ") : short ? "Unlimited" : "Nothing limited";
}
const UNIT = { "N.m": "N\u00b7m", degC: "\u00b0C", "m/s^2": "m/s\u00b2", "kg.m^2": "kg\u00b7m\u00b2" };
export function paramText(k, v) {
  if (k === "fist.fitted") return S.fists?.find(f => f.name === v)?.label || cap(`${v} fist`);
  const L = S.labels[k], u = shownUnit(L?.unit || "");
  return `${L ? L.label : k} ${typeof v === "number" ? +shown(v, L?.unit).toPrecision(5) : v === true ? "on" : v === false ? "off" : v}${u ? (u === "\u00b0" ? "" : " ") + (UNIT[u] || u) : ""}`;
}
export const PADS = { firm: "Pad firm", soft: "Pad soft", bag: "Heavy bag" };
/** The hottest motor past its limit at a hit, or null. */
export function overHeat(h) {
  const hot = JOINTS.filter(j => S.heat && h.winding?.[j] > S.heat.fault[j]).sort((a, b) => h.winding[b] - h.winding[a])[0];
  return hot ? { joint: hot, t: h.winding[hot] } : null;
}
/** What was special when a hit was made: nothing for the arm as it comes with no limits. */
export function conditions(h) {
  const out = [], p = Object.entries(h.params_changed || {});
  if (h.limits.mode !== "unlimited") out.push(limitsText(h.limits, "one"));
  if (h.pad_kind !== "firm") out.push(PADS[h.pad_kind] || "");
  if (p.length) out.push(p.length === 1 ? paramText(...p[0]) : `${p.length} settings changed`);
  if (overHeat(h)) out.push("over heat limit");
  return out;
}

/** The face of the pad with the spot that was hit: why two hits differ. */
export function spot(h, size = 18) {
  const half = 0.15, r = size / 2 - 1.2, x = Math.max(-1, Math.min(1, (h.land?.[0] ?? 0) / half)) * r, y = Math.max(-1, Math.min(1, (h.land?.[1] ?? 0) / half)) * r;
  const c = size / 2, s = svg(`<rect x="1" y="1" width="${size - 2}" height="${size - 2}" rx="${size * 0.18}" stroke-width="1.3" opacity=".6"/><circle cx="${c}" cy="${c}" r="${size * 0.17}" stroke-width="1" opacity=".45"/>`
    + `<circle cx="${(c + x).toFixed(1)}" cy="${(c - y).toFixed(1)}" r="${(size * 0.13).toFixed(1)}" fill="var(--hit)" stroke="none"/>`, `0 0 ${size} ${size}`);
  s.classList.add("spot");
  return s;
}
