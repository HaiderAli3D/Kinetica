// What the live arm has done lately, for the plots that run: power 60 times a second, heat twice a second.
import { link } from "./link.js";
import { bus } from "./store.js";

const POWER_S = 12, HEAT_S = 180;
const ring = names => Object.fromEntries(names.map(n => [n, []]));
export const H = { power: ring(["t", "v", "i", "p", "cap"]), slow: ring(["t", "clamp", "caps"]), heat: ring(["t", "w0", "w1", "w2", "w3", "c0", "c1", "c2", "c3"]), joint: ring(["t", "t0", "t1", "t2", "t3", "l0", "l1", "l2", "l3"]) };

function add(r, row, keep) {
  const T = r.t;
  if (T.length && row.t < T[T.length - 1]) for (const k in r) r[k].length = 0;         // the clock went back: another engine
  for (const k in r) r[k].push(row[k]);
  let n = 0;
  while (T[n] < row.t - keep) n++;
  if (n > 60) for (const k in r) r[k].splice(0, n);
}

let lastHeat = -9;
link.on("frame", f => {
  add(H.power, { t: f.t, v: f.bus_v, i: f.current, p: f.power / 1000, cap: Number.isFinite(f.cap_w) && f.cap_w > 0 ? f.cap_w / 1000 : null }, POWER_S);
  const [t0, t1, t2, t3] = f.torque, [l0, l1, l2, l3] = f.torque_limit;
  add(H.joint, { t: f.t, t0, t1, t2, t3, l0, l1, l2, l3 }, POWER_S);
  if (Math.abs(f.t - lastHeat) >= 0.5) {
    lastHeat = f.t;
    add(H.heat, { t: f.t, w0: f.winding[0], w1: f.winding[1], w2: f.winding[2], w3: f.winding[3], c0: f.case[0], c1: f.case[1], c2: f.case[2], c3: f.case[3] }, HEAT_S);
  }
});
bus.on("details", m => add(H.slow, { t: m.t, clamp: m.channels["clamp.p"], caps: m.channels["bus.e_caps"] }, POWER_S));
/** The live picture has 60 moments a second and can miss the worst one. Once a hit is known at its full rate, that one is put right:
    t s, v V the lowest and p kW the highest there. */
export function deepen(t, { v, p }) {
  const T = H.power.t;
  if (!(T[0] <= t)) return;                                  // before what is kept
  const k = T.findIndex(x => x >= t), i = k > 0 && t - T[k - 1] < T[k] - t ? k - 1 : k;
  if (i < 0) return;
  if (v !== undefined) H.power.v[i] = Math.min(H.power.v[i], v);
  if (p !== undefined) H.power.p[i] = Math.max(H.power.p[i], p);
}
export const SPAN = { power: POWER_S, heat: HEAT_S };
