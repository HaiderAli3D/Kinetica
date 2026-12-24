// How near each motor came to what it can give: its torque against the most it had at that speed, and its speed against its top
// speed. The curves are worked out by the simulation's own motor (/api/motors) and asked for again when a parameter changes.
import { link, get } from "./link.js";
import { S, bus, JOINTS } from "./store.js";

let curves = null, asked = null;
const fetched = () => asked ||= get("/api/motors").then(c => { curves = c; for (const j of JOINTS) c.joints[j].top = topOf(c.speed, c.joints[j].torque); bus.emit("curves", c); return c; }).catch(e => { asked = null; bus.emit("notice", e.message); return null; });
link.on("params", () => { if (asked) { asked = null; fetched(); } });

/** rad/s: where nothing is left to drive with, at the voltage of the curve. */
function topOf(speed, torque) {
  const k = speed.findIndex((w, i) => w > 0 && torque[i] <= 0);
  if (k < 1) return speed[speed.length - 1];
  const a = torque[k - 1], b = torque[k];
  return speed[k - 1] + (speed[k] - speed[k - 1]) * (a - b > 1e-9 ? a / (a - b) : 0);
}

/** {v, speed, joints: {joint: {torque, limit, top}}}, or null until they have come. */
export const motorCurves = () => curves;
export { fetched as fetchCurves };
/** Top speed of a joint's motor, rad/s, at this bus voltage: it goes with the voltage. NaN until it is known. */
export const topSpeed = (j, v) => curves ? curves.joints[j].top * (Number.isFinite(v) && v > 0 ? v / curves.v : 1) : NaN;

export const NEED = [...JOINTS.flatMap(j => ["w", "tau_em", "tau_limit"].map(c => `j.${j}.${c}`)), "bus.v"];
/** The most of a hit from the wind-up to when the fist is off the pad: {from, to: rows, joint: {torque, speed}}, shares of each limit. */
export function mostOf(d, hit, end = (hit.contact_time || 0) + 0.02) {
  const t = d.t, from = Math.max(t.findIndex(x => x >= -(hit.time_to_land ?? 0.25)), 0), k = t.findIndex(x => x > end), to = k < 0 ? t.length : k, out = { from, to };
  const motor = p => JSON.stringify(Object.entries(p || {}).filter(([k]) => /^(motor|limits|supply)\./.test(k)).sort());
  const same = motor(hit.params_changed) === motor(S.changed), V = d.ch["bus.v"];       // the curve is that of the motor as it is now
  for (const j of JOINTS) {
    const w = d.ch[`j.${j}.w`], tau = d.ch[`j.${j}.tau_em`], lim = d.ch[`j.${j}.tau_limit`], most = out[j] = { torque: 0, speed: same && curves ? 0 : NaN };
    for (let i = from; i < to; i++) {
      if (lim[i] > 0.5) most.torque = Math.max(most.torque, Math.abs(tau[i]) / lim[i]);
      if (most.speed === most.speed) most.speed = Math.max(most.speed, Math.abs(w[i]) / topSpeed(j, V?.[i]));
    }
  }
  return out;
}
