// How long the arm can go on hitting before the first motor is at its heat limit. From the first two hits on, each motor's
// warming from one hit to the next is measured, and that is carried on from where the motor stands now: what a hit leaves in
// the winding adds up, runs off into the case between hits, and grows a little as the copper warms. About, never exact.
import { link } from "./link.js";
import { S, bus, par, JOINTS } from "./store.js";
import { R as run } from "./repeat.js";

const APART = 40;                // s without a hit, and the next one is the start of something else
const LOOK = 3;                  // cycles that are looked back on
const FAR = 5000;                // hits, further than that is never
const COLD = 25;                 // degC, at which the copper's resistance is given
const heat = j => { const w = par(`thermal.${j}.c_winding`), g = par(`thermal.${j}.g_wc`), c = par(`thermal.${j}.c_case`);
  return { tau: w / g, warm: g / c, cool: par(`thermal.${j}.g_ca`) / c, more: par(`motor.${j}.r_temp_coeff`), limit: S.heat?.fault?.[j] ?? Infinity, room: S.heat?.ambient ?? 25 }; };

/** What one cycle did to a motor, as if its copper had been cold.
    a: {t s, over K the winding stood over its case at the start, over1 at the end, case0, case1, mean K over the case, peak K and at s} */
export function cycle(a, h) {
  const { t } = a, keep = Math.exp(-t / h.tau), hot = 1 + h.more * ((a.over + a.peak) / 2 + a.case0 - COLD), q = (1 - keep) * h.tau / t;
  return { t, at: a.at, end: (a.over1 - a.over * keep) / hot, rise: (a.peak - a.over * Math.exp(-a.at / h.tau)) / hot, mean: (a.mean - a.over * q) / hot,
    drive: (a.case1 - a.case0) / t - h.warm * a.mean + h.cool * ((a.case0 + a.case1) / 2 - h.room) };         // K/s the case warms by itself
}

/** Hits from now until the motor is at its limit, Infinity: it settles under it. now: {over, case}, c: a cycle. */
export function hitsLeft(now, c, h) {
  const keep = Math.exp(-c.t / h.tau), left = Math.exp(-c.at / h.tau), q = (1 - keep) * h.tau / c.t;
  let { over, case: body } = now, was = -Infinity;
  for (let k = 1; k <= FAR; k++) {
    const hot = 1 + h.more * (over + c.rise / 2 + body - COLD), peak = body + over * left + c.rise * hot;
    if (peak >= h.limit) return k;
    if (k % 50 === 0) { if (peak - was < 0.01) return Infinity; was = peak; }
    body += c.t * (c.drive + h.warm * (c.mean * hot + over * q) - h.cool * (body - h.room));
    over = over * keep + c.end * hot;
  }
  return Infinity;
}

/** From here on, what the windings do is added up. */
const piece = f => ({ t: f.t, now: f.t, m: f.winding.map((w, i) => ({ over: w - f.case[i], body: f.case[i], sum: 0, peak: w - f.case[i], at: 0 })) });
const add = (o, f) => { const dt = f.t - o.now; o.now = f.t; o.m.forEach((m, i) => { const v = f.winding[i] - f.case[i]; m.sum += v * dt; if (v > m.peak) { m.peak = v; m.at = f.t - o.t; } }); };
const mid = (list, k) => list.reduce((a, c) => a + c[k], 0) / list.length;

class Forecast {
  constructor() {
    this.clear();
    link.on("frame", f => this._frame(f));
    link.on("hit", ({ hit }) => this._hit(hit));
    link.on("sent", type => { if (type === "cool" || type === "reset") { this.clear(); this.wait = { n: link.n, till: performance.now() + 1000 }; } });
    link.on("params", () => { this.done = []; this.open = this.next = null; });
    bus.on("repeat", R => { if (R.on && !R.done) this._begin(); });
  }

  /** Cooled: nothing that was is left. */
  clear() { this.most = [0, 0, 0, 0]; this._begin(); }
  /** Another run: its hits are counted from 1. What was over the limit before is told until then. */
  _begin() { this.done = []; this.open = this.next = null; this.count = 0; this.passed = null; this.over = [0, 0, 0, 0]; this.last = -Infinity; this.told = null; }

  _frame(f) {
    const back = this.t !== undefined && f.t < this.t - 1e-6;
    if (back) this.clear();
    this.t = f.t;
    if (this.wait) { if (f.ack < this.wait.n && performance.now() < this.wait.till) return; this.wait = null; }      // a picture from before the cooling is still on its way
    for (let i = 0; i < 4; i++) {
      const w = f.winding[i];
      if (w > this.most[i]) this.most[i] = w;
      if (!(w > (S.heat?.fault?.[JOINTS[i]] ?? Infinity))) continue;
      this.over[i] = Math.max(this.over[i], w);              // the most of a motor that went over in this run
      this.passed ||= { i, hit: this.next || this.t - this.last < APART ? this.count + (this.next ? 1 : 0) : 0 };
    }
    // a cycle goes from the start of one throw to the start of the next: there nothing heats, so no moment counts more than another
    if (f.state !== "follow" && this.was === "follow" && !this.next) this.next = piece(f);
    this.was = f.state;
    if (this.next && f.state === "follow" && f.t - this.next.t > 3) {      // it came to nothing
      if (this.open) { const o = this.open; o.now = this.next.now; o.m.forEach((m, i) => { const n = this.next.m[i]; m.sum += n.sum; if (n.peak > m.peak) { m.peak = n.peak; m.at = this.next.t - o.t + n.at; } }); }
      this.next = null;
    }
    const o = this.next || this.open;
    if (o) add(o, f);
  }

  _hit(hit) {
    const f = S.frame;
    if (!f) return;
    if (hit.t - this.last > APART) { const n = this.next; this._begin(); this.next = n; }
    this.last = hit.t; this.count++;
    const o = this.open, b = this.next || piece(f);
    if (o && b.t - o.t > 0.1) {
      const t = b.t - o.t;
      this.done.push(o.m.map((m, i) => cycle({ t, over: m.over, over1: b.m[i].over, case0: m.body, case1: b.m[i].body, mean: m.sum / t, peak: m.peak, at: m.at }, heat(JOINTS[i]))));
      if (this.done.length > LOOK) this.done.shift();
    }
    this.open = b; this.next = null;
    this.told = null;
  }

  /** Whether somebody is hitting. */
  get on() { return S.frame && (run.on || this.count > 0 && S.frame.t - this.last < (this.done.length ? this.every * 1.5 + 2 : 6)); }
  /** s from one hit to the next. */
  get every() { return this.done.length ? this.done.reduce((a, c) => a + c[0].t, 0) / this.done.length : NaN; }

  /** {hits, s, joint, all: [{hits, s} of each motor]} at the pace of the last hits, on from now. null: no pace is known yet, or
      the window has not been told how a motor warms. */
  left() {
    const f = S.frame, n = this.done.length;
    if (!n || !f || !par(`thermal.${JOINTS[0]}.c_winding`)) return null;
    // while the hits come it is worked out at each of them, and counts down in between
    const live = this.on && this.open, key = live ? this.open.t : Math.floor(f.t * 2);
    if (this.told?.key !== key) {
      const T = this.every;
      const all = JOINTS.map((j, i) => {
        const L = this.done.map(c => c[i]), c = { t: T, at: mid(L, "at"), end: mid(L, "end"), rise: mid(L, "rise"), mean: mid(L, "mean"), drive: mid(L, "drive") }, m = live && this.open.m[i];
        return hitsLeft(m ? { over: m.over, case: m.body } : { over: f.winding[i] - f.case[i], case: f.case[i] }, c, heat(j));
      });
      this.told = { key, from: live ? this.open.t : f.t, all, T };
    }
    const { from, all, T } = this.told, gone = f.t - from, out = all.map(h => ({ hits: h, s: Math.max(h * T - gone, 0) })), k = all.indexOf(Math.min(...all));
    return { ...out[k], joint: Number.isFinite(all[k]) ? JOINTS[k] : null, all: out };
  }
}
export const forecast = new Forecast();

export const about = s => s > 5400 ? "over 1 h" : s >= 100 ? `about ${Math.round(s / 60)} min` : `about ${Math.max(Math.round(s / 5) * 5, 5)} s`;
