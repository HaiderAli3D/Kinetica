// Repeat: the ordinary hit or punch command again and again, on a timer. It lives in the window alone: the engine knows
// nothing of it, so it ends with the window. It counts in the arm's own time, and never throws before the arm is ready.
import { link } from "./link.js";
import { S, bus } from "./store.js";
import { padBack, throwOne } from "./moves.js";

/** what: "hit", a punch's name, or "all": the punches in S.punches one after the other. */
export const R = { on: false, what: "hit", every: 2, times: 20, done: 0, t0: 0, t: 0 };      // every: s, times: 0 is without end

export function start({ what, every, times }) {
  if (!link.up || !S.frame) return;
  Object.assign(R, { on: true, what, every, times, done: 0, t0: S.frame.t, t: -Infinity });
  padBack();
  bus.emit("repeat", R);
}

/** Whether there was anything to stop. */
export function stop() {
  if (!R.on) return false;
  R.on = false;
  bus.emit("repeat", R);
  return true;
}

link.on("frame", f => {
  if (!R.on) return;
  if (f.t < R.t) R.t = f.t;                                  // another engine, with another clock
  if (f.t - R.t < R.every - 1e-6 || f.state !== "follow" || f.waiting || f.contact || f.pad_kind === "none") return;
  if (R.times && R.done >= R.times) return void stop();
  R.t = f.t; R.done++;
  throwOne(R.what === "all" ? S.punches[(R.done - 1) % S.punches.length].name : R.what);
  bus.emit("repeat", R);
  if (R.times && R.done >= R.times) stop();
});
link.on("up", up => { if (!up) stop(); });
bus.on("grab", stop);
addEventListener("pagehide", stop);
