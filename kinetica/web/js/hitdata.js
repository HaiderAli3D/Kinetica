// The channels and poses of hits, fetched once and shared by the replay, the plots and the motors' charts.
import { hitData } from "./link.js";

const KEEP = 6, kept = new Map();

/** Everything of a hit: what hitData() gives, and x: the times in ms. */
export function wholeHit(id) {
  let d = kept.get(id);
  if (d) kept.delete(id);                                    // put back as the newest
  else {
    d = hitData(id, "all", { poses: true }).then(r => Object.assign(r, { x: Array.from(r.t, t => t * 1000) }));
    d.catch(() => kept.delete(id));
  }
  kept.set(id, d);
  while (kept.size > KEEP) kept.delete(kept.keys().next().value);
  return d;
}
