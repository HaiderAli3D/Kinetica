// The one answer to "what holds the arm back": the strip and the tag of the joint both show this.
// While the arm works it is the joint the engine names. After a hit it is what limited that hit, until the next move.
import { link } from "./link.js";
import { JOINTS } from "./store.js";

const HOLD = 0.2;                // s, long enough to read, short enough to be gone when the arm rests
const MOVES = new Set(["goal", "jog", "strike", "punch", "pose", "reset", "swivel", "limits"]);
const seen = { joint: null, limiter: "none", t: -9 };
let kept = null;

link.on("frame", f => {
  if (f.state === "ready" || f.state === "strike") kept = null;
  if (f.limited_joint < 4 && f.limiter[f.limited_joint]) Object.assign(seen, { joint: JOINTS[f.limited_joint], limiter: link.tables.limiters[f.limiter[f.limited_joint]], t: performance.now() / 1000 });
});
link.on("sent", type => { if (MOVES.has(type)) kept = null; });

/** A hit has landed: what limited it stays up. */
export function keepWhy(hit) { const L = hit.limited_by; kept = L?.joint && L.share >= 0.05 ? { joint: L.joint, limiter: L.limiter, hit: true } : null; }
/** {joint, limiter, hit}: joint null when nothing limits the arm. */
export function why() { return kept || (performance.now() / 1000 - seen.t < HOLD ? seen : FREE); }
const FREE = { joint: null, limiter: "none" };
