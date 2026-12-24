// The pointer on a chart of a hit is a look: the arm stands where it was at that time, and goes back to what it did when the
// pointer leaves. A click keeps it there.
import { bus } from "./store.js";

export function standing({ stage, replay }) {
  let look = null, kept = null, coming = null, at = 0, leaving = null;      // look: {was: the replay as it stood before, or null: it was live}
  const back = () => {
    clearTimeout(leaving);
    if (!look) return;
    const { was } = look, R = stage.replay;
    look = null;
    if (!was) bus.emit("live"); else if (R) Object.assign(R, was);
  };
  const stand = async (id, t) => {
    at = t;
    const R = stage.replay;
    if (R?.hit.id === id) { look ||= { was: { t: R.t, playing: R.playing } }; return R.go(t); }
    look = { was: null };                                    // another hit was on: that one is over
    if (coming === id) return;
    coming = id;
    await replay(id, t);
    coming = null;
    if (stage.replay?.hit.id === id) look ? stage.replay.go(at) : null;
  };
  return { back,
    point(id, t) { clearTimeout(leaving); if (!stage.shot && !(kept && kept === stage.replay)) stand(id, t); },
    leave() { clearTimeout(leaving); leaving = setTimeout(back, 200); },
    async keep(id, t) { if (stage.shot) return; await stand(id, t); kept = stage.replay; look = null; if (kept) kept.go(t); },
    /** Another hit is chosen: nothing to go back to. */
    forget() { look = null; },
    /** What the view is told of a replay that begins or ends. */
    replay(r) { if (r !== kept) kept = null; if (!r) look = null; } };
}
