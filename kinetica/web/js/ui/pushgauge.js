// What the fist presses on the pad with at this moment. Never a blow: those have the card.
import { el, put, flip, num, VU } from "../util.js";
import { S, bus } from "../store.js";

const QUIET = 0.25;                          // s after a strike before a touch counts as a push: the fist is still coming off
const EASE = 0.05;                           // s over which the number settles, so that it can be read
const LEAST = 2;                             // N, less is the pad's skin and the arm's own tremble

/** On top of the last hit panel in every tab, and beside the fist while it presses. */
export function pushGauge(side, stage) {
  const big = el("b", {}, "0"), of = el("span.of", { title: "Static push the arm has here, standing still" }), fill = el("i");
  const box = el("section.onpad", { "aria-label": "Force on pad", title: "What the fist presses on the pad with now. Drag the fist into the pad" },
    el("header", {}, el("span", {}, "Force on pad")), el("div.now", {}, el("span.n", {}, big, el("span.unit", {}, "N")), of), el("div.meter", {}, fill));
  side.prepend(box);
  const n = el("b"), bar = el("i"), tag = el("div.push-tag", { hidden: true }, el("span", {}, n, el("small", {}, "N")), el("div.meter", {}, bar));
  stage.overlay.append(tag);

  let struck = -9, touched = 0, shown = 0, was = false, last = 0, next = 0, able = 0;
  bus.on("step", ({ now, v }) => {
    const f = S.frame, dt = Math.min(now - last, 0.1);
    last = now;
    if (!f) return;
    if (!f.contact) touched = now;
    // Strike goes on pushing after its blow, for as long as it is held
    const blow = f.state === "strike" && !(f.strike === "press" && now - touched > QUIET);
    if (v.live && blow) struck = now;
    const on = !!v.live && f.contact && !blow && (f.strike === "press" || now - struck > QUIET) && f.force > LEAST;
    if (on && !was) shown = f.force;                         // a new push
    shown = on ? shown + (f.force - shown) * (1 - Math.exp(-dt / EASE)) : 0;
    was = on;
    if (Number.isFinite(f.push)) able = f.push;
    if (on) {
      const [x, y] = stage.project(v.fist);
      tag.style.transform = `translate(${x.toFixed(1)}px, ${(y - VU(64)).toFixed(1)}px) translate(-50%, -100%)`;
    }
    if (tag.hidden === on) tag.hidden = !on;
    if (now < next && on === !tag._off) return;
    tag._off = !on;
    next = now + 0.08;
    const top = Math.max(able, shown, 1), share = Math.min(shown / top, 1), t = num(Math.round(shown));
    put(big, t); put(n, t);
    put(of, able > 0 ? `arm max ${num(Math.round(top))} N` : "");
    fill.style.transform = bar.style.transform = `scaleX(${share.toFixed(3)})`;
    flip(box, "on", on);
    flip(box, "full", on && able > 0 && shown > 0.97 * able);
    flip(tag, "full", on && able > 0 && shown > 0.97 * able);
  });
  return box;
}
