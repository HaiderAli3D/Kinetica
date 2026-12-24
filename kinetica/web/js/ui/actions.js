// What to throw, where to stand, and the one big button: the pieces the menus are made of.
import { cap, el, put, flip, svg, num, rad } from "../util.js";
import { link } from "../link.js";
import { S, JOINTS, NAMES, DOES, PADLOCK, swatch, bus, lastOf, forceIn, rangeOf } from "../store.js";
import { hit, acts, pose, cool, padKind, lock } from "../moves.js";

const ICON = {
  straight: '<path d="M3 12h17M14 6l6 6-6 6"/>',
  jab: '<path d="M9.5 12H20M15 7l5 5-5 5M4 9v6"/>',
  uppercut: '<path d="M4 20c8 0 11.5-4.500 11.5-15M9.500 10.500l6-6 6 6"/>',
  hook: '<path d="M6 4c9-.5 14 3.500 14 8s-4.500 6.500-12 6.500M13 13l-6 5.500 6 5"/>',
  hammer: '<path d="M4 9c1.500-7 12.500-8 12.500 10M10.500 14l6 6 6-6"/>',
  overhand: '<path d="M3 15C4 5 14 1.500 18 14.500M12.300 11.500l5.700 3.300 3.200-5.800"/>',
  body: '<path d="M3 7.500l16 8.500M12.300 17.800L19 16l-1.800-6.700"/>',
  bodyhook: '<path d="M6 6C2 15 9 21 18.500 9.500M12 9.800l6.700-.500.300 6.700"/>',
  press: '<path d="M3 12h12.500M10.500 7l5 5-5 5M20.500 4v16"/>',
};

/** The arm at a pose, seen from its right side. */
function poseIcon([p, , , e]) {
  const a = rad(p), b = rad(p + e), x = 7, y = 6, L = 8.5, ex = x + L * Math.sin(a), ey = y + L * Math.cos(a), fx = ex + L * Math.sin(b), fy = ey + L * Math.cos(b);
  return `<path d="M${x} ${y}L${ex.toFixed(1)} ${ey.toFixed(1)}L${fx.toFixed(1)} ${fy.toFixed(1)}"/><circle cx="${fx.toFixed(1)}" cy="${fy.toFixed(1)}" r="2.4" fill="currentColor"/><circle cx="${x}" cy="${y}" r="1.2"/>`;
}

const bump = n => { n.classList.remove("bump"); void n.offsetWidth; n.classList.add("bump"); };
/** f(what bus "step" gives), for as long as the node is on the screen. */
const whileShown = (node, f) => bus.on("step", x => { if (node.isConnected && S.frame) f(S.frame, x); });

/** Hits the middle of the pad, and says before what that is worked out to give. bare: only the button, where the forecast stands
    beside it. */
export function hitButton({ bare = false } = {}) {
  const small = el("small"), word = el("span");
  const go = el("button.btn.act.gohit" + (bare ? ".bare" : ""), { type: "button", onclick: hit }, word, bare ? null : small);
  let kept = null, since = 0, told = null, fresh = false, asked = -9, tip = "";
  bus.on("asked", () => { asked = performance.now() / 1000; });
  link.on("limits", m => { const k = JSON.stringify(m.limits); if (told !== null && told !== k) fresh = true; told = k; });
  link.on("hello", m => { told = JSON.stringify(m.limits); });
  whileShown(go, (f, { now }) => {
    // what the next hit is worked out to give: gone while the arm or the pad moves, so keep it a moment
    if (Number.isFinite(f.expect)) {
      if (fresh && kept && Math.abs(f.expect - kept.n) > 5) { fresh = false; bump(small); }     // the power was changed: this is what it does
      kept = { n: f.expect, d: f.expect_depth, lo: f.expect_low, hi: f.expect_high, unsure: f.swinging }; since = now;
    } else if (now - since > 1.2) kept = null;
    const none = f.pad_kind === "none";
    put(word, none ? "Put pad back" : "Hit pad");
    put(small, none ? "" : f.waiting ? `${f.waiting} waiting` : f.tooFar ? "out of reach" : kept ? forceIn(kept.n, kept.d, true) + (kept.unsure ? ", unsure" : "") : "\u2013");
    flip(go, "far", f.tooFar && !none);
    const says = kept && !none && !f.waiting && !f.tooFar;
    // it is taken at once, though the fist may set off some hundredths of a second later
    flip(go, "busy", now - asked < 0.18 || f.strike === "strike" && f.state !== "follow");
    const t = ["Hits the middle of the pad. Key Space", ...(says ? [`Forecast ${rangeOf(kept.lo, kept.hi)}`, kept.unsure ? "The bag still swings: the forecast is for one at rest" : ""] : [])].filter(Boolean).join("\n");
    if (t !== tip) go.title = tip = t;
  });
  return go;
}

/** Which row flashes at once, though the arm may set off some hundredths of a second later. */
function flashes(node, B) {
  const asked = {}, note = k => { asked[k] = performance.now() / 1000; };
  bus.on("punch", p => note(p.name)); bus.on("press", on => { if (on) note("press"); });
  whileShown(node, (f, { now }) => { for (const k in B) flip(B[k], "busy", f.strike === k || now - (asked[k] || -9) < 0.18); });
}

/** Strike: from where the arm is, straight at the pad. While it is held it says what it pushes with. */
export function strikeButtons() {
  return S.held.map((p, i) => {
    const small = el("small", {}, "hold to push"), b = acts(el("button.btn.strike", { type: "button", title: `${p.about}${i ? "" : ". Key X"}` }, svg(ICON[p.name] || ICON.straight), el("span", {}, p.label), small), p);
    let next = 0, on = 0;
    flashes(b, { [p.name]: b });
    whileShown(b, (f, { now }) => {
      if (f.strike !== p.name || !f.contact) on = now;       // the blow first: only then does it push
      if (now < next) return;
      next = now + 0.08;
      put(small, now - on > 0.25 ? `${num(f.force)} N` : "hold to push");
    });
    return b;
  });
}

/** The punches, one under the other, each with what it gave last, or that it misses the pad where that stands: another arm, that nobody
    sees, has thrown it at it already. */
export function punchList(punches, compact = false) {
  const B = {}, last = {};
  const node = el("div.punches" + (compact ? ".compact" : ""), {}, ...punches.map((p, i) => {
    const L = last[p.name] = { force: el("span"), depth: el("small") };
    const gave = el("span.last", { title: "The last one: peak force, and how far it sank in" }, L.force, L.depth);
    return B[p.name] = acts(el("button.punch" + (i && punches[i - 1].group !== p.group ? ".apart" : ""), { type: "button" }, svg(ICON[p.name] || ICON.straight), el("span.n", {}, p.label), gave), p);
  }));
  const show = () => punches.forEach((p, i) => {
    const h = lastOf(p.label), a = S.ahead[p.name], misses = !!a && a.force === null, L = last[p.name];
    put(L.force, misses ? "misses" : h ? `${num(h.force)} N` : ""); put(L.depth, h && !misses ? `${num(h.depth * 1000)} mm` : "");
    flip(B[p.name], "misses", misses);
    B[p.name].title = [misses ? `Misses: ${(a.why || "Missed").toLowerCase()}` : p.about, a && !misses ? cap(forceIn(a.force, a.depth, true)) : "", i < 9 ? `Key ${i + 1}` : ""].filter(Boolean).join("\n");
  });
  bus.on("hits", show); bus.on("ahead", show); show();
  flashes(node, B);
  return node;
}

/** Whether a punch button takes the pad along: beside the buttons, where it matters. */
export function followSwitch() {
  const auto = el("input.switch", { type: "checkbox", onchange: () => link.send("pad", { auto: auto.checked }) });
  const node = el("label.follow", { title: "On: a punch button brings the pad to where that punch lands. Off: the pad stays where it is" }, el("span", {}, "Pad follows punch"), auto);
  let was = null;
  link.on("event", ({ event: e }) => { if (e.type === "miss" && !was && /wrong way/.test(e.text)) bump(node); });      // this would put it right
  whileShown(node, f => {
    if (f.auto === was) return;
    if (was !== null && !f.auto) bump(node);                 // the hand took the pad: from here on it stays put
    auto.checked = was = f.auto;
  });
  return node;
}

export function poseRow(poses) {
  return el("div.poses", {}, ...poses.map(p => el("button.btn", { type: "button", title: `Key ${{ guard: "G", rest: "R", reach: "F" }[p.name]}`, onclick: () => pose(p.name) }, svg(poseIcon(p.deg)), p.label)));
}

/** The motors, each to be locked where it stands: the arm then moves with the others alone. With its heading, which has them all at once. */
export function lockGrid() {
  const all = el("button.btn.small", { type: "button", onclick: () => lock("all", !Object.keys(S.locks).length) });
  const B = JOINTS.map((j, i) => { const mark = el("span.padlock"); return { j, mark, b: el("button.btn.lock", { type: "button", onclick: () => lock(j), title: `${DOES[j]}. Key Shift + ${i + 1}` }, swatch(j), el("span", {}, NAMES[j]), mark) }; });
  const show = () => {
    for (const { j, b, mark } of B) { const on = j in S.locks; b.setAttribute("aria-pressed", on); if (mark._on !== on) { mark._on = on; mark.replaceChildren(svg(on ? PADLOCK.on : PADLOCK.off)); } }
    put(all, Object.keys(S.locks).length ? "Unlock all" : "Lock all");
  };
  bus.on("locks", show); show();
  return [el("h4", {}, "Lock motors", all), el("div.kinds.locks", {}, ...B.map(x => x.b))];
}

/** What stands there to be hit. before(): called before it is changed. */
export function padKinds(before = () => {}) {
  const B = {}, node = el("div.kinds", {}, ...S.kinds.map(k => B[k.name] = el("button.btn", { type: "button", onclick: () => { before(); padKind(k.name); } }, k.label)));
  const show = () => { for (const k in B) B[k].setAttribute("aria-pressed", k === S.pad?.kind); };
  link.on("pad", show); link.on("hello", show); show();
  return node;
}

const FLAKE = '<path d="M12 2v20M3.3 7l17.4 10M20.7 7L3.3 17M9.5 3.8L12 6.3l2.5-2.5M9.5 20.2l2.5-2.5 2.5 2.5M3.6 10.7l3.4-.9-.9-3.4M20.4 13.3l-3.4.9.9 3.4M20.4 10.7l-3.4-.9.9-3.4M3.6 13.3l3.4.9-.9 3.4"/>';
/** Cools every motor at once. */
export function coolButton(spec) {
  const b = el(spec, { type: "button", title: "Every motor back to room temperature (C)", onclick: () => cool() }, svg(FLAKE), "Cool motors");
  bus.on("cooled", () => { b.classList.remove("done"); void b.offsetWidth; b.classList.add("done"); });
  return b;
}
