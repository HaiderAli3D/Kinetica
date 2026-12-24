// The result of the last hit, and the recent ones under it.
import { el, put, svg, num, unitOf, fontOf } from "../util.js";
import { Split } from "./split.js";
import { link, hitData, post } from "../link.js";
import { S, bus, NAMES, hitOf, hitName, limiterWord, swatch, spot, conditions, limitsText, overHeat } from "../store.js";

export const PLAY = '<path d="M7 4.5v15l12-7.5z" fill="currentColor"/>';
export const PAUSE = '<path d="M8 5v14M16 5v14" stroke-width="4"/>';

/** Force against time, from just before contact to just after. */
export function drawForce(canvas, curve, peak) {
  const w = canvas.clientWidth, h = canvas.clientHeight, k = devicePixelRatio || 1;
  if (!w) return;
  canvas.width = w * k; canvas.height = h * k;
  const g = canvas.getContext("2d");
  g.scale(k, k);
  const n = unitOf(canvas), U = px => px * n;              // the words go with the size of the card
  g.font = fontOf(canvas, 12);
  const base = h - Math.max(U(15), 15);                    // clear of the words, which are never smaller than 11 px
  g.fillStyle = "#3b434d"; g.fillRect(0, base, w, 1);
  if (!curve) return;
  const { t, f } = curve, t0 = t[0], t1 = t[t.length - 1], X = v => (v - t0) / (t1 - t0) * w, Y = v => base - v / (peak * 1.06) * (base - 3);
  g.beginPath(); g.moveTo(X(t0), base);
  for (let i = 0; i < t.length; i++) g.lineTo(X(t[i]), Y(f[i]));
  g.lineTo(w, base); g.closePath();
  const fill = g.createLinearGradient(0, 0, 0, base);
  fill.addColorStop(0, "rgba(255,250,240,.30)"); fill.addColorStop(1, "rgba(255,250,240,.03)");
  g.fillStyle = fill; g.fill();
  g.beginPath();
  for (let i = 0; i < t.length; i++) g[i ? "lineTo" : "moveTo"](X(t[i]), Y(f[i]));
  g.strokeStyle = "#fffaf0"; g.lineWidth = 2; g.lineJoin = "round"; g.stroke();
  g.fillStyle = "#aeb7c1";
  g.fillText("0", X(0) - 3, h - 2);
  const step = t1 > 0.25 ? 0.1 : t1 > 0.08 ? 0.05 : 0.02;
  for (let s = step; s < t1 - 0.004; s += step) { g.fillText(num(s * 1000) + " ms", Math.min(X(s) - U(8), w - U(40)), h - 2); g.fillRect(X(s), base, 1, 3); }
}

export async function forceCurve(id, contact) {
  const d = await hitData(id, ["target.force"]), t = [], f = [], end = Math.max(contact || 0, 0.03) + 0.008;
  for (let i = 0; i < d.t.length; i++) if (d.t[i] >= -0.006 && d.t[i] <= end) { t.push(d.t[i]); f.push(d.ch["target.force"][i]); }
  return { t, f };
}

export function hitPanel(root, { replay, details, compare }) {
  const big = el("span"), title = el("b"), sub = el("span"), canvas = el("canvas", { "aria-label": "Force against time" });
  const cell = (label, unit, title) => { const b = el("b"), v = el("span.v"); v.style.display = "contents"; b.append(v, unit ? el("span.unit", {}, unit) : ""); return { v, node: el("div", { title }, el("span", {}, label), b) }; };
  const F = { speed: cell("Impact speed", "m/s", "Fist speed at contact"), run: cell("Run-up", "mm", "From where the fist was when it was thrown to the pad. A longer one makes up for less power"),
    power: cell("Peak power", "kW", "Most power drawn from the supply"), push: cell("Steady push", "N", "What the arm can hold against the pad where it hit, standing still"),
    impulse: cell("Impulse", "N\u00b7s", "Force times time on the pad"), time: cell("Contact", "ms", "Time the fist was on the pad") };
  const depth = el("b"), by = el("div.by"), cond = el("div.cond", { title: "What this hit was made with" });
  const save = el("button.btn", { type: "button" }, "Save"), go = el("button.btn.act", { type: "button" }, svg(PLAY), "Replay");
  const more = el("button.btn", { type: "button", title: "Every number and plot of this hit", onclick: () => details(S.shown) }, "Details");
  const card = el("section.card", { "aria-live": "off" }, el("div.res", {}, el("header", { title: "The spot is where it landed on the pad, seen from the arm" }, title, sub), el("div.force", {}, big, el("span.unit", {}, "N")),
    el("div.sub", {}, el("span", {}, "Peak force"), el("span", { title: "Stopping distance: how far the fist sank in" }, "stopped in ", depth, " mm")), el("div.curve", {}, canvas)),
    el("div.more", {}, el("div.nums", {}, ...Object.values(F).map(c => c.node)), by, cond, el("div.go", {}, go, save, more)));
  const curves = new Map();

  async function curve(h) {
    if (!h.ready) { drawForce(canvas, null); return; }
    if (!curves.has(h.id)) {
      try { curves.set(h.id, await forceCurve(h.id, h.contact_time)); } catch { return; }
      while (curves.size > 60) curves.delete(curves.keys().next().value);
    }
    if (S.shown === h.id) drawForce(canvas, curves.get(h.id), h.force);
  }

  function show(fresh) {
    const h = hitOf(S.shown), none = !h;
    if (fresh) card.classList.remove("old");
    card.classList.toggle("empty", none);
    for (const b of [go, save, more]) b.disabled = none;
    if (none) {                                              // the same card with nothing in it: this is where the result comes
      put(title, "Last hit"); put(sub, "none yet"); put(big, "\u2013"); put(depth, "\u2013");
      for (const k in F) { F[k].v.replaceChildren("\u2013"); F[k].v._t = null; }
      by.replaceChildren(el("span", {}, "Limited by"), "", el("b", {}, "\u2013")); put(cond, "");
      drawForce(canvas, null);
      return;
    }
    put(title, S.live[0]?.id === h.id ? "Last hit" : h.saved === h.id ? "Saved hit" : "Earlier hit");
    sub.replaceChildren(spot(h), hitName(h)); sub._t = null;
    put(big, num(h.force)); put(depth, num(h.depth * 1000));
    if (fresh) { for (const c of ["flash", "fresh"]) card.classList.remove(c); void card.offsetWidth; card.classList.add("flash", "fresh"); }
    put(F.speed.v, num(h.speed, 1)); put(F.power.v, num(h.power / 1000, 1)); put(F.push.v, num(h.push)); put(F.impulse.v, num(h.impulse, 1));
    put(F.run.v, num(h.run_up === null || h.run_up === undefined ? NaN : h.run_up * 1000)); put(F.time.v, (h.separated === false ? "> " : "") + num(h.contact_time * 1000));
    const L = h.limited_by, held = L && L.joint && L.share >= 0.05;
    by.replaceChildren(el("span", {}, "Limited by"), held ? el("span.share", { title: "Share of the punch's work that this joint gave at a limit. Details has the others" }, `${num(L.share * 100)} % of ${h.pressed ? "push" : "punch"}`) : "",
      ...(held ? [el("b", {}, swatch(L.joint), NAMES[L.joint]), limiterWord(L.limiter)] : [el("b", {}, "Nothing")]));
    const hot = overHeat(h);
    cond.replaceChildren(el("span.with", {}, limitsText(h.limits, true), ...conditions({ ...h, winding: null, limits: { mode: "unlimited" } }).map(t => ", " + t)), hot ? el("span.word.hot", { title: "Hotter than the motor survives: a real one would have failed" }, `${NAMES[hot.joint]} ${num(hot.t)} \u00b0C`) : "");
    cond._t = null;
    save.disabled = !h.ready || !!h.saved;
    put(save, h.saved ? "Saved" : "Save");
    go.disabled = h.ready === false && !!h.lost;
    curve(h);
  }
  go.onclick = () => replay(S.shown);
  save.onclick = async () => { save.disabled = true; try { await post(`/api/hits/${S.shown}/save`, { label: hitName(hitOf(S.shown)) }); } catch (e) { bus.emit("notice", e.message); } };
  // a strike that did not land: what is on the card is not its result
  link.on("event", ({ event: e }) => { if (e.type === "miss") { card.classList.add("old"); put(title, e.text); put(sub, S.shown === null ? "" : `before: ${hitName(hitOf(S.shown))}`); } });

  // ---------------------------------------------------------------- recent
  const list = el("div.list"), cmp = el("button.btn.small.act", { type: "button", hidden: true, onclick: compare }, "Compare");
  const recent = el("section.recent", {}, el("header", {}, el("span", {}, "Recent hits"), cmp), list);
  function rows(fresh) {
    cmp.hidden = S.picked.size < 2;
    list.replaceChildren(...S.live.map(h => {
      const tick = el("input.check", { type: "checkbox", checked: S.picked.has(h.id), title: "Tick two to compare", "aria-label": `Compare hit ${h.id}`, onclick: e => e.stopPropagation(), onchange: () => bus.emit("pick", h.id) });
      const c = conditions(h);
      return el("div.hit" + (h.id === S.shown ? ".on" : ""), { onclick: () => bus.emit("show", h.id) }, tick, spot(h), el("span.n", {}, el("span.nm", {}, hitName(h)), c.length ? el("small", { title: c.join(", ") }, c.join(", ")) : null),
        el("span.f", {}, num(h.force), el("span.unit", {}, " N"), el("small", {}, `${num(h.depth * 1000)} mm`)),
        el("button.play", { type: "button", title: "Replay", "aria-label": `Replay hit ${h.id}`, onclick: e => { e.stopPropagation(); replay(h.id); } }, svg(PLAY)));
    }));
    if (fresh) list.scrollTop = 0;                           // the newest is what a hit is made for
  }
  const AT = 36;                                             // rem, the panel's width at which its text has its normal size
  // as high as the card is at the panel's width, as long as a few hits can be seen under it
  const high = (W, rem) => Math.min(W - Math.max(8.5 * rem, Math.min(13.4 * rem, W * 0.24)), 50.6 * rem * Math.min(Math.max(root.clientWidth / (AT * rem), 0.86), 1.6));
  root.append(new Split("side", "y", [{ id: "card", label: "Last hit", node: card, size: high, min: 11, w0: AT, h0: 50.3, lo: 0.8, hi: 1.8 },
    { id: "recent", label: "Recent hits", node: recent, size: () => null, min: 6.5, w0: AT, lo: 0.8, hi: 1.3 }]).node);
  bus.on("hits", fresh => { show(fresh === true); rows(fresh === true); });
  const again = () => { const h = hitOf(S.shown); h ? curve(h) : drawForce(canvas, null); };
  new ResizeObserver(again).observe(canvas);
  bus.on("zoom", again);
  show();
  return { curves };
}
