// Replay in the same view: badge, timeline, speed.
import { el, put, svg, num, clamp, unitOf, fontOf } from "../util.js";
import { grip, recall, remember } from "./split.js";
import { bus, hitName } from "../store.js";
import { SPEEDS, seg } from "./topbar.js";
import { PLAY, PAUSE } from "./hitcard.js";

export function replayBar(hud, stage) {
  const name = el("span"), back = el("button.btn.small", { type: "button", onclick: () => stage.toLive() }, "Back to live");
  const badge = el("div.replaybadge", { hidden: true }, el("b", {}, "REPLAY"), name, back);
  const play = el("button.btn.act.playb", { type: "button" });
  const canvas = el("canvas"), track = el("div.track", { role: "slider", "aria-label": "Time", tabIndex: 0 }, canvas);
  const speed = seg("seg.small", "Replay speed", SPEEDS.map(([v, t]) => [v, t]), v => { R.rate = v; speed.set(v); keepRate = v; });

  const read = el("div.strip"); read.style.cssText = "position:static;background:none;box-shadow:none";
  const cell = (label, unit, w) => { const v = el("span"); v.style.display = "contents"; const n = el("div.v", {}, el("span", {}, label), el("b", {}, v, el("span.unit", {}, unit))); n.style.minWidth = w + "px"; read.append(n); return v; };
  const vf = cell("Force", "N", 84), vs = cell("Speed", "m/s", 78), vt = cell("Time", "ms", 82);
  // its curves can be pulled higher, up to half of the view
  let from = 0;
  const high = h => { bar.style.setProperty("--replay-h", clamp(h, 32, Math.max(40, stage.box.clientHeight * 0.5)).toFixed(0) + "px"); room(); };
  // the arm is framed above it
  const room = () => { const low = R && track.offsetHeight > 70 ? bar.offsetHeight + 26 : 0, g = stage.rig; if (g.low !== low) { g.low = low; if (g.isHome) g.ease(); } };
  const size = () => { const s = recall("replay"); if (s === undefined) { bar.style.removeProperty("--replay-h"); room(); } else high(s * stage.box.clientHeight); };
  const edge = grip({ axis: "y", label: "Timeline height", start: () => { from = track.offsetHeight; }, move: (dx, dy) => high(from - dy), end: moved => { if (moved) remember({ replay: track.offsetHeight / stage.box.clientHeight }); }, reset: () => { remember({ replay: null }); size(); } });
  const bar = el("div.replaybar", { hidden: true }, edge, play, track, read, speed.box);
  hud.append(badge, bar);
  new ResizeObserver(() => { if (!edge.classList.contains("on")) size(); }).observe(stage.box);
  bus.on("sizes", size);
  let R = null, keepRate = 0.1, held = false;

  const toggle = () => { if (!R) return; if (!R.playing && R.t >= R.end - 1e-6) R.t = R.start; R.playing = !R.playing; icon(); };
  const icon = () => { if (play._on !== R?.playing) { play._on = R?.playing; play.replaceChildren(svg(R?.playing ? PAUSE : PLAY)); play.setAttribute("aria-label", R?.playing ? "Pause" : "Play"); } };
  play.onclick = toggle;
  const seek = e => { const r = track.getBoundingClientRect(); R.t = R.start + clamp((e.clientX - r.left) / r.width, 0, 1) * (R.end - R.start); };
  track.onpointerdown = e => { held = R.playing ? "play" : "still"; R.playing = false; track.setPointerCapture(e.pointerId); seek(e); };
  track.onpointermove = e => { if (held) seek(e); };
  track.onpointerup = track.onpointercancel = () => { if (held === "play" && R && R.t < R.end) R.playing = true; held = false; };
  track.onkeydown = e => { const s = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (s) { nudge(s); e.stopPropagation(); } };
  const nudge = s => { if (R) { R.playing = false; R.t = clamp(R.t + s * 0.001, R.start, R.end); } };

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight, k = devicePixelRatio || 1;
    if (!w) return;
    if (canvas.width !== Math.round(w * k) || canvas.height !== Math.round(h * k)) { canvas.width = Math.round(w * k); canvas.height = Math.round(h * k); }
    const g = canvas.getContext("2d"), n = unitOf(canvas), U = px => px * n;
    g.setTransform(k, 0, 0, k, 0, 0);
    g.clearRect(0, 0, w, h);
    const X = t => (t - R.start) / (R.end - R.start) * w, base = h - U(14), T = R.d.t, F = R.d.ch["target.force"], V = R.d.ch["fist.speed"];
    const a = R.row(R.start), b = R.row(R.end), vm = Math.max(R.hit.speed * 1.15, 1);
    g.fillStyle = "#0c0f12"; g.beginPath(); g.roundRect(0, 0, w, base, 5); g.fill();
    const line = (A, top, color, fill) => {
      g.beginPath(); g.moveTo(0, base);
      const n = Math.max(1, Math.floor((b - a) / w / 2));
      for (let i = a; i <= b; i += n) { let v = A[i]; for (let q = i; q < i + n; q++) v = Math.max(v, A[q] ?? 0); g.lineTo(X(T[i]), base - v / top * (base - 5)); }
      if (fill) { g.lineTo(w, base); g.closePath(); g.fillStyle = fill; g.fill(); }
      g.strokeStyle = color; g.lineWidth = 1.6; g.stroke();
    };
    line(V, vm, "#8d97a2", null);
    line(F, R.hit.force * 1.05, "#fffaf0", "rgba(255,250,240,.2)");
    g.font = fontOf(canvas, 12);
    const mark = (t, text, side) => { g.fillStyle = "#aeb7c1"; g.fillRect(X(t), 0, 1, base + 3); g.textAlign = side; g.fillText(text, X(t) + (side === "left" ? U(6) : side === "right" ? -U(6) : 0), h - 2); };
    const close = X(R.hit.t_force) - X(0) < U(66);
    mark(0, "Contact", close ? "right" : "center"); mark(R.hit.t_force, "Peak", close ? "left" : "center");
    g.textAlign = "left";
    let at = U(8);
    if (w > U(380)) for (const [text, color] of [["Force", "#fffaf0"], ["Speed", "#8d97a2"]]) {       // which line is which
      g.fillStyle = color; g.fillRect(at, U(9), U(12), 2); at += U(16);
      g.fillStyle = "#cfd6dd"; g.fillText(text, at, U(14)); at += g.measureText(text).width + U(12);
    }
    const x = X(R.t);
    g.fillStyle = "#5ab2ff"; g.fillRect(x - 1, 0, 2, base); g.beginPath(); g.arc(x, 4, 4.5, 0, 7); g.fill();
  }
  bus.on("replay", r => {
    R = r;
    badge.hidden = bar.hidden = !r;
    stage.box.classList.toggle("replaying", !!r);
    size();
    if (r) { r.rate = keepRate; speed.set(keepRate); put(name, hitName(r.hit)); icon(); }
  });
  bus.on("step", () => {
    if (!R) return;
    icon(); draw();
    put(vf, num(R.value("target.force"))); put(vs, num(R.value("fist.speed"), 1)); put(vt, num(R.t * 1000, 1));
  });
  return { toggle, nudge };
}
