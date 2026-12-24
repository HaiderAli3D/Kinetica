// Motors: how close each motor works to what it can give. The arm at the left, a card for each motor beside it.
import { el, put, num, deg, rad, clamp, svg, Calm } from "../util.js";
import { link, want, hitData } from "../link.js";
import { PADLOCK, swings, S, bus, par, JOINTS, NAMES, hitOf, hitName, setWord, swatch } from "../store.js";
import { points, lock } from "../moves.js";
import { swivelRange } from "../swivel.js";
import { fetchCurves, motorCurves, topSpeed, mostOf, NEED } from "../motorlimits.js";
import { hitButton, strikeButtons, punchList, poseRow } from "../ui/actions.js";
import { powerRows } from "../ui/powerfields.js";
import { Split } from "../ui/split.js";
import { TorqueChart } from "../torquechart.js";
import { heatColor } from "../stage/arm.js";
import { limiterOf } from "../stage/playback.js";

const REST = 0.35;               // s without moving, and the arm is where it is going to be
const OFF = rad(1.2);            // and that is not where it was sent

/** What stands where the joints were sent, at q (rad): the pad, or else the post. */
function inTheWay(stage, q) {
  const { root, a1, a2, normal, half, kind } = stage.pad, r = stage.arm.fistR, [elbow, ...round] = points(q.map(deg)), fist = [0, 1, 2].map(i => (round[0][i] + round[1][i]) / 2), at = { x: 0, y: 0, z: 0 };
  if (kind === "none") return "POST";
  for (let k = 0; k <= 10; k++) {                            // along the forearm to the fist, whose middle stays as far off the pad as it is wide
    ["x", "y", "z"].forEach((c, i) => { at[c] = elbow[i] + (fist[i] - elbow[i]) * k / 10 - root.position[c]; });
    const on = v => Math.abs(v.x * at.x + v.y * at.y + v.z * at.z), out = normal.x * at.x + normal.y * at.y + normal.z * at.z;
    if (on(a1) < half + r + 0.01 && on(a2) < half + r + 0.01 && out < r + 0.02 && out > -0.2) return "PAD";
  }
  return "POST";
}

/** A slider and a number for an angle. get(): rad as it is now, set(rad). While a hand is on it, it shows what the hand asks for. */
function angleRow(name, label, lo, hi, get, set, joint = null) {
  const slide = el("input", { type: "range", min: 0, max: 1, step: 0.0005, "aria-label": name }), box = el("input.field", { type: "text", inputMode: "decimal", "aria-label": `${name}, degrees` });
  const why = el("span.word", { hidden: true, title: "In the way" }), key = joint && el("button.padlock", { type: "button", onclick: () => lock(joint) });
  const calm = new Calm();
  let held = false, sent = 0, wait = null, was = "", till = 0;
  const words = v => num(deg(v), 1).replace("\u2212", "-");
  const paint = v => { slide.value = clamp((v - lo) / (hi - lo), 0, 1); slide.style.setProperty("--at", slide.value * 100 + "%"); };
  const ask = v => { why.hidden = true; set(v); };
  const send = v => { clearTimeout(wait); const go = () => { sent = performance.now(); ask(v); }; performance.now() - sent > 25 ? go() : wait = setTimeout(go, 25); };
  slide.oninput = () => { held = true; const v = lo + slide.value * (hi - lo); slide.style.setProperty("--at", slide.value * 100 + "%"); box.value = words(v); send(v); };
  slide.onchange = () => { held = false; was = ""; slide.blur(); };
  box.onfocus = () => box.select();
  box.onchange = () => { const v = parseFloat(box.value.replace(",", ".").replace("\u2212", "-")); if (Number.isFinite(v)) ask(clamp(rad(v), lo, hi)); was = ""; box.blur(); };
  box.onkeydown = e => { if (e.key === "Enter") box.blur(); };
  const node = el("div.row.on.angle", {}, el("label", {}, label), why, key, el("span.num", {}, box, el("span.unit", {}, "\u00b0")), slide);
  let shut = false;
  return { node,
    /** A motor that is locked: its padlock is closed, and its slider stands. */
    lock(on) { shut = on; slide.disabled = box.disabled = on; key.replaceChildren(svg(on ? PADLOCK.on : PADLOCK.off)); key.setAttribute("aria-pressed", on); key.title = on ? "Locked. Click to let it go" : `Lock ${name.toLowerCase()} where it stands`; },
    get held() { return held; },
    /** The arm has come to rest short of what was asked: what stands there, for as long as it takes to read. */
    stopped(word) { put(why, word); why.hidden = false; till = performance.now() + 3000; was = ""; },
    show() {
      if (!why.hidden && !held && performance.now() > till) why.hidden = true;
      const v = calm.at(0, get(), performance.now() / 1000, 0.0012, 0.0017), t = words(v);
      if (held || document.activeElement === box || t === was) return;
      was = t; box.value = t; paint(v);
    },
    /** null: there is no way to go. */
    range(r) { slide.disabled = box.disabled = !r || shut; if (!r || held || r[0] === lo && r[1] === hi) return; [lo, hi] = r; was = ""; } };
}

// a shoulder that goes round and round has no ends: its slider has one turn, straight up to straight up
const TURN = 2 * Math.PI, round = r => r[1] - r[0] > TURN, ends = r => round(r) ? [-Math.PI, Math.PI] : r, here = (q, i) => S.joints && round(S.joints[i].range) ? q - TURN * Math.round(q / TURN) : q;

export const motors = { id: "motors", label: "Motors", width: 272, make({ stage, punches, poses }) {
  // ---------------------------------------------------------------- the menu: one joint at a time
  let goal = null, moved = null, still = 0;                  // goal: where the sliders have sent the arm, until something else does. moved: by which of them
  const asks = (row, f) => v => { bus.emit("live"); f(v); moved = { row, v, told: false }; still = 0; };
  const joints = JOINTS.map((j, i) => angleRow(NAMES[j], [swatch(j), NAMES[j]], ...ends(S.joints?.[i].range || [-1, 1]), () => here(goal ? goal[i] : S.frame.q[i], i),
    v => asks(joints[i], () => { const q = [...(goal || S.frame.q)]; q[i] = v; link.send("pose", { q }); goal = q; })(v), j));
  const locks = () => { JOINTS.forEach((j, i) => joints[i].lock(j in S.locks)); goal = null; if (!swings()) swivel.range(null); };
  const swivel = angleRow("Elbow swivel", "Elbow swivel", -Math.PI, Math.PI, () => S.frame.swivel, v => asks(swivel, () => link.send("swivel", { value: v }))(v));
  bus.on("locks", locks); locks();
  bus.on("joints", () => joints.forEach((r, i) => r.range(ends(S.joints[i].range))));
  link.on("sent", type => { if (["goal", "jog", "strike", "punch", "swivel", "reset", "pose"].includes(type)) goal = moved = null; });
  const long = k => par(`geometry.${k}_length`);
  let reach = 0;
  /** Where the arm has come to rest is what the sliders say: not where it was sent, if something stands there. */
  function settle(now, dt) {
    const f = S.frame, l = [long("upper_arm"), long("forearm")];
    if (now > reach && S.joints && l[0] && swings()) { reach = now + 0.1; if (Math.max(...f.w.map(Math.abs)) < 0.3) swivel.range(swivelRange(f.fist, f.swivel, l, S.joints.map(j => j.range))); }
    if (!moved || f.state !== "follow") return;
    still = Math.max(...f.w.map(Math.abs)) < 0.04 ? still + dt : 0;
    if (still < REST) return;
    const { row, v } = moved, i = joints.indexOf(row), off = i < 0 ? Math.abs(Math.atan2(Math.sin(v - f.swivel), Math.cos(v - f.swivel))) : Math.max(...goal.map((g, k) => Math.abs(g - f.q[k])));
    if (off > OFF && !moved.told) {
      const word = i < 0 ? "POST" : inTheWay(stage, goal);
      moved.told = true; row.stopped(word); if (word === "PAD") stage.tell("Pad in the way", stage.pad.root.position);
    }
    if (row.held) return;                                    // the hand may still take it back
    if (off > OFF) goal = null;
    moved = null;
  }
  const menu = el("div.menu", {}, hitButton(), ...strikeButtons(), el("h4", {}, "Joint angles"), ...joints.map(r => r.node), swivel.node, poseRow(poses), el("h4", {}, "Limit"), ...powerRows(["torque"]).nodes, el("h4", {}, "Punch"), punchList(punches, true));

  // ---------------------------------------------------------------- a card for each motor
  const cards = JOINTS.map((j, i) => {
    const word = el("span.word", { hidden: true }), hit = el("span.of"), chart = new TorqueChart(j), F = {}, N = {}, L = {};
    const value = (k, label, unit, title) => { F[k] = { v: el("b") }; return el("span", { title }, label, " ", F[k].v, el("span.unit", {}, unit)); };
    // its two limits, each now and at the most of the hit on the card
    const row = (k, f, label, unit, title) => { F[f] = { v: el("b") }; N[k] = el("b.share"); L[k] = el("b.share"); F[f].of = el("span"); return [el("span", { title }, label), el("span", {}, F[f].v, F[f].of, el("span.unit", {}, unit)), N[k], L[k]]; };
    const shares = el("div.shares", {}, el("span.of.two", {}, "% of limit"), el("span.of.now", {}, "Now"), hit,
      ...row("torque", "tau", "Torque", "N\u00b7m", "At the output, and of what the motor could give at that speed"), ...row("speed", "w", "Speed", "rad/s", "And of the motor's top speed at the voltage it had"));
    const node = el("div.pane.cardbox", {}, el("section.mcard", { "aria-label": NAMES[j] }, el("header", {}, el("b", {}, swatch(j), NAMES[j]), word), shares,
      el("div.vals", {}, value("q", "Angle", "\u00b0"), value("i", "Current", " A", "In the motor's windings, rms"), value("t", "Winding", " \u00b0C")), chart.node));
    return { j, i, node, N, L, hit, word, chart, F };
  });
  const slot = el("div.slot"), split = new Split("motors", "x", [{ id: "arm", label: "Arm", node: slot, size: W => W * 0.38, min: 26 }, { id: "cards", label: "Motor cards", node: el("div.mcards", {}, ...cards.map(c => c.node)), size: () => null, min: 38 }]);

  // the limit is worked out by the simulation's own motor, for the parameters as they are
  const share = () => S.limits.torque / 100;
  const draw = () => { const C = motorCurves(); if (C) for (const { j, chart } of cards) chart.curve({ v: C.v, speed: C.speed, ...C.joints[j] }, share()); };
  link.on("limits", draw);

  // the way of the hit on the card at the right, at its full rate: live frames are too far apart to show a punch
  let open = false, shown = null, R = null;
  const calm = new Calm();                                   // the motors tremble as real ones do; their numbers do not
  const wayOf = (ch, h, end) => {
    const M = mostOf(ch, h, end);
    for (const { j, chart, L, hit } of cards) {
      chart.path({ w: ch.ch[`j.${j}.w`], tau: ch.ch[`j.${j}.tau_em`], from: M.from, to: M.to });
      put(hit, hitName(h)); hit.title = `${hitName(h)}, the most in it`;
      for (const k of ["torque", "speed"]) put(L[k], num(Math.min(M[j][k], 9.99) * 100));
    }
  };
  async function hit() {
    const h = hitOf(S.shown);
    if (!open || R) return;
    if (!h || !h.ready) { if (!h) { shown = null; for (const c of cards) { c.chart.path(null); put(c.hit, "Last hit"); put(c.L.torque, "\u2013"); put(c.L.speed, "\u2013"); } } return; }
    if (shown === h.id) return;
    const id = shown = h.id;
    try { const [d] = await Promise.all([hitData(id, NEED, { rate: 2000 }), fetchCurves()]); if (shown === id && !R) wayOf(d, h, (h.contact_time || 0) + 0.02); } catch { if (shown === id) shown = null; }
  }
  bus.on("hits", hit);
  bus.on("curves", () => { draw(); shown = null; hit(); });

  return {
    menu, node: el("div.view", {}, split.node), slot,
    show() { open = true; want("motors", true); fetchCurves(); hit(); },
    hide() { open = false; want("motors", false); },
    replay(r) { R = r; shown = null; if (r) wayOf(r.d, r.hit, r.end); else hit(); },
    step({ now, dt, v }) {
      const f = S.frame, D = S.details?.channels;
      settle(now, dt);
      for (const r of [...joints, swivel]) r.show();
      for (const c of cards) {
        const { j, i, F } = c, val = n => R ? R.value(`j.${j}.${n}`) : D ? D[`j.${j}.${n}`] : NaN;
        const w = R ? val("w") : calm.at("w" + i, f.w[i], now, 0.12, 0.1), tau = R ? val("tau_em") : calm.at("tau" + i, f.torque[i], now, 1.4, 0.2), lim = R ? val("tau_limit") : f.torque_limit[i];
        c.chart.step(R ? R.t : f.t, w, tau, lim, !R);
        const k = R ? limiterOf(val("limited")) : f.limiter[i];
        if (k) { c.held = k; c.heldT = now; }
        const on = c.held && (k || !R && now - c.heldT < 0.35);          // long enough to read
        if (c.word.hidden === !!on) c.word.hidden = !on;
        if (on) setWord(c.word, link.tables.limiters[c.held]);
        if (now < (c.next || 0) && !R) continue;
        c.next = now + 0.08;
        put(c.N.torque, num(Math.min(Math.abs(tau) / Math.max(lim, 1e-6), 9.99) * 100));
        put(c.N.speed, num(Math.min(Math.abs(w) / topSpeed(j, R ? R.value("bus.v") : f.bus_v), 9.99) * 100));
        put(F.q.v, num(deg(R ? val("q") : calm.at("q" + i, f.q[i], now, 0.0012, 0.0017)), 1)); put(F.w.v, num(w, 1)); put(F.tau.v, num(tau, 1));
        // the limit each share is of
        const top = topSpeed(j, R ? R.value("bus.v") : f.bus_v); put(F.w.of, Number.isFinite(top) ? ` of ${num(calm.at("top" + i, top, now, 0.3, 0.1), 1)}` : ""); put(F.tau.of, Number.isFinite(lim) ? ` of ${num(calm.at("lim" + i, lim, now, 0.6, 0.2), 1)}` : ""); put(F.i.v, num(R ? val("i") : calm.at("i" + i, val("i"), now, 1.3, 0.2), 1));
        const T = v.winding[i];
        put(F.t.v, num(T)); F.t.v.style.color = T > 62 ? "#" + heatColor(T).getHexString() : "";
      }
    },
  };
} };
