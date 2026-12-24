// The live strip: what the arm does this moment, and what holds it.
import { el, put, flip, num, Calm } from "../util.js";
import { link } from "../link.js";
import { S, bus, NAMES, JOINTS, setWord } from "../store.js";
import { SPEEDS } from "./topbar.js";
import { heatSteps, heatBar } from "../stage/arm.js";
import { why } from "../why.js";
import { coolButton } from "./actions.js";

export function strip(hud) {
  const cell = (label, unit, cls = "") => { const v = el("span"); v.style.display = "contents"; return { v, node: el("div.v" + cls, {}, el("span", {}, label), el("b", {}, v, unit ? el("span.unit", {}, unit) : null)) }; };
  const live = el("div.live"), liveT = el("span.lt");
  live.append(el("i"), liveT);
  const speed = cell("Speed", "m/s"), push = cell("Steady push", "N"), power = cell("Power", "kW"), lim = cell("Limited by", "", ".lim");
  push.node.title = "Static push the arm could give into the pad from here";
  const word = el("span.word", { hidden: true }), sw = el("i.sw", { hidden: true });
  lim.v.parentNode.prepend(sw); lim.v.parentNode.append(word);
  const barT = el("em"), fill = el("i"), barL = el("span", {}, "Supply"), bar = el("div.bar", { hidden: true }, el("span", {}, barT, barL), el("u", {}, fill));
  const volts = cell("Bus", "V"), calm = new Calm();
  // what matters most stands first: where there is no room the last of them go
  const box = el("div.strip", {}, live, speed.node, push.node, power.node, lim.node, volts.node, bar);
  const cells = [live, lim.node, speed.node, power.node, push.node, volts.node, bar];
  cells.forEach((n, i) => { n.style.order = i; });
  /** As many of them as go beside each other in this view. Measured again when the view or what is in them has another width. */
  let room = "", said = "";
  const fit = () => {
    const wide = hud.clientWidth, key = `${wide}|${cells.map(n => +n.hidden).join("")}|${said}`;
    if (key === room || !wide || !box.isConnected) return;
    room = key;
    for (const n of cells) n.classList.remove("noroom");
    const w = cells.map(n => n.offsetWidth);
    let left = wide - 2 * box.offsetLeft - w[0], full = false;
    for (let i = 1; i < cells.length; i++) { left -= w[i]; full ||= left < 0; cells[i].classList.toggle("noroom", full); }
  };
  hud.append(box);

  let top = { speed: 0, power: 0, force: 0 }, next = 0;
  link.on("frame", f => { top.speed = Math.max(top.speed, f.speed); top.power = Math.max(top.power, f.power); top.force = Math.max(top.force, f.force); });
  bus.on("step", ({ now }) => {
    const f = S.frame;
    if (!f || box.hidden) return;
    const W = why(), on = W.joint !== null;
    put(lim.v, on ? NAMES[W.joint] : "Free"); put(lim.node.firstChild, W.hit ? "Hit limited by" : "Limited by");
    if (word.hidden === on) word.hidden = sw.hidden = !on;
    if (on) { setWord(word, W.limiter); if (sw._j !== W.joint) { sw._j = W.joint; sw.style.background = `var(--${W.joint})`; } }
    if (now < next) return;
    next = now + 0.1;                                  // ten times a second, the most since the last time
    said = `${W.joint}|${W.limiter}|${!!W.hit}`; fit();
    const slow = f.real < 0.95, s = SPEEDS.find(x => x[0] === S.speed);
    put(liveT, f.state === "trip" ? "TRIPPED" : slow ? `LIVE ${num(f.real, 2)}x` : S.speed === 1 ? "LIVE" : `LIVE ${s ? s[1] : S.speed}`);
    flip(live, "warn", f.state === "trip" || slow || S.speed !== 1);
    put(speed.v, num(top.speed, 1)); put(power.v, num(calm.at("power", top.power / 1000, now, 0.015, 0.01), 2));
    // with the fist on the pad, what it presses with is what matters
    put(push.node.firstChild, f.contact ? "Pushing" : "Steady push"); put(push.v, f.contact ? num(top.force) : Number.isFinite(f.push) ? num(calm.at("push", f.push, now, 3, 1)) : "\u2013");
    const cap = f.cap_w, has = Number.isFinite(cap) && cap > 0 || f.mode !== "unlimited" && S.limits?.max_current;
    volts.node.hidden = !S.limits?.sag;
    put(volts.v, num(f.bus_v, 1));
    bar.hidden = !has;
    if (has) {
      const most = Number.isFinite(cap) && cap > 0 ? cap : S.limits.max_current * 48, share = Math.min(Math.max(top.power / most, 0), 1);
      put(barT, `${num(top.power / 1000, 2)} of ${num(most / 1000, 1)} kW`);
      put(barL, most === S.limits?.budget ? "Target" : "Supply");
      fill.style.transform = `scaleX(${share.toFixed(3)})`;
      flip(bar, "full", share > 0.97);
    }
    top = { speed: 0, power: 0, force: 0 };
  });
  return box;
}

/** Trouble, in a few words, at the top of the view. */
export function banner(hud) {
  const text = el("span"), word = el("span.word"), box = el("div.banner", { hidden: true, role: "status" }, text, word);
  hud.append(box);
  let until = 0, stay = false;
  const show = (t, w, s) => { put(text, t); word.hidden = !w; put(word, w || ""); box.hidden = false; stay = s === Infinity; until = performance.now() + s * 1000; };
  link.on("event", ({ event: e }) => {
    if (e.type === "trip") show(e.text, "TRIPPED", 2.2);
    else if (e.type === "recovered") show("Recovered", null, 2.5);
    else if (e.type === "slow") show(e.text, null, 6);
  });
  link.on("engine", m => { S.engine = m; if (m.state === "restarting") show("Restarting", null, Infinity); else if (stay) box.hidden = true; });
  link.on("up", up => up ? stay && (box.hidden = true) : show("Reconnecting", null, Infinity));
  link.on("notice", m => show(m.text, null, 6));
  link.on("reply", m => { if (!m.ok) show(cap1(m.error), null, 3); });
  bus.on("notice", t => show(cap1(t), null, 4));
  setInterval(() => { if (!box.hidden && !stay && performance.now() > until) box.hidden = true; }, 200);
}
const cap1 = s => s ? s[0].toUpperCase() + s.slice(1) : "";

/** What the colours of the motors mean, and the button that cools them. */
export function heatKey(hud) {
  const ticks = heatSteps(), bar = el("i"), text = el("span"), button = coolButton("button.btn.small.chill");
  bar.style.background = heatBar(2);
  const over = el("div.toohot", { hidden: true }, text);
  const box = el("div.heatkey", { title: "Winding temperature" }, over, el("div.scale", {}, el("span", {}, "Motor heat"), el("div", {}, bar, el("p", {}, ...ticks.map((t, i) => el("span", {}, i === ticks.length - 1 ? `${t} \u00b0C` : String(t))))), button));
  hud.append(box);
  let next = 0;
  bus.on("step", ({ now, v }) => {
    if (now < next || !v.winding) return;
    next = now + 0.15;
    let k = -1;
    JOINTS.forEach((j, i) => { if (v.winding[i] > S.heat.fault[j] && (k < 0 || v.winding[i] > v.winding[k])) k = i; });
    if (over.hidden !== k < 0) over.hidden = k < 0;
    if (k >= 0) put(text, `${NAMES[JOINTS[k]]} over limit`);
    flip(button, "act", k >= 0);
  });
  return box;
}
