// Starts the window: asks the server what there is, builds the parts, opens the line.
import { link, get } from "./link.js";
import { wholeHit } from "./hitdata.js";
import { S, bus, keep, hitOf, countHits, NAMES, LIMIT, limiterWord, spot } from "./store.js";
import { el } from "./util.js";
import { keepWhy } from "./why.js";
import { Stage } from "./stage/stage.js";
import { Replay } from "./stage/playback.js";
import { topbar } from "./ui/topbar.js";
import { hitPanel, drawForce } from "./ui/hitcard.js";
import { tabbar } from "./ui/tabbar.js";
import { strip, banner, heatKey } from "./ui/strip.js";
import { padCard } from "./ui/padcard.js";
import { replayBar } from "./ui/replaybar.js";
import { keys, keyList } from "./ui/keys.js";
import { frame } from "./ui/frame.js";
import { pushGauge } from "./ui/pushgauge.js";
import { applyZoom } from "./ui/zoom.js";

const $ = id => document.getElementById(id);

async function start() {
  let st;
  for (;;) {
    try { st = await get("/api/state"); break; } catch { await new Promise(r => setTimeout(r, 400)); }
  }
  Object.assign(S, { ui: st.ui, pad: st.pads.pad, kinds: st.pads.kinds, power: st.power, limits: st.power.limits, custom: st.power.custom,
    live: st.live, saved: st.saved, speed: st.speed, heat: st.heat, reach: st.reach, changed: st.params_changed, fists: st.fists, fist: st.fist, version: st.version, punches: st.punches.filter(p => !p.hold), held: st.punches.filter(p => p.hold), ahead: st.punch_ahead, locks: st.locks });
  countHits(S.live, true);
  S.shown = S.live[0]?.id ?? null;
  const named = (e, [g, j] = e.group.split(".")) => j ? `${NAMES[j]} ${g === "body" ? "body " : ""}${e.label.toLowerCase()}` : g === "mass" && typeof e.value === "number" ? `${e.label} mass` : e.label;
  try { const P = await get("/api/params"); S.presets = P.presets; for (const e of P.entries) S.labels[e.key] = { label: named(e), unit: e.unit, base: e.default, source: e.source }; } catch { /* the keys will do */ }
  const idle = () => { S.idle = S.changed["supply.idle_w"] ?? S.labels["supply.idle_w"]?.base ?? 0; };
  idle();
  // first, so that everything built after this finds the newest values
  link.on("params", m => { S.changed = m.changed; idle(); });
  link.on("limits", m => { S.limits = m.limits; S.custom = m.custom; });
  link.on("speed", m => { S.speed = m.value; });
  link.on("fist", m => { S.fist = m.fist; });
  link.on("frame", f => { S.frame = f; });
  link.on("pad", m => { S.pad = m.pad; });
  link.on("punch_ahead", m => { S.ahead = m.punches; bus.emit("ahead"); });
  link.on("locks", m => { S.locks = m.locks; bus.emit("locks"); });
  link.on("details", m => { S.details = m; bus.emit("details", m); });

  applyZoom();
  const panel = frame($("app"), $("left")), tabs = tabbar($("view"));
  const stage = new Stage($("stage")), hud = $("hud");
  stage.hideChips(S.ui);
  bus.on("chip-done", k => { keep({ ["done." + k]: true }); setTimeout(() => stage.chips[k].remove(), 400); });

  /** at (s from contact): it stands there, instead of playing from the start. */
  let wish = 0;
  const replay = async (id, at) => {
    const h = hitOf(id), mine = ++wish;
    if (!h) return;
    try {
      const d = await wholeHit(id);
      if (mine !== wish) return;                             // something else was asked for in the meantime
      const R = new Replay(h, d, d.bodies.indexOf("forearm"));
      if (at !== undefined) R.go(at);
      stage.play(R);
    } catch (e) { bus.emit("notice", e.message); }
  };
  bus.on("live", () => { wish++; stage.toLive(); });
  const top = topbar($("top"), { stage, showKeys: keyList, tabs });
  const live = strip(hud);
  heatKey(hud);
  banner(hud);
  padCard(hud, stage);
  const bar = replayBar(hud, stage);
  // Details is about the hit on the card. Two ticked hits stay compared only until another is chosen or made
  const alone = () => { if (S.picked.size > 1) S.picked.clear(); };
  // the numbers of a hit: in the details under the arm on Main, on their own tab from everywhere else
  const PLACE = { arm: "motors", settings: "setup" };
  const details = (t, what) => tabs.now() === "main" ? tabs.open("main", [t, what]) : tabs.open(PLACE[t] || t, what);
  hitPanel($("side"), { replay, details: id => { bus.emit("show", id); details("hits"); }, compare: () => { S.shown = [...S.picked].map(hitOf).filter(h => h).sort((a, b) => b.t - a.t)[0]?.id ?? S.shown; details("hits"); bus.emit("hits"); } });
  pushGauge($("side"), stage);
  tabs.begin({ stage, replay, tabs, punches: S.punches, held: S.held, poses: st.poses }, panel.put);
  keys({ stage, top, bar, punches: S.punches, replayLast: () => stage.replay ? stage.toLive() : S.shown !== null && replay(S.shown), tabs });
  bus.on("replay", r => { live.hidden = !!r; });
  bus.on("open-tab", details);

  // ---------------------------------------------------------------- hits
  link.on("hit", ({ hit, gone = [] }) => {
    S.live = [hit, ...S.live.filter(h => h.id !== hit.id && !gone.includes(h.id))];
    countHits(S.live);
    for (const id of S.picked) if (!hitOf(id)) S.picked.delete(id);
    alone();
    S.shown = hit.id;
    keepWhy(hit);
    if (!stage.replay) stage.popForce(hit);
    bus.emit("hits", true);
  });
  link.on("hit_ready", ({ hit }) => { S.live = S.live.map(h => h.id === hit.id ? hit : h); countHits(S.live); bus.emit("hits"); });
  const refresh = async (met = false) => { const d = await get("/api/hits"); S.live = d.live; S.saved = d.saved; countHits(S.live, met === true); if (!hitOf(S.shown)) S.shown = S.live[0]?.id ?? null; bus.emit("hits"); };
  link.on("hits", refresh);
  bus.on("show", id => { alone(); S.shown = id; bus.emit("hits"); });
  bus.on("pick", id => {                               // two at most: a third takes the place of the first
    if (!S.picked.delete(id)) { S.picked.add(id); if (S.picked.size > 2) S.picked.delete(S.picked.values().next().value); }
    bus.emit("hits");
  });

  // ---------------------------------------------------------------- the line
  let first = true;
  link.on("hello", m => { S.pad = m.pad; S.limits = m.limits; if (!first) { refresh(true); get("/api/state").then(s => { S.ahead = s.punch_ahead; S.locks = s.locks; bus.emit("ahead"); bus.emit("locks"); }, () => {}); } first = false; bus.emit("hello"); });
  link.open();
  const warm = firstSight();
  await stage.load();
  warm.remove();
  S.ready = true;
  bus.emit("ready");
  bus.emit("hits");
  for (const n of st.notices) bus.emit("notice", n);
  window.kinetica = { stage, S, tabs };                      // for looking at from the console
}

/** What a hit brings up for the first time, painted once while the window loads: the first of each costs the desktop
    window a tenth of a second, which would fall in the middle of the first punch. */
function firstSight() {
  const c = el("canvas");
  const box = el("div.warm", { "aria-hidden": "true" }, ...Object.keys(LIMIT).map(limiterWord), el("div.tag.over", {}, el("span.word.hot", {}, "OVER LIMIT")), el("div.toast", {}, "Out of reach"),
    el("div.pop-force", {}, el("b", {}, "1,234,567,890"), el("span", {}, "N"), el("small", {}, "in 60 mm")), spot({ land: [0, 0] }), c);
  const go = el("button.btn.act.gohit", { type: "button", tabIndex: -1 }, "Hit pad");      // a colour that changes by itself is another thing that costs time once
  box.prepend(go);
  document.body.append(box);
  setTimeout(() => go.classList.add("busy"), 60);
  requestAnimationFrame(() => drawForce(c, { t: [-0.01, 0, 0.01, 0.02, 0.05], f: [0, 0, 900, 300, 0] }, 900));
  return box;
}

start().catch(e => { console.error(e); document.body.append(el("div.banner", {}, "Could not start: " + e.message)); });
