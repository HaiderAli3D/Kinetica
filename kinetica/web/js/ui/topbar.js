// Top bar: the tabs, the power behind the next punch, how fast time runs, and the menu.
import { el, put, svg, clamp } from "../util.js";
import { link } from "../link.js";
import { S, bus, keep, limitsText, paramText } from "../store.js";
import { CLOSE } from "./padcard.js";
import { Float, resetSizes } from "./split.js";
import { powerRows } from "./powerfields.js";
import { ZOOMS, zoom, setZoom } from "./zoom.js";
import { R as run, stop } from "../repeat.js";

export const SPEEDS = [[1, "1x"], [0.25, "1/4"], [0.1, "1/10"], [0.02, "1/50"]];

/** A row of choices, one of them on. */
export function seg(cls, label, items, pick) {
  const box = el("div." + cls, { role: "radiogroup", "aria-label": label });
  const set = v => { for (const b of box.children) b.setAttribute("aria-checked", b._v === v); };
  for (const [v, text, title] of items) {
    const b = el("button", { type: "button", role: "radio", title, onclick: () => pick(v) }, text);
    b.dataset.t = text;                                      // its room is that of the bold word, so that no choice moves when another is made
    b._v = v;
    box.append(b);
  }
  return { box, set };
}

/** The three ways the arm is fed. */
export const MODES = [
  ["unlimited", "Unlimited", "Only the motors' own torque and speed limits. Heat is shown but stops nothing"],
  ["real", "Real supply", "A supply with sag, current limit, overload and heat cutoff, and a firmware that keeps to a power budget"],
  ["custom", "Custom", "Choose each limit"],
];

/** Close a pop-up when something else is clicked. */
export function closing(pop, anchor, close) {
  const f = e => { if (!pop.contains(e.target) && !anchor.contains(e.target)) close(); };
  addEventListener("pointerdown", f, true);
  return () => removeEventListener("pointerdown", f, true);
}

export function topbar(root, { stage, showKeys, tabs }) {
  let pop = null, off = null, float = null;
  const shut = () => { float?.drop(); float = null; pop?.remove(); pop = null; off?.(); off = null; };
  const under = anchor => { pop.style.left = clamp(anchor.getBoundingClientRect().right - pop.offsetWidth, 8, innerWidth - pop.offsetWidth - 8) + "px"; };
  const open = (node, anchor) => {
    shut();
    pop = node;
    document.getElementById("app").append(pop);
    under(anchor);
    off = closing(pop, anchor, shut);
  };
  // stays: change a limit, hit, change it again. On Main the picture moves over for it; where the arm has a smaller place it lies over the view
  const dock = node => {
    shut();
    const main = tabs.now() === "main", over = main ? stage.box : document.getElementById("view");
    pop = node; over.append(pop);
    float = new Float("powercard", pop, pop.querySelector("header"), over, { home: () => ({ x: 14, y: 14 }), placed: at => stage.beside("power", main ? at : null) }); float.show(true);
  };
  bus.on("tab", shut);

  // ---------------------------------------------------------------- power
  const power = seg("seg", "Power", MODES, m => {
    if (m === "custom") {
      if (S.limits.mode !== "custom") link.send("limits", { mode: "custom" });
      if (tabs.now() === "power") return;                    // its menu has them all
      pop?.classList.contains("power-pop") ? shut() : custom();
    } else { shut(); link.send("limits", { mode: m }); }
  });
  const sum = el("span.sum");
  const changed = el("button.btn.small.changed", { type: "button", hidden: true, onclick: () => tabs.open("setup", "changed") });
  const mark = () => {
    const c = Object.entries(S.changed);
    changed.hidden = !c.length;
    put(changed, c.length === 1 ? paramText(...c[0]) : `${c.length} settings changed`);
    changed.title = c.map(x => paramText(...x)).join("\n");
  };
  const show = () => { power.set(S.limits.mode); put(sum, limitsText(S.limits)); };
  /** Docked at the left of the picture, which moves over: a limit can be changed and tried in one view. */
  const custom = () => {
    const rows = powerRows();
    dock(el("div.pop.power-pop", { role: "dialog", "aria-label": "Custom power" }, el("header", {}, "Custom power", el("button.x24", { type: "button", "aria-label": "Close", onclick: shut }, svg(CLOSE))), ...rows.nodes));
    off = rows.off;
  };

  // ---------------------------------------------------------------- speed
  const speed = seg("seg", "Speed", SPEEDS.map(([v, t]) => [v, t, `Live at ${t} speed`]), v => link.send("speed", { value: v }));

  // ---------------------------------------------------------------- menu
  const apply = () => { stage.impact.sound = S.ui.sound !== false; };
  bus.on("ui", apply);
  const menu = el("button.btn.small", { type: "button", "aria-haspopup": "menu", onclick: () => {
    if (pop?.classList.contains("menu-pop")) return shut();
    const sw = k => { const i = el("input.switch", { type: "checkbox", checked: S.ui[k] !== false, onchange: () => { keep({ [k]: i.checked }); bus.emit("ui"); } }); return i; };
    const item = (text, key, f) => el("button.item", { type: "button", onclick: () => { shut(); f(); } }, text, key ? el("kbd", {}, key) : null);
    const size = seg("seg.small", "Zoom", ZOOMS.map(z => [z, String(z), z === 100 ? "Ctrl 0" : null]), z => { setZoom(z); size.set(zoom()); if (pop) under(menu); });
    size.set(zoom());
    const node = el("div.pop.menu-pop", {},
      item("Keys", "?", showKeys), item("Settings", null, () => tabs.open("setup")), el("hr"),
      el("div.zoom", {}, el("span", {}, "Zoom", el("span.unit", {}, " %")), size.box), el("hr"),
      el("label", {}, "Sound", sw("sound")), el("label", {}, "Camera kick", sw("kick")), el("hr"),
      item("Reset view", "V", () => stage.rig.home()), item("Reset window", null, resetSizes), item("Reset arm and pad", null, () => link.send("reset")));
    open(node, menu);
  } }, svg('<path d="M4 7h16M4 12h16M4 17h16"/>'), "Menu");

  // a Repeat that runs is to be seen, and stopped, from every tab
  const count = el("b"), again = el("div.again", { hidden: true, role: "status" }, el("span", {}, "Repeat"), count, el("button.btn.small", { type: "button", title: "Esc", onclick: stop }, "Stop"));
  bus.on("repeat", () => { again.hidden = !run.on; root.classList.toggle("repeating", run.on); put(count, `${run.done} of ${run.times}`); });

  // in a narrow window the speeds fold into one box
  const fold = el("select.field.speeds", { "aria-label": "Speed", title: "Speed", onchange: () => link.send("speed", { value: +fold.value }) }, ...SPEEDS.map(([v, t]) => el("option", { value: v }, t)));
  // nothing that comes and goes stands to the left of a button: it would move from under the pointer
  root.append(el("div.bar", {}, el("span.mark", {}, "Kinetica"), tabs.nav,
    el("div.grp.power", {}, el("span.lab", {}, "Power"), power.box), sum, changed, again, el("span.space"),
    el("div.grp", {}, el("span.lab", {}, "Speed"), speed.box, fold),
    el("span.sim", { title: "Every number here is simulated. Nothing was measured." }, "SIMULATED"), menu));

  link.on("limits", show);
  const pace = () => { speed.set(S.speed); fold.value = S.speed; };
  link.on("speed", pace);
  link.on("params", mark);
  bus.on("ready", () => { show(); pace(); apply(); mark(); });
  return { shut: () => { const was = !!pop; shut(); return was; } };
}
