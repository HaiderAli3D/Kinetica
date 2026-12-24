// Details: every technical number, in one place, at any height. Closed it is one button. The tabs of the window are at the
// top and nowhere else: what is chosen in here is a part of Details, and each part leads on to the tab that is about the same.
import { el, svg } from "../util.js";
import { want } from "../link.js";
import { S, bus, keep } from "../store.js";
import { armTab } from "../tabs/arm.js";
import { powerTab } from "../tabs/power.js";
import { heatTab } from "../tabs/heat.js";
import { hitsTab } from "../tabs/hits.js";
import { settingsTab } from "../tabs/settings.js";
import { grip } from "./split.js";
import { layout, drawerTo, drawerNow, keepDrawer } from "./frame.js";
import { remember } from "./split.js";
import { VIEWS } from "../views/index.js";

const TABS = [["arm", "Arm", armTab], ["power", "Power", powerTab], ["heat", "Heat", heatTab], ["hits", "Hits", hitsTab], ["settings", "Settings", settingsTab]];
const FULL = { arm: "motors", settings: "setup" };        // the tab at the top that goes with a part, where it has another name

export function drawer(root, ctx) {
  const body = el("div.tabbody"), T = {}, B = {};
  let now = null, on = false, dragged = false;         // on: Main is the open tab. A drag that ends on a tab is not a click on it
  const ask = () => want("drawer", on && now && now !== "settings" && now !== "hits");
  const open = name => {
    if (now === name) return;
    if (now) { T[now].hide?.(); T[now].node.remove(); B[now].setAttribute("aria-selected", "false"); }
    now = name;
    root.classList.toggle("open", !!name);
    keep({ tab: name });
    layout();
    title.setAttribute("aria-expanded", !!name);
    for (const n of [parts, full, shutB]) n.hidden = !name;
    if (name) full.textContent = `Open ${VIEWS.find(v => v.id === (FULL[name] || name)).label} tab`;
    ask();
    if (!name) return;
    if (!T[name]) T[name] = TABS.find(t => t[0] === name)[2](ctx);
    B[name].setAttribute("aria-selected", "true");
    body.replaceChildren(T[name].node);
    T[name].show?.();
  };
  const last = () => S.ui.lastTab || "arm", toggle = () => { if (now) { keep({ lastTab: now }); open(null); } else open(last()); };
  const title = el("button.title", { type: "button", "aria-expanded": "false", title: "T", onclick: () => { if (!dragged) toggle(); } }, svg('<path d="M6 15l6-6 6 6"/>'), "Details");
  const parts = el("div.seg.small", { role: "tablist", "aria-label": "Details", hidden: true }, ...TABS.map(([k, label]) => B[k] = el("button", { type: "button", role: "tab", "aria-selected": "false", onclick: () => { if (!dragged) open(k); } }, label)));
  const full = el("button.btn.small", { type: "button", hidden: true, onclick: () => ctx.tabs.open(FULL[now] || now) });
  const shutB = el("button.shut", { type: "button", hidden: true, onclick: () => open(null) }, svg('<path d="M6 9l6 6 6-6"/>'), "Close");
  const tabs = el("div.tabs", {}, title, parts, el("span.space"), full, shutB);

  // the edge can be dragged, and so can the strip of tabs: up opens, right down closes
  const to = h => {
    if (h < 60) { if (now) open(null); return; }
    if (!now) open(last());
    drawerTo(h);
  };
  let from = 0;
  const edge = grip({ axis: "y", label: "Details height", start: () => { from = drawerNow(); }, move: (dx, dy) => to(from - dy), end: moved => { if (moved && now) keepDrawer(); }, reset: () => { remember({ drawer: null }); layout(); } });
  root.append(edge, tabs, body);

  let drag = null;
  const start = e => { if (e.button === 0) drag = { y: e.clientY, h: drawerNow(), id: e.pointerId, on: false }; };
  const move = e => {
    if (!drag) return;
    const up = drag.y - e.clientY;
    if (!drag.on) {
      if (Math.abs(up) < 5) return;
      drag.on = true; edge.classList.add("on");
      try { root.setPointerCapture(drag.id); } catch { /* let go already */ }
    }
    to(drag.h + up);
  };
  const stop = () => {
    if (drag?.on) { dragged = true; setTimeout(() => { dragged = false; }, 60); if (now) keepDrawer(); bus.emit("sized"); }
    drag = null; edge.classList.remove("on");
  };
  tabs.addEventListener("pointerdown", start);
  addEventListener("pointermove", move); addEventListener("pointerup", stop); addEventListener("pointercancel", stop);

  const again = () => { const t = S.ui.tab; if (t && TABS.some(x => x[0] === t)) { S.ui.tab = null; open(t); } };
  S.ready ? again() : bus.on("ready", again);
  return {
    step: x => { if (now) T[now].step?.(x); }, replay: () => { if (now) T[now].replay?.(); },
    /** Main has come up, or gone. */
    awake: v => { on = v; ask(); if (v && now) T[now].show?.(); },
    open: (name, what) => { keep({ lastTab: name }); open(name); if (what) T[name].go?.(what); },
    tab: () => now,
    toggle,
  };
}
