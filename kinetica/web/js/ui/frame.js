// The window's own layout: the menu on the left, the view of the tab, the last hit on the right, and on Main the details
// under the view. Both side panels run from under the top bar to the bottom of the window.
// Shares of the window are remembered, the menu's for each tab. Whatever is asked for, the view keeps VIEW.
import { clamp, el, svg, U } from "../util.js";
import { S, bus, keep } from "../store.js";
import { grip, recall, remember } from "./split.js";

const VIEW = { w: 320, h: 240 };             // px, the least the view is left with
const BARS = 48 + 32;                        // top bar and the strip of Details, as in base.css
const RAIL = 28;                             // what is left of a menu that is put away
const css = document.documentElement.style;

let tab = "main", menuW = 212;               // the tab that is open, and how wide its menu comes
const now = { left: 0, side: 0, drawer: 0 };
const shut = () => S.ui.menus?.[tab] === false;
const least = { left: () => Math.min(U(150), innerWidth * 0.3), side: () => Math.min(U(200), innerWidth * 0.4), drawer: () => 90 };
const most = { left: () => Math.max(least.left(), Math.min(innerWidth * 0.45, innerWidth - VIEW.w - now.side)), side: () => Math.max(least.side(), innerWidth - VIEW.w - now.left), drawer: () => Math.max(60, innerHeight - U(BARS) - VIEW.h) };
const wide = px => Math.max(U(px), px * 0.8);      // at a small Zoom the words stop at their least size, and so do the side panels
const usual = { left: () => wide(menuW), side: () => wide(innerWidth < 1400 ? 272 : 292), drawer: () => innerHeight * 0.36 };
const whole = { left: () => innerWidth, side: () => innerWidth, drawer: () => innerHeight };
const id = k => k === "left" ? `left.${tab}` : k;
const fit = (k, v) => clamp(v, Math.min(least[k](), most[k]()), most[k]());
const wanted = k => fit(k, recall(id(k)) !== undefined ? recall(id(k)) * whole[k]() : usual[k]());
function set(k, v) { now[k] = v; css.setProperty(`--${k}-${k === "drawer" ? "h" : "w"}`, v.toFixed(1) + "px"); }

/** Sizes as remembered, for this window. The drawer has none while it is closed. */
export function layout() {
  now.left = shut() ? U(RAIL) : 0;
  set("side", wanted("side")); set("left", shut() ? U(RAIL) : wanted("left")); set("drawer", S.ui.tab ? wanted("drawer") : 0);
}
/** Another tab is open: its menu has a width of its own (of the design, px). */
export function layoutFor(name, width) { tab = name; menuW = width; menu(); layout(); }
/** The drawer h px high, for as long as the drag lasts; keepDrawer() remembers it. */
export const drawerTo = h => set("drawer", fit("drawer", h));
export const keepDrawer = () => remember({ drawer: now.drawer / innerHeight });
export const drawerNow = () => now.drawer;

let menu = () => {};
/** The two side panels. Returns the place of the menu: put() shows one. */
export function frame(app, left) {
  const box = el("div.pane.menubox"), rail = el("button.rail", { type: "button", title: "Show menu", onclick: () => put(false) }, svg('<path d="M9 6l6 6-6 6"/>'), el("span", {}, "Menu"));
  const hide = el("button.hide", { type: "button", onclick: () => put(true) }, svg('<path d="M15 6l-6 6 6 6"/>'), "Hide");
  left.append(box, hide, rail);
  menu = () => { const s = shut(); box.style.setProperty("--w0", menuW / 10); box.hidden = hide.hidden = s; rail.hidden = !s; };
  const put = away => { const m = { ...S.ui.menus }; if (away) m[tab] = false; else delete m[tab]; keep({ menus: Object.keys(m).length ? m : null }); menu(); layout(); };
  let from;
  const l = grip({ axis: "x", label: "Menu width", start: () => { from = now.left; }, end: moved => { if (moved && !shut()) remember({ [id("left")]: now.left / innerWidth }); }, reset: () => { remember({ [id("left")]: null }); put(false); },
    // drawn in to nothing it is put away, and pulled out again it is back
    move: dx => { const v = from + dx, away = v < least.left() * 0.6; if (away !== shut()) put(away); if (!away) set("left", fit("left", v)); } });
  const r = grip({ axis: "x", label: "Last hit width", start: () => { from = now.side; }, move: dx => set("side", fit("side", from - dx)), end: moved => { if (moved) remember({ side: now.side / innerWidth }); },
    reset: () => { remember({ side: null }); layout(); } });
  l.id = "left-grip"; r.id = "side-grip";
  app.append(l, r);
  addEventListener("resize", layout);
  bus.on("sizes", () => { menu(); layout(); });
  layout();
  return { put: node => box.replaceChildren(node) };
}
