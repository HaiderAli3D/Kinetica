// How large everything is drawn: the Zoom in the menu, and Ctrl with plus, minus and 0.
import { measure } from "../util.js";
import { S, bus, keep } from "../store.js";

export const ZOOMS = [80, 90, 100, 110, 125];          // %, 100 is the size as it comes
export const zoom = () => ZOOMS.includes(S.ui.zoom) ? S.ui.zoom : 100;

export function applyZoom() {
  document.documentElement.style.setProperty("--zoom", zoom() / 100);
  measure();
  for (const what of ["sizes", "sized", "zoom"]) bus.emit(what);
}
export function setZoom(v) { if (v === zoom()) return; keep({ zoom: v === 100 ? null : v }); applyZoom(); }
/** by: 1 larger, -1 smaller, 0 back to 100. */
export const zoomBy = by => setZoom(by ? ZOOMS[Math.min(Math.max(ZOOMS.indexOf(zoom()) + by, 0), ZOOMS.length - 1)] : 100);
