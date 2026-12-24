// Keys, and the one page that lists them.
import { el, svg, U } from "../util.js";
import { link } from "../link.js";
import { JOINTS, S, bus, keep } from "../store.js";
import { CLOSE } from "./padcard.js";
import { hit, punch, press, pose, cool, lock } from "../moves.js";
import { stop } from "../repeat.js";
import { zoomBy } from "./zoom.js";
import { grip, recall, remember } from "./split.js";

const LIST = () => [
  ["Mouse", [["Drag fist", "Move the arm"], ["Drive fist into pad", "Hit it by hand"], ["Click pad", "Hit that spot"], ["Drag pad", "Move the pad"], ["Drag Tilt handle", "Angle the pad"],
    ["Wheel while dragging", "Nearer, further"], ["Drag elbow", "Swing the elbow"], ["Shift + drag fist", "Swing the elbow"], ["Shift + drag Tilt", "Steps of 15\u00b0"]]],
  ["View", [["Drag space", "Orbit"], ["Right drag", "Pan"], ["Wheel", "Zoom"], ["Double-click space", "Reset view"], ["V", "Reset view"]]],
  ["Arm", [["Space", "Hit pad"], ["Hold X", "Strike and push"], [`1 to ${Math.min(S.punches.length, 9)}`, "Punches"], ["G  R  F", "Guard, rest, reach"], ["W A S D  Q E", "Jog the fist"], ["C", "Cool motors"], ["Shift + 1 to 4", "Lock a motor"], ["L", "Unlock all"], ["Ctrl + Z", "Undo pad move"]]],
  ["Window", [["P", "Replay last hit"], ["K", "Play or pause"], ["\u2190  \u2192", "Step 1 ms"], ["Esc", "Back to live, stop Repeat"], ["Ctrl + 1 to 6", "Tabs"], ["Ctrl +  \u2212  0", "Zoom"], ["T", "Details"], ["M", "Sound"], ["?", "Keys"]]],
];
// from the robot's right side: left and right on the screen is back and forward
const JOG = { KeyD: [0, 1, 0], KeyA: [0, -1, 0], KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyE: [1, 0, 0], KeyQ: [-1, 0, 0] };

export function keyList() {
  const old = document.querySelector(".veil");
  if (old) return old.remove();
  const shut = () => veil.remove(), list = LIST();
  const col = L => el("div", {}, ...L.map(([h, rows]) => el("section", {}, el("h3", {}, h), ...rows.map(([a, b]) => el("p", {}, a, el("span", {}, b))))));
  const veil = el("div.veil", { onclick: e => { if (e.target === veil) shut(); } },
    el("div.keys", { role: "dialog", "aria-label": "Keys" }, el("header", {}, "Keys", el("button.btn.small.plain", { type: "button", "aria-label": "Close", onclick: shut }, svg(CLOSE))),
      el("div.cols", {}, col(list.slice(0, 2)), col(list.slice(2)))));
  document.getElementById("app").append(veil);
  const page = veil.querySelector(".keys"), size = k => page.style.setProperty("--u", `calc(1rem * ${Math.min(Math.max(k, 0.8), 1.8).toFixed(3)})`), now = () => parseFloat(getComputedStyle(page).getPropertyValue("--u")) / U(10);
  let from;                                                  // it stands in the middle, so its corner goes half as far as it grows
  size((recall("keys") ?? 0.25) * 4);
  page.append(grip({ axis: "xy", label: "Page size", start: () => { from = [now(), page.offsetWidth]; }, move: dx => size(from[0] * (from[1] + 2 * dx) / from[1]), end: moved => { if (moved) remember({ keys: now() / 4 }); }, reset: () => { remember({ keys: null }); size(1); } }));
}

export function keys({ stage, top, bar, punches, replayLast, tabs }) {
  const down = new Set();
  const jog = () => {
    const v = [0, 0, 0];
    for (const k of down) JOG[k].forEach((x, i) => { v[i] += x; });
    link.send("jog", { v });
  };
  // a box keeps the keys that it can take: a word any, a number its digits, a list the arrows. All others reach the arm
  const quiet = e => {
    const { tagName, type, inputMode } = e.target, arrow = e.key.startsWith("Arrow");
    if (type === "range") return arrow;
    if (tagName === "SELECT") return arrow || e.key === "Enter" || e.key === "Escape";
    if (tagName !== "INPUT" || type === "checkbox") return tagName === "TEXTAREA";
    return type !== "number" && inputMode !== "decimal" || e.key.length > 1 || /[\d.,+\-\u2212\u00b0]/.test(e.key) || type === "text" && /e/i.test(e.key) || e.ctrlKey || e.metaKey;
  };
  addEventListener("keydown", e => {
    // these work wherever the focus is: a tab, a size
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey || e.ctrlKey && e.key === "+") {
      const n = /^(?:Digit|Numpad)([1-9])$/.exec(e.code), by = { Equal: 1, NumpadAdd: 1, Minus: -1, NumpadSubtract: -1, Digit0: 0, Numpad0: 0 }[e.code] ?? { "+": 1, "=": 1, "-": -1 }[e.key];
      if (n || by !== undefined) { n ? tabs.at(n[1] - 1) : zoomBy(by); return e.preventDefault(); }
    }
    if (e.key === "Escape") stop();
    if (quiet(e)) { if (e.key === "Escape") e.target.blur(); return; }
    if (e.ctrlKey || e.metaKey) { if (e.code === "KeyZ") { stage.input.back(); e.preventDefault(); } return; }
    if (e.altKey) return;
    if (JOG[e.code]) { if (!e.repeat) { stage.toLive(); down.add(e.code); jog(); } return e.preventDefault(); }
    if (e.key === "Escape") {
      const veil = document.querySelector(".veil");
      if (veil) veil.remove(); else if (top.shut()) { /* closed the pop-up */ } else if (stage.replay) stage.toLive(); else stage.select(false);
      return;
    }
    if (e.key === "?") return keyList();
    if (e.repeat && e.code !== "ArrowLeft" && e.code !== "ArrowRight") { if (e.code === "Space") e.preventDefault(); return; }
    const n = "123456789".indexOf(e.key), to = { KeyG: "guard", KeyR: "rest", KeyF: "reach" }[e.code];
    if (e.code === "Space") { document.activeElement?.blur(); hit(); }
    else if (e.shiftKey && /^Digit[1-4]$/.test(e.code)) lock(JOINTS[e.code[5] - 1]);
    else if (e.code === "KeyL") lock("all", false);
    else if (e.code === "KeyX") press(true);
    else if (n >= 0 && punches[n]) punch(punches[n]);
    else if (to) pose(to);
    else if (e.code === "KeyC") cool();
    else if (e.code === "KeyV") stage.rig.home();
    else if (e.code === "KeyP") replayLast();
    else if (e.code === "KeyK") bar.toggle();
    else if (e.code === "ArrowLeft") bar.nudge(-1);
    else if (e.code === "ArrowRight") bar.nudge(1);
    else if (e.code === "KeyT") tabs.now() === "main" ? tabs.open("main", null) : tabs.open("main", [S.ui.lastTab || "arm"]);
    else if (e.code === "KeyM") { keep({ sound: S.ui.sound === false }); bus.emit("ui"); }
    else return;
    stage.impact.wake();
    e.preventDefault();
  });
  // Ctrl with the wheel is the same Zoom, or the browser would have one of its own. Over the arm it brings the arm nearer
  let turned = 0;
  addEventListener("wheel", e => {
    if (!e.ctrlKey || e.target.closest?.("#stage")) return;
    e.preventDefault();
    turned += e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
    if (Math.abs(turned) >= 80) { zoomBy(turned > 0 ? -1 : 1); turned = 0; }
  }, { passive: false });
  addEventListener("click", e => { const b = e.target.closest?.("button"); if (b && e.detail > 0 && document.activeElement === b) b.blur(); });      // the mouse has used it: no ring round it at the next key
  addEventListener("change", e => { if (e.target.tagName === "SELECT") e.target.blur(); }, true);      // something was chosen: the next key is the arm's
  addEventListener("keyup", e => { if (e.code === "KeyX") press(false); if (down.delete(e.code)) jog(); });
  document.addEventListener("visibilitychange", () => { if (document.hidden) press(false); });
  addEventListener("blur", () => { press(false); if (down.size) { down.clear(); jog(); } });
}
