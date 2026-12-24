// The pad in numbers: what it is, where it stands and how it is turned. As a card over the view, and in pieces for a menu.
import { el, svg, num, deg, rad, flip } from "../util.js";
import { link } from "../link.js";
import { S, bus } from "../store.js";
import { padKinds } from "./actions.js";
import { Float } from "./split.js";

export const CLOSE = '<path d="M6 6l12 12M18 6L6 18"/>';

/** {kinds, place, angle, end: nodes, show(): writes the numbers} */
export function padParts(stage) {
  const fields = [];
  const field = (label, title, step, get, set, d = 0) => {
    const i = el("input.field", { type: "number", step, "aria-label": title });
    i.onfocus = () => { i.select(); stage.input._remember(); };
    i.onchange = () => { const v = parseFloat(i.value); if (Number.isFinite(v)) link.send("pad", set(v)); };
    i.onkeydown = e => { if (e.key === "Enter") i.blur(); };
    fields.push({ i, get, d });
    return el("label.q", { title }, label, i);
  };
  const at = k => v => ({ pos: S.pad.pos.map((o, i) => i === k ? v / 1000 : o) });
  const show = () => {
    if (S.pad) for (const f of fields) if (document.activeElement !== f.i) f.i.value = num(f.get(S.pad), f.d).replace(/\.0$/, "").replace("\u2212", "-").replace(/,/g, "");
  };
  return {
    show, kinds: padKinds(() => stage.input._remember()),
    place: el("div.xyz", {}, field("X mm", "To the robot's right, mm", 10, p => p.pos[0] * 1000, at(0)), field("Y mm", "Forward, mm", 10, p => p.pos[1] * 1000, at(1)), field("Z mm", "Up from the shoulder, mm", 10, p => p.pos[2] * 1000, at(2))),
    angle: el("div.xyz.two", {}, field("Tilt \u00b0", "Tilt, degrees, up is positive", 5, p => deg(p.tilt), v => ({ tilt: rad(v) }), 1), field("Turn \u00b0", "Turn about the upright, degrees", 5, p => deg(p.turn), v => ({ turn: rad(v) }), 1)),
    end: el("div.end", {}, el("button.btn.small", { type: "button", title: "Ctrl+Z", onclick: () => stage.input.back() }, "Undo"),
      el("button.btn.small", { type: "button", onclick: () => { stage.input._remember(); link.send("pad", { reset: true, kind: S.pad.kind === "none" ? S.ui.lastPad || "firm" : S.pad.kind }); } }, "Reset")),
  };
}

export function padCard(hud, stage) {
  const P = padParts(stage);
  const head = el("header", {}, "Pad", el("button.x24", { type: "button", "aria-label": "Close", onclick: () => stage.select(false) }, svg(CLOSE)));
  const box = el("section.padcard", { hidden: true, "aria-label": "Pad" }, head, P.kinds, P.place, P.angle, P.end);
  hud.append(box);
  // under the view cube, and beside it where there is no room under it. The picture moves over for a card at its side
  const float = new Float("padcard", box, head, stage.box, { placed: at => stage.beside("pad", at),
    home: (c, view) => { const under = document.querySelector(".viewbox")?.getBoundingClientRect(), top = view.getBoundingClientRect(), y = under ? under.bottom - top.top + 14 : 14, fits = y + c.offsetHeight < view.clientHeight - 8;
      return { x: view.clientWidth - c.offsetWidth - 14 - (fits || !under ? 0 : under.width + 14), y: fits ? y : Math.max(8, (view.clientHeight - c.offsetHeight) / 2) }; } });
  link.on("pad", () => { if (!box.hidden) P.show(); });
  bus.on("pad-selected", on => { box.hidden = !on; float.show(on); flip(box, "on", on); P.show(); });
  return box;
}
