// The tabs at the top. Opening one puts its menu and its view in place and moves the arm over, all within one picture:
// nothing is loaded or built again, and the arm goes on with whatever it was doing.
import { el } from "../util.js";
import { S, bus, keep } from "../store.js";
import { VIEWS } from "../views/index.js";
import { layoutFor } from "./frame.js";

export function tabbar(root) {
  const B = {}, V = {};
  let ctx = null, place = null, now = null;
  const nav = el("nav.views-nav", { role: "tablist", "aria-label": "Views" }, ...VIEWS.map((v, i) => B[v.id] = el("button", { type: "button", role: "tab", "aria-selected": "false", title: `Ctrl ${i + 1}`, onclick: () => open(v.id) }, v.label)));
  for (const v of VIEWS) B[v.id].dataset.t = v.label;
  const built = id => V[id] ||= VIEWS.find(v => v.id === id).make(ctx);

  function open(id, what) {
    if (!B[id]) return;
    if (id !== now) {
      const v = built(id), was = V[now], box = ctx.stage.box;
      ctx.stage.input.letGo();                                 // a hand that holds the fist or the pad lets go: they are about to move from under it
      if (now) { B[now].setAttribute("aria-selected", "false"); was.hide?.(); }
      now = id;
      B[id].setAttribute("aria-selected", "true");
      place(v.menu);
      v.node.style.visibility = "";
      root.append(v.node);
      layoutFor(id, VIEWS.find(x => x.id === id).width);
      v.slot.moveBefore ? v.slot.moveBefore(box, null) : v.slot.append(box);
      was?.node.remove();
      v.show?.();
      v.replay?.(ctx.stage.replay);                            // which may have begun, or ended, while another tab was open
      keep({ view: id });
      bus.emit("tab", id);
    }
    if (what !== undefined) V[id].go?.(what);
  }

  /** Lays a view out once, unseen and under the open one: the first time costs a tenth of a second, which nobody is to wait for. */
  const warm = id => {
    const { node } = built(id);
    node.style.visibility = "hidden"; root.prepend(node);
    setTimeout(() => { if (id !== now) node.remove(); node.style.visibility = ""; }, 150);
  };

  // a mark that has run its course goes, or it would run again when its place comes back on the screen
  const RUN = { toast: "on", force: "on", chill: "done", cooled: "cooled", bump: "bump", moved: "bump" };
  addEventListener("animationend", e => { const c = RUN[e.animationName]; if (c) e.target.classList.remove(c); });

  bus.on("step", x => V[now]?.step?.(x));
  bus.on("replay", r => V[now]?.replay?.(r));
  return {
    nav, open, now: () => now, at: i => VIEWS[i] && open(VIEWS[i].id),
    /** Once everything a tab needs is there. put(node): shows a menu. */
    begin(c, put) {
      ctx = c; place = put;
      open(B[S.ui.view] ? S.ui.view : VIEWS[0].id);
      // the others are made while nothing happens, so that the first look at one is as quick as any
      const later = VIEWS.map(v => v.id).filter(id => id !== now), next = () => { const id = later.shift(); if (id) { if (id !== now) warm(id); setTimeout(() => requestIdleCallback(next, { timeout: 3000 }), 200); } };
      bus.on("ready", () => requestIdleCallback(next, { timeout: 3000 }));
    },
  };
}
