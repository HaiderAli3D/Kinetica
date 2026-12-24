// Hits: what happened in a hit, and how it differs from another. The charts are the page; the arm beside them stands
// where the pointer is on a chart.
import { el } from "../util.js";
import { S, bus, keep } from "../store.js";
import { seg } from "../ui/topbar.js";
import { Split } from "../ui/split.js";
import { hitsParts } from "../tabs/hits.js";
import { standing } from "../stand.js";

export const hits = { id: "hits", label: "Hits", width: 308, make({ stage, replay }) {
  const L = standing({ stage, replay });
  const P = hitsParts({ stage, replay }, { rows: "hitsview.row", chans: { get: () => !!S.ui.chansView, set: v => keep({ chansView: v || null }) },
    onChans: on => { right.show("facts", !on); right.show("chans", on); }, onPair: two => right.panes[1].box.style.setProperty("--w0", two ? 42 : 36), onPick: id => { L.forget(); replay(id); },
    onPoint: L.point, onLeave: L.leave, onKeep: L.keep });
  const slot = el("div.slot");
  const right = new Split("hitsview.y", "y", [{ id: "arm", label: "Arm", node: slot, size: () => null, min: 22 }, { id: "facts", label: "Hit numbers", node: P.facts, size: H => H * 0.5, min: 10, w0: 36, hi: 1.1 }, { id: "chans", label: "Channel list", node: P.chans, size: H => H * 0.5, min: 12, w0: 34, hi: 1.25 }]);
  const split = new Split("hitsview", "x", [{ id: "mid", label: "Charts", node: P.mid, size: () => null, min: 34, w0: 74, hi: 1.05 }, { id: "right", label: "Arm and numbers", node: right.node, size: W => W * 0.38, min: 26 }]);
  let by = ["t", "force", "speed"].includes(S.ui.hitSort) ? S.ui.hitSort : "t";
  const search = el("input.field", { type: "search", placeholder: "Search hits", "aria-label": "Search hits", oninput: () => P.look(search.value, by) });
  const sort = seg("seg.small.wide", "Sort", [["t", "Time", "Newest first"], ["force", "Force", "Hardest first"], ["speed", "Speed", "Fastest first"]], v => { by = v; sort.set(v); keep({ hitSort: v === "t" ? null : v }); P.look(search.value, by); });
  sort.set(by); P.look("", by);
  return { menu: el("div.menu.hitsmenu", {}, search, sort.box, P.list), node: el("div.view.hitsview", {}, split.node), slot, show: P.show, step: P.step, hide: L.back, replay: L.replay };
} };
