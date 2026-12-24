// Main: the arm, large, with Details under it.
import { el } from "../util.js";
import { bus } from "../store.js";
import { hitButton, strikeButtons, lockGrid, punchList, followSwitch, poseRow, padKinds } from "../ui/actions.js";
import { drawer } from "../ui/drawer.js";

export const main = { id: "main", label: "Main", width: 244, make({ stage, replay, tabs, punches, poses }) {
  const under = el("section", { id: "drawer" }), slot = el("div.slot"), D = drawer(under, { stage, replay, tabs });
  const edit = el("button.btn.edit", { type: "button", "aria-pressed": "false", title: "X, Y, Z in mm, tilt and turn in degrees", onclick: () => stage.select(!stage.selected) }, "Edit position, angle");
  bus.on("pad-selected", on => edit.setAttribute("aria-pressed", on));
  return {
    menu: el("div.menu", {}, hitButton(), ...strikeButtons(), el("h4", {}, "Punch"), punchList(punches), followSwitch(), el("h4", {}, "Pose"), poseRow(poses), ...lockGrid(), el("h4", {}, "Pad"), padKinds(() => stage.input._remember()), edit),
    node: el("div.view.view-main", {}, slot, under), slot, drawer: D,
    show: () => D.awake(true), hide: () => D.awake(false), step: D.step, replay: D.replay, go: what => what ? D.open(...what) : D.toggle(),
  };
} };
