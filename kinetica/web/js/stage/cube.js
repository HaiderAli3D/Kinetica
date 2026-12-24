// The view cube: shows which way the camera looks, and takes it to a side when clicked.
import { el, rad } from "../util.js";

// name, turn of the face (CSS), where the camera goes: az from the right side, el
const FACES = [
  ["Right", "rotateY(0deg)", 0, 0], ["Front", "rotateY(90deg)", 90, 0], ["Left", "rotateY(180deg)", 180, 0],
  ["Back", "rotateY(-90deg)", -90, 0], ["Top", "rotateX(90deg)", 0, 89.5], ["Floor", "rotateX(-90deg)", 0, -20],
];

export function viewCube(rig, into) {
  const cube = el("div.cube");
  for (const [name, turn, az, e] of FACES) {
    const b = el("button", { tabIndex: -1, onclick: () => rig.look(rad(az), rad(e)) }, name);
    b.style.transform = `${turn} translateZ(calc(var(--u) * 2.3))`;
    cube.append(b);
  }
  const words = el("div.views", {},
    ...[["Side", 0, 0], ["Front", 90, 4], ["Top", 0, 89.5]].map(([n, a, e]) => el("button", { onclick: () => rig.look(rad(a), rad(e)) }, n)),
    el("button", { onclick: () => rig.home() }, "Home"));
  const box = el("div.viewbox", {}, el("div.cube-space", {}, cube), words);
  into.append(box);
  let last = "";
  return () => {
    const t = `rotateX(${(-rig.now.el * 180 / Math.PI).toFixed(1)}deg) rotateY(${(-rig.now.az * 180 / Math.PI).toFixed(1)}deg)`;
    if (t !== last) cube.style.transform = last = t;
  };
}
