// Arm: one row a joint, then the fist, the limbs, the mount and the pad. Live, or at the replay's cursor.
import { el, put, num, U, unitOf, fontOf, Calm } from "../util.js";
import { S, JOINTS, NAMES, setWord, swatch } from "../store.js";
import { link } from "../link.js";
import { H, SPAN } from "../history.js";
import { Plot } from "../plot.js";
import { Split, Columns } from "../ui/split.js";
import { heatColor } from "../stage/arm.js";
import { limiterOf } from "../stage/playback.js";

const DEG = 180 / Math.PI;
const NUMBERS = 17.6, PLOTS = 12;      // rem, how high the numbers under the table are, and the least the plots under those need
// heading (it may break where there is a soft hyphen), unit, channel, scale, decimals, tooltip
const COLS = [
  ["Angle", "\u00b0", "q", DEG, 1], ["Speed", "rad/s", "w", 1, 2], ["Accel\u00aderation", "rad/s\u00b2", "a", 1, 0], ["Asked", "N\u00b7m", "tau_cmd", 1, 1, "Torque asked for"], ["Torque", "N\u00b7m", "tau_em", 1, 1, "Motor torque at the output"],
  ["Of limit", "%", null], ["Joint", "N\u00b7m", "tau_joint", 1, 1, "Torque on the joint after gearbox losses"], ["Gear\u00adbox", "N\u00b7m", "tau_gear", 1, 1, "Torque through the gearbox"], ["Volt\u00adage", "V", "v", 1, 1, "Voltage at the motor"], ["Phase current", "A", "i", 1, 1, "In the motor's windings, rms. The current from the bus is in Power"], ["Power", "W", "p_elec", 1, 0, "Electrical power from the bus"],
  ["Wind\u00ading", "\u00b0C", "t_winding", 1, 1], ["Case", "\u00b0C", "t_case", 1, 1], ["Radial", "N", "f_radial", 1, 0, "Bearing radial load"], ["Axial", "N", "f_axial", 1, 0, "Bearing axial load"], ["Over\u00adturn", "N\u00b7m", "m_overturn", 1, 1, "Bearing overturning moment"],
];
const GROUPS = [
  ["Fist", [["X, right", "mm", "fist.x", 1000, 0], ["Y, forward", "mm", "fist.y", 1000, 0], ["Z, up", "mm", "fist.z", 1000, 0], ["Speed", "m/s", "fist.speed", 1, 2], ["Acceleration", "m/s\u00b2", "fist.accel", 1, 0], ["Effective mass", "kg", "fist.meff", 1, 2], ["Kinetic energy", "J", "fist.ke", 1, 1]]],
  ["Limbs", [["Upper bending", "N\u00b7m", "limb.upper.m_bend", 1, 1], ["Upper twist", "N\u00b7m", "limb.upper.twist", 1, 1], ["Forearm bending", "N\u00b7m", "limb.fore.m_bend", 1, 1], ["Forearm twist", "N\u00b7m", "limb.fore.twist", 1, 1]]],
  ["Flanges", JOINTS.map(j => [`${NAMES[j]} bending`, "N\u00b7m", `j.${j}.m_flange`, 1, 1])],
  ["Mount", [["Shoulder force", "N", "mount.f", 1, 0], ["Shoulder moment", "N\u00b7m", "mount.m", 1, 1], ["Post base moment", "N\u00b7m", "post_base.m", 1, 1], ["Post twist", "N\u00b7m", "post_base.twist", 1, 1]]],
  ["Pad and reach", [["Fist force", "N", "target.force", 1, 0], ["Forearm force", "N", "target.forearm", 1, 0], ["Depth", "mm", "target.depth", 1000, 1], ["Bag swing", "\u00b0", "target.bag_angle", DEG, 1], ["Elbow swivel", "\u00b0", "@swivel", DEG, 0], ["Short of goal", "mm", "@gap", 1000, 0], ["Steady push", "N", "@push", 1, 0]]],
];

export function armTab({ stage }) {
  const cells = [];
  const head = el("tr", {}, el("th", {}, "Motor"), ...COLS.map(([h, u, , , , t]) => el("th", { title: t || h.replace("\u00ad", "") }, el("span", {}, h), el("span.unit", {}, u))), el("th.l", {}, "Limited by"));
  const rows = JOINTS.map(j => {
    const c = COLS.map(([, , ch]) => {
      if (ch) return el("td");
      const fill = el("i"), text = el("span");
      return Object.assign(el("td.share", {}, el("u", {}, fill), text), { fill, text });
    });
    const word = el("span.word"), by = el("td.l", {}, word);
    cells.push({ j, c, word });
    return el("tr", {}, el("th.l", {}, swatch(j), NAMES[j]), ...c, by);
  });
  const lists = [];
  const groups = el("div.groups", {}, ...GROUPS.map(([h, items]) => el("section", {}, el("h4", {}, h), ...items.map(([label, unit, ch, k, d]) => {
    const v = el("b");
    lists.push({ v, ch, k, d });
    return el("p", {}, el("span", {}, label), v, el("span.unit", {}, unit));
  }))));
  // where the drawer is tall enough: torque of each joint over the last seconds, inside what its motor can give
  let now0 = "now";
  const plots = JOINTS.map((j, i) => new Plot([{ name: "Torque", color: `var(--${j})` }, { name: "Limit", color: "#7f8994", dash: true }, { name: "", color: "#7f8994", dash: true }],
    { title: NAMES[j], unit: "N\u00b7m", span: 20, xText: v => v === 0 ? now0 : num(v) + (now0 === "now" ? " s" : " ms") }));
  const strip = el("div.jplots", {}, ...plots.map(p => p.node));
  // a column is as wide as the longest piece of its heading and the longest number that comes in it: no word and no number is cut
  const pen = el("canvas").getContext("2d");
  const wide = (words, more) => () => { const u = unitOf(table); pen.font = fontOf(table, 13.5, true); return Math.ceil(Math.max(...words.map(t => pen.measureText(t).width)) + (1.2 + more) * 10 * u) + 2; };
  const table = el("table.dense", {}, el("thead", {}, head), el("tbody", {}, ...rows));
  const box = el("div.armt", {}, table), widths = new Columns("armt", [{ id: "motor", w: 11, min: wide(Object.values(NAMES), 2.9) },
    ...COLS.map(([h, u, ch, , d]) => ({ id: ch || "share", w: ch === "a" ? 10.2 : ch ? 7.6 : 9.6, min: ch ? wide([...h.replace("\u00ad", "-\u00ad").split(/[\s\u00ad]/), u, ch === "a" ? "\u22121,234" : ch === "p_elec" ? "\u22121,234" : ch === "w" ? "\u221244.44" : ch[0] === "f" ? "\u2212999" : "\u2212130.0"], 0) : wide(["limit", "100"], 0) })),
    { id: "by", w: 10, min: wide(["TORQUE"], 3) }], { whole: true, onOver: () => split.layout() });
  // the table as high as it is, with all four motors, the numbers as high as they are, the plots where the drawer has room for them
  const high = () => { table.style.height = "0"; const h = table.offsetHeight; table.style.height = ""; return h + (table.classList.contains("over") ? 12 : 1); };
  const split = new Split("arm", "y", [{ id: "table", label: "Motor table", node: box, size: (H, rem) => Math.min(high() || 16.8 * rem, H - 4 * rem), min: 8, w0: 146, hi: 1.35 },
    { id: "groups", label: "Numbers", node: groups, size: (H, rem) => split.panes[2].on ? Math.min(NUMBERS, Math.max(8, (H - high()) / rem - PLOTS)) * rem : null, min: 4, w0: 128, h0: 19.6, hi: 1.4 },
    { id: "plots", label: "Plots", node: strip, size: () => split.panes[2].on ? null : 0, min: 10, w0: 122, hi: 1.2 }]);
  const node = el("div.tab", {}, split.node), roomy = () => { if (node.clientHeight) split.show("plots", node.clientHeight > high() + U(NUMBERS + PLOTS) * 10); };
  new ResizeObserver(roomy).observe(node);
  widths.attach(table);
  new ResizeObserver(() => split.layout()).observe(table.tHead);
  const past = R => {
    if (!strip.clientHeight) return;
    now0 = R ? "0" : "now";
    if (R) { plots.forEach((p, i) => { if (p.of !== R) { p.of = R; const c = n => R.d.ch[`j.${JOINTS[i]}.${n}`], lim = c("tau_limit"); p.marks = [{ x: 0 }]; p.still = (k, d) => d[R.i]; p.set(Array.from(R.d.t, t => t * 1000), [c("tau_em"), lim, Array.from(lim, v => -v)], [R.start * 1000, R.end * 1000]); } p.at(R.t * 1000, true); }); return; }
    const T = H.joint.t, end = T[T.length - 1] || 0, x = T.map(t => t - end);
    plots.forEach((p, i) => { p.of = null; p.marks = []; p.cursor = p.still = null; p.set(x, [H.joint["t" + i], H.joint["l" + i], H.joint["l" + i].map(v => -v)], [-SPAN.power + 1, 0]); });
  };
  // how far each trembles while the arm stands, in its own unit
  const calm = new Calm(), SHAKE = { q: 0.0012, w: 0.12, a: 40, tau_cmd: 1.6, tau_em: 1.4, tau_joint: 1.4, tau_gear: 1.4, v: 1, i: 1.3, p_elec: 12, f_radial: 6, f_axial: 6, m_overturn: 0.6, "fist.x": 4e-4, "fist.y": 4e-4, "fist.z": 4e-4, "fist.speed": 0.02, "fist.accel": 6, "fist.meff": 0.02, "@swivel": 0.002, "@push": 3 };
  let next = 0;
  return { node, step({ now }) {
    const R = stage.replay;
    if (now < next && !R) return;
    next = now + 0.1;
    const D = S.details?.channels, f = S.frame;
    const val = R ? n => R.value(n) : n => D ? D[n] : NaN, still = (n, v, k, d) => R ? v : calm.at(n, v, now, SHAKE[n] ?? SHAKE[n.split(".")[2]] ?? 0.6 * 10 ** (1 - d) / k, 10 ** -d / k);
    for (const { j, c, word } of cells) {
      COLS.forEach(([, , ch, k, d], i) => {
        if (!ch) {
          const s = Math.abs(still(`j.${j}.tau_em`, val(`j.${j}.tau_em`), 1, 1)) / Math.max(val(`j.${j}.tau_limit`), 1e-6);
          put(c[i].text, num(s * 100)); c[i].fill.style.transform = `scaleX(${Math.min(s || 0, 1).toFixed(3)})`;
          return;
        }
        const v = still(`j.${j}.${ch}`, val(`j.${j}.${ch}`), k, d);
        put(c[i], num(v * k, d));
        if (ch === "t_winding") c[i].style.color = v > 62 ? "#" + heatColor(v).getHexString() : "";
      });
      const k = link.tables.limiters[limiterOf(val(`j.${j}.limited`))];
      setWord(word, k); word.classList.toggle("free", k === "none");
    }
    for (const { v, ch, k, d } of lists) put(v, num(still(ch, ch[0] === "@" ? R ? NaN : f?.[ch.slice(1)] : val(ch), k, d) * k, d));
    past(R);
  } };
}
