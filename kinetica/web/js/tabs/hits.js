// Hits: every hit of this session and the saved ones, any channel plotted, two side by side, and exports.
import { el, svg, num, cap, put, U } from "../util.js";
import { get, post } from "../link.js";
import { wholeHit } from "../hitdata.js";
import { S, bus, keep, JOINTS, NAMES, hitOf, hitName, limiterWord, swatch, conditions, limitsText, paramText, PADS } from "../store.js";
import { Plot } from "../plot.js";
import { PLAY } from "../ui/hitcard.js";
import { Split, Rows } from "../ui/split.js";
import { fetchCurves, motorCurves, mostOf } from "../motorlimits.js";

const SHOWN = { rad: ["\u00b0", 180 / Math.PI], m: ["mm", 1000], Pa: ["MPa", 1e-6], "N.m": ["N\u00b7m", 1], degC: ["\u00b0C", 1], "m/s^2": ["m/s\u00b2", 1], "rad/s^2": ["rad/s\u00b2", 1] };
const FIRST = ["target.force", "fist.speed", ...JOINTS.map(j => `j.${j}.tau_em`), "supply.p"];
const LINE = "var(--hit)";            // of two hits the first is drawn solid, the second dashed, in every plot
// what the channels of a motor are called here; the full name is in the tooltip
const SHORT = { tau_cmd: "Torque asked", tau_em: "Motor torque", tau_joint: "Joint torque", tau_limit: "Torque available", tau_gear: "Gearbox torque", i: "Phase current", p_elec: "Electrical power",
  m_flange: "Flange bending", f_radial: "Radial load", f_axial: "Axial load", m_overturn: "Overturning moment", v: "Voltage", i_branch: "Branch current", limited: "Limiter code" };
const jointName = c => SHORT[c.name.split(".")[2]] || cap(c.label.replace(/^\w+ /, ""));
const LIMITS = ["torque", "speed", "supply", "heat", "range"];
const FILM = { w: 1920, h: 1080, free: { top: 190, low: 190, side: 130 } };      // px, the size of a video whatever the window is like, and the room for its words

// label, unit, value of a hit, decimals
const NUMBERS = [
  ["Peak force", "N", h => h.force, 0], ["Stopped in", "mm", h => h.depth * 1000, 1], ["Impact speed", "m/s", h => h.speed, 2], ["Run-up", "mm", h => (h.run_up ?? NaN) * 1000, 0], ["Speed into pad", "m/s", h => h.speed_normal, 2],
  ["Peak power", "W", h => h.power, 0], ["Steady push", "N", h => h.push, 0], ["Impulse", "N\u00b7s", h => h.impulse, 1], ["Contact time", "ms", h => h.contact_time * 1000, 1], ["Time to peak", "ms", h => h.t_force * 1000, 1],
  ["Time to land", "ms", h => h.time_to_land * 1000, 0], ["Effective mass", "kg", h => h.effective_mass, 2], ["Landed across", "mm", h => h.land[0] * 1000, 1], ["Landed up", "mm", h => h.land[1] * 1000, 1], ["Missed by", "mm", h => h.miss === null ? NaN : h.miss * 1000, 1],
  ["Planned force", "N", h => h.predicted_force ?? NaN, 0], ["Planned, least", "N", h => h.predicted_range?.[0] ?? NaN, 0], ["Planned, most", "N", h => h.predicted_range?.[1] ?? NaN, 0], ["Forearm push", "N", h => h.forearm_force ?? NaN, 0],
  ["Mount moment", "N\u00b7m", h => h.mount_moment_peak, 1],
  ...JOINTS.map(j => [`${NAMES[j]} gearbox`, "N\u00b7m", h => h.tau_gear_peak?.[j], 1]), ...JOINTS.map(j => [`${NAMES[j]} heat`, "J", h => h.heat[j], 1]), ...JOINTS.map(j => [`${NAMES[j]} winding`, "\u00b0C", h => h.winding[j], 1]),
];

function save(blob, name) {
  const a = el("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 20000);
}

/** The pieces: list, facts (numbers and limiters), mid (tools and charts), chans (the channel list). Each place puts them together
    as it likes. opt: {rows: under which the height of the charts is kept, chans: whether the channel list is up {get, set}, onChans(on),
    onPair(two), onPick(id): a hit is clicked in the list, onPoint(id, s): the pointer is on a chart
    at that time from contact, onLeave(), onKeep(id, s): a click there}. */
export function hitsParts({ stage, replay }, opt) {
  let meta = null, plots = new Map(), view = null, A = null, B = null, drawn = "", asked = 0, words = [], order = "t";
  const shared = new Map(), most = new Map();                // most: of a hit, how near each motor came to its limits
  const chosen = () => S.ui.channels || FIRST;
  const names = () => new Map(meta.channels.map(c => [c.name, c]));

  // ---------------------------------------------------------------- the list
  const body = el("tbody");
  const list = el("div.scroll.hitlist", {}, el("table.dense", {}, el("thead", {}, el("tr", {}, el("th"), el("th.l", {}, "Hit"),
    ...[["Force", "N"], ["Stop", "mm"], ["Impact speed", "m/s"]].map(([h, u]) => el("th", {}, h, el("span.unit", {}, u))), el("th.l", {}, "Limited by"), el("th"))), body));
  function row(h) {
    if (h.damaged) return el("tr", {}, el("td"), el("td.l", { colSpan: 5 }, `${h.id}, unreadable`), el("td"));
    const tick = el("input.check", { type: "checkbox", checked: S.picked.has(h.id), "aria-label": "Compare", title: "Compare", onclick: e => e.stopPropagation(), onchange: () => bus.emit("pick", h.id) });
    return el("tr.pickable" + (h.id === S.shown ? ".on" : ""), { onclick: () => { bus.emit("show", h.id); opt.onPick?.(h.id); } }, el("td", {}, tick), el("td.l.nm", { title: [hitName(h), ...conditions(h)].join(", ") }, el("span.nmark", {}, hitName(h)), conditions(h).length ? el("small", {}, conditions(h).join(", ")) : null), el("td", {}, num(h.force)), el("td", {}, num(h.depth * 1000)), el("td", {}, num(h.speed, 1)),
      el("td.l.lim", {}, ...(h.limited_by.joint && h.limited_by.share >= 0.05 ? [swatch(h.limited_by.joint), cap(h.limited_by.label.toLowerCase())] : ["Nothing"])), el("td", {}, el("button.play", { type: "button", title: "Replay", "aria-label": "Replay", onclick: e => { e.stopPropagation(); replay(h.id); } }, svg(PLAY))));
  }
  const heading = t => el("tr.sec", {}, el("td.l", { colSpan: 7 }, t));
  // the words looked for, in the name and in what the hit was made with; the newest, hardest or fastest first
  const fits = h => words.every(w => `${hitName(h)} ${h.damaged ? h.id : `${h.name} ${conditions(h).join(" ")} ${h.limited_by.label}`}`.toLowerCase().includes(w));
  const pickOf = list => { const L = words.length ? list.filter(fits) : list; return order === "t" ? L : [...L].sort((a, b) => (b[order] ?? -1) - (a[order] ?? -1)); };
  function rows() {
    const part = (list, none) => { const L = pickOf(list); return L.length ? L.map(row) : [el("tr", {}, el("td"), el("td.l.none", { colSpan: 6 }, list.length ? "No match" : none))]; };
    body.replaceChildren(heading("This session"), ...part(S.live, "No hits yet"), heading("Saved"), ...part(S.saved, "Nothing saved"));
  }

  // ---------------------------------------------------------------- numbers and limiters
  const facts = el("div"), factbox = el("div.scroll.facts", {}, facts);
  /** The joints by how much of the punch they gave while something held them back. The first is the one on the card. */
  function bars(h, tag) {
    const J = JOINTS.map(j => ({ j, s: h.limited_by.joints[j] || {} })).map(x => ({ ...x, all: LIMITS.reduce((a, k) => a + (x.s[k] || 0), 0) })).sort((a, b) => b.all - a.all);
    const main = h.limited_by.share >= 0.05 ? h.limited_by.joint : null;
    const top = Math.max(...J.map(x => x.all), 0.01);
    return el("section.bars", {}, el("h4", { title: h.pressed ? "Share of the push that each joint gave at a limit" : "Share of the punch's work that each joint gave at a limit" }, "Limited by", tag, el("span.unit", {}, `% of ${h.pressed ? "push" : "punch"}`)),
      ...J.map(({ j, s: x, all }) => el("p" + (j === main ? ".main" : ""), {}, el("span", {}, swatch(j), NAMES[j]),
        el("u", {}, ...LIMITS.filter(k => x[k] > 0.004).map((k, n) => { const i = el("i", { title: `${cap(k)} ${num(x[k] * 100)} %` }); i.style.cssText = `width:${x[k] / top * 100}%;background:var(--${j});opacity:${n ? 0.55 : 1}`; return i; })),
        el("b", {}, num(all * 100)), el("span.words", {}, ...LIMITS.filter(k => x[k] > 0.02).sort((p, q) => x[q] - x[p]).slice(0, 2).map(limiterWord)))));
  }
  const SHARE = [["torque", "Torque"], ["speed", "Top speed"]];
  const share = (id, j, k) => (most.get(id)?.[j][k] ?? NaN) * 100;
  /** How near each motor came to its two limits. */
  const nearest = h => el("section.bars.near", {}, el("h4", { title: "The most in this hit: torque of what the motor had at that speed, speed of its top speed" }, "Peak", el("span.unit", {}, "% of limit")),
    el("p.th", {}, el("span"), ...SHARE.map(([, t]) => el("span", {}, t))), ...JOINTS.map(j => el("p", {}, el("span", {}, swatch(j), NAMES[j]), ...SHARE.map(([k]) => el("b", {}, num(share(h.id, j, k)))))));
  const dot = second => el("i.ab" + (second ? ".second" : ""));
  function numbers() {
    const h = hitOf(A), g = B !== null ? hitOf(B) : null;
    if (!h) { facts.replaceChildren(); return; }
    const label = el("input.field.name", { type: "text", value: h.label || "", placeholder: hitName(h), maxLength: 80, "aria-label": "Name", title: "Name",
      onchange: async () => { h.label = label.value.trim(); if (h.saved === h.id) { try { await post(`/api/hits/${h.id}/label`, { label: h.label }); } catch (e) { bus.emit("notice", e.message); } } } });
    const keepB = el("button.btn.small", { type: "button", disabled: !!h.saved || !h.ready, onclick: async () => { keepB.disabled = true; try { await post(`/api/hits/${h.id}/save`, { label: label.value.trim() || hitName(h) }); } catch (e) { bus.emit("notice", e.message); } } }, h.saved ? "Saved" : "Save");
    let sure = false;
    const del = el("button.btn.small", { type: "button", onclick: async () => {
      if (!sure) { sure = true; del.textContent = "Sure?"; setTimeout(() => { sure = false; del.textContent = "Delete"; }, 2500); return; }
      S.picked.delete(h.id);
      try { await post(`/api/hits/${h.id}`, {}, "DELETE"); } catch (e) { bus.emit("notice", e.message); }
    } }, "Delete");
    // what it was made with first, and what differs stands out
    const changes = x => Object.entries(x.params_changed || {}).map(p => paramText(...p)).join(", ") || "None";
    const with_ = [["Power", x => limitsText(x.limits, "one")], ["Pad", x => PADS[x.pad_kind]], ["Changed settings", changes]], long = (n, x, f) => n === "Power" ? limitsText(x.limits) : f(x);
    const t = el("table.dense" + (g ? ".cmp" : ""), {}, el("tbody", {}, g ? el("tr.sec", {}, el("td"), el("td", {}, dot(false), el("br"), hitName(h)), el("td", {}, dot(true), el("br"), hitName(g)), el("td", {}, "Change")) : null,
      ...with_.map(([n, f]) => el("tr.txt" + (g && f(h) !== f(g) ? ".differs" : ""), {}, el("td.l", {}, n), el("td", { title: long(n, h, f) }, f(h)), ...(g ? [el("td", { title: long(n, g, f) }, f(g)), el("td")] : []))),
      ...NUMBERS.map(([n, u, f, d]) => { const a = f(h), b = g ? f(g) : 0; return el("tr", {}, el("td.l", {}, n, el("span.unit", {}, " " + u)), el("td", {}, num(a, d)), ...(g ? [el("td", {}, num(b, d)), el("td.ch", {}, (b - a > 0 ? "+" : "") + num(b - a, d))] : [])); }),
      ...(g ? JOINTS.flatMap(j => SHARE.map(([k, t]) => { const a = share(A, j, k), b = share(B, j, k); return el("tr", {}, el("td.l", {}, `${NAMES[j]} ${t.toLowerCase()}`, el("span.unit", {}, " % of limit")), el("td", {}, num(a)), el("td", {}, num(b)), el("td.ch", {}, (b - a > 0 ? "+" : "") + num(b - a))); })) : []),
      el("tr", {}, el("td.l", {}, "Steady push by"), el("td", {}, h.push_by ? NAMES[h.push_by] : "\u2013"), ...(g ? [el("td", {}, g.push_by ? NAMES[g.push_by] : "\u2013"), el("td")] : []))));
    facts.replaceChildren(...(g ? [] : [el("div.namebar", {}, label, keepB, del)]), bars(h, g ? el("span.of", {}, dot(false), hitName(h)) : null), ...(g ? [bars(g, el("span.of", {}, dot(true), hitName(g)))] : [nearest(h)]), t);
  }

  // ---------------------------------------------------------------- channels
  const search = el("input.field", { type: "search", placeholder: "Search", "aria-label": "Search channels", oninput: () => channels() }), chans = el("div"), chanbox = el("div.scroll.chans", {}, chans);
  const none = el("button.btn.small", { type: "button", onclick: () => { keep({ channels: null }); channels(); plan(); } }, "Default");
  const toggle = (list, on) => {
    const now = new Set(chosen());
    for (const n of list) on ? now.add(n) : now.delete(n);
    keep({ channels: [...now] });
    channels(); plan();
  };
  function channels() {
    if (!meta) return;
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean), on = new Set(chosen()), out = [];
    const fits = c => words.every(w => `${c.name} ${c.label} ${c.unit}`.toLowerCase().includes(w));
    for (const g of meta.groups) {
      const all = meta.channels.filter(c => c.group === g.id), hits = all.filter(fits);
      if (!hits.length) continue;
      out.push(el("h4", {}, g.label));
      if (g.id === "joint") {
        out.push(el("div.who4", {}, ...JOINTS.map(j => { const b = el("b", {}, NAMES[j][0]); b.style.background = `var(--${j})`; return el("span", {}, b, NAMES[j]); })));
        for (const short of new Set(hits.map(c => c.name.split(".")[2]))) {
          const four = JOINTS.map(j => `j.${j}.${short}`), c = all.find(x => x.name === four[0]);
          const text = jointName(c), every = four.every(n => on.has(n));
          out.push(el("div.ch4", { title: `${cap(c.label.replace(/^\w+ /, ""))}\nj.*.${short}${c.unit ? ", " + c.unit : ""}` }, el("button", { type: "button", onclick: () => toggle(four, !every) }, text), ...JOINTS.map((j, i) => {
            const b = el("button.j", { type: "button", "aria-pressed": on.has(four[i]), title: `${NAMES[j]} ${text.toLowerCase()}`, "aria-label": `${NAMES[j]} ${text.toLowerCase()}`, onclick: () => toggle([four[i]], !on.has(four[i])) }, NAMES[j][0]);
            b.style.setProperty("--c", `var(--${j})`);
            return b;
          })));
        }
      } else for (const c of hits) {
        const i = el("input.check", { type: "checkbox", checked: on.has(c.name), onchange: () => toggle([c.name], i.checked) });
        out.push(el("label.ch1", { title: `${c.name}${c.unit ? ", " + c.unit : ""}` }, i, c.label.replace(/ \(.*/, "")));
      }
    }
    chans.replaceChildren(...(out.length ? out : [el("p.none", {}, "No match")]));
  }

  // ---------------------------------------------------------------- plots
  // the same charts serve for one hit after another: only other channels, or a comparison, need others
  const form = () => `${chosen().join()}|${B === null ? "" : `${A},${B}`}`;
  let planned = null;
  const grid = el("div.scroll.plots"), heights = new Rows(opt.rows, grid);
  function plan() {
    if (!meta) return;
    planned = form();
    for (const p of plots.values()) p.destroy();
    plots.clear();
    const M = names(), two = B !== null;
    for (const n of chosen()) {
      const c = M.get(n);
      if (!c) continue;
      const key = c.joint ? "j." + n.split(".")[2] + (two ? "." + c.joint : "") : n;      // two hits: a plot for each joint, on one scale
      (plots.get(key) || plots.set(key, []).get(key)).push(c);
    }
    for (const [key, list] of [...plots]) {
      list.sort((a, b) => JOINTS.indexOf(a.joint) - JOINTS.indexOf(b.joint));
      const c = list[0], [unit, k] = SHOWN[c.unit] || [c.unit, 1], joint = !!c.joint;
      // the speed of a joint is drawn against the top speed of its motor
      const top = joint && c.name.endsWith(".w") ? Math.max(...list.map(x => motorCurves()?.joints[x.joint].top || 0)) : 0;
      const lines = [];
      for (const which of two ? [0, 1] : [0]) for (const x of list) lines.push({ name: joint && !two ? NAMES[x.joint][0] : "", full: `${joint ? NAMES[x.joint] : c.label}${two ? ", " + hitName(hitOf(which ? B : A)) : ""}`, color: joint ? `var(--${x.joint})` : LINE, dash: which === 1, ch: x.name, k, which });
      const label = joint ? (two ? `${NAMES[c.joint]} ${jointName(c).toLowerCase().replace("motor torque", "torque")}` : jointName(c)) : c.label;
      const p = new Plot(lines, { title: label.replace(/ \(.*/, ""), unit, sync: "hits", xText: v => num(v), xUnit: "ms", few: list.length > 2, range: top ? () => [-top * 1.12, top * 1.12] : joint && two ? () => shared.get(key.split(".")[1]) || [0, 1] : undefined, onZoom: (a, b) => { view = a === null ? null : [a, b]; fill(); }, onPoint: opt.onPoint && (ms => { if (A !== null) opt.onPoint(A, ms / 1000); }), onLeave: opt.onLeave, onPick: opt.onKeep && (ms => { if (A !== null) opt.onKeep(A, ms / 1000); }), levels: top && [{ y: top, text: `Top speed ${num(top, 1)}` }, { y: -top, text: "" }], close: () => toggle(list.map(x => x.name), false) });
      p.lines = lines;
      plots.set(key, p);
    }
    grid.replaceChildren(...[...plots.values()].map(p => heights.add(p.node)));
    if (!plots.size) grid.replaceChildren(el("p.none", {}, "Pick a channel"));
    fill();
  }
  const load = id => id === null ? null : wholeHit(id);
  async function fill() {
    const me = ++asked;
    let a, b;
    try { [a, b] = await Promise.all([load(A), load(B)]); } catch (e) { if (me === asked) bus.emit("notice", e.message); return; }
    if (me !== asked || !a || !grid.isConnected) return;
    const fresh = [[A, a], [B, b]].filter(([id, d]) => d && !most.has(id));
    for (const [id, d] of fresh) most.set(id, mostOf(d, hitOf(id)));
    if (fresh.length && !facts.contains(document.activeElement)) numbers();
    const span = h => [-(h.time_to_land ?? 0.25) - 0.03, Math.max((h.contact_time || 0) + 0.08, 0.12)];
    const h = hitOf(A), s = span(h), q = b ? span(hitOf(B)) : s, full = [Math.min(s[0], q[0]) * 1000, Math.max(s[1], q[1]) * 1000];
    shared.clear();
    if (b) for (const [key, p] of plots) if (key.startsWith("j.")) {
      const k = key.split(".")[1], r = shared.get(k) || [0, 0];
      for (const l of p.lines) for (const v of (l.which ? b : a).ch[l.ch]) { if (v * l.k < r[0]) r[0] = v * l.k; if (v * l.k > r[1]) r[1] = v * l.k; }
      shared.set(k, r);
    }
    for (const [k, r] of shared) { const p = (r[1] - r[0]) * 0.07 || 1; shared.set(k, [r[0] - (r[0] < 0 ? p : 0), r[1] + p]); }
    for (const p of plots.values()) {
      const x = a.x;
      const cols = p.lines.map(l => {
        const d = l.which ? b : a, v = d.ch[l.ch];
        if (!l.which || d.x.length === x.length && Math.abs(d.x[0] - x[0]) < 0.05) return l.k === 1 ? v : Array.from(v, y => y * l.k);
        let i = 0;                                      // the second hit at the first one's times
        return x.map(t => { while (i < d.x.length - 1 && d.x[i + 1] <= t) i++; return t < d.x[0] || t > d.x[d.x.length - 1] ? null : v[i] * l.k; });
      });
      p.marks = [{ x: 0 }]; p.peak = !b || p === plots.values().next().value; p.still = (k, d) => { let m = null; for (const v of d) if (v !== null && (m === null || Math.abs(v) > Math.abs(m))) m = v; return m; };
      p.set(x, cols, view || full);
    }
  }

  // ---------------------------------------------------------------- exports
  const file = ext => `kinetica-${[A, B].filter(x => x !== null).map(x => hitName(hitOf(x)).replace(/[^\w-]+/g, "-")).join("-and-")}-SIMULATED.${ext}`;
  const title = () => { const h = hitOf(A), g = B !== null ? hitOf(B) : null, t = x => `${hitName(x)}, ${num(x.force)} N stopped in ${num(x.depth * 1000)} mm`; return `SIMULATED, Kinetica   ${t(h)}${g ? "   and   " + t(g) : ""}`; };
  async function png() {
    const list = [...plots.values()], k = devicePixelRatio || 1, W = 940, H = 320, cols = list.length > 1 ? 2 : 1, c = el("canvas");
    c.width = W * cols * k; c.height = (52 + H * Math.ceil(list.length / cols)) * k;
    const g = c.getContext("2d"), font = "Bahnschrift, 'Segoe UI', sans-serif";
    g.scale(k, k); g.fillStyle = "#171b20"; g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = "#eef2f5"; g.font = `600 19px ${font}`; g.fillText(title(), 18, 33);
    g.font = `14px ${font}`; g.fillStyle = "#aeb7c1"; g.textAlign = "right"; g.fillText("ms from contact", W * cols - 20, 33); g.textAlign = "left";
    for (const [i, p] of list.entries()) {
      const x = (i % cols) * W, y = 52 + Math.floor(i / cols) * H;
      p.u.setSize({ width: W - 30, height: H - 36 });      // drawn again at the size of the picture, not blown up
      await new Promise(r => setTimeout(r));
      let at = x + 18;
      const say = (t, color, bold) => { g.font = `${bold ? "600 " : ""}15px ${font}`; g.fillStyle = color; g.fillText(t, at, y + 20); at += g.measureText(t).width + 14; };
      say(`${p.opt.title}${p.opt.unit ? ", " + p.opt.unit : ""}`, "#eef2f5", true);
      for (const l of p.lines) if (l.name) { g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(l.color.slice(4, -1)); g.fillRect(at, y + 10, 12, 10); at += 17; say(l.name.length === 1 ? l.full.split(",")[0] : l.name, "#aeb7c1"); }
      g.drawImage(p.u.ctx.canvas, x + 12, y + 28, W - 30, H - 36);
      p.fit();
    }
    c.toBlob(b => save(b, file("png")));
  }
  async function video() {
    if (stage.shot) return;
    const type = ["video/mp4;codecs=avc1.640033", "video/mp4", "video/webm;codecs=vp9", "video/webm"].find(t => MediaRecorder.isTypeSupported(t));
    const name = file(type.includes("mp4") ? "mp4" : "webm"), back = stage.studio(FILM.w, FILM.h, FILM.free);
    const share = el("span"), over = el("div.filming", {}, share, el("button.btn.small", { type: "button", onclick: () => { keepIt = false; } }, "Cancel"));
    let keepIt = true;
    put(share, "Recording"); stage.box.append(over);
    vid.textContent = "Recording"; vid.disabled = true;
    const end = () => { stage.onDraw = null; over.remove(); back(); vid.textContent = "Video"; vid.disabled = false; };
    const old = stage.replay;
    await replay(A);
    const R = stage.replay;
    if (!R || R === old) return end();
    // the whole way of the fist is in the picture, from the pose it is thrown from
    const at = (n, s) => R.d.ch["fist." + n][R.row(R.start + (R.end - R.start) * s)];
    stage.frame(Array.from({ length: 24 }, (_, i) => ["x", "y", "z"].map(n => at(n, i / 23))).flatMap(([x, y, z]) => [[x, y, z - 0.08], [x, y, z + 0.08]]));
    const c = el("canvas"), g = c.getContext("2d");
    c.width = FILM.w; c.height = FILM.h;
    const rec = new MediaRecorder(c.captureStream(60), { mimeType: type, videoBitsPerSecond: 16e6 }), parts = [];
    rec.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
    rec.onstop = () => { if (keepIt) save(new Blob(parts, { type }), name); };
    // something else asked of the arm ends the film with no file
    const stop = whole => { keepIt = keepIt && whole; end(); if (rec.state !== "inactive") rec.stop(); };
    let tail = 0;
    stage.onDraw = () => {
      if (!keepIt || stage.replay !== R) return stop(false);
      g.drawImage(stage.canvas, 0, 0, FILM.w, FILM.h);
      captions(g, R);
      put(share, `Recording ${num((R.t - R.start) / (R.end - R.start) * 100)} %`);
      if (!R.playing && R.t >= R.end && ++tail > 50) stop(true);
    };
    R.t = R.start; R.playing = true;
    rec.start(200);
  }
  /** The words of a film, sized for its 1080 lines. */
  function captions(g, R) {
    const h = R.hit, face = "Bahnschrift, 'Segoe UI', sans-serif", { w: W, h: H } = FILM, x0 = 56;
    const say = (t, x, y, px, color, bold) => { g.font = `${bold ? "600 " : ""}${px}px ${face}`; g.fillStyle = color; g.fillText(t, x, y); return x + g.measureText(t).width; };
    const band = g.createLinearGradient(0, H - 240, 0, H);   // the words read over whatever stands behind them
    band.addColorStop(0, "rgba(10,12,15,0)"); band.addColorStop(0.45, "rgba(10,12,15,.72)"); band.addColorStop(1, "rgba(10,12,15,.86)");
    g.fillStyle = band; g.fillRect(0, H - 240, W, 240);
    g.textAlign = "left"; g.shadowColor = "rgba(0,0,0,.7)"; g.shadowBlur = 12;
    g.font = `600 34px ${face}`;
    const wide = g.measureText("SIMULATED").width + 36;
    g.strokeStyle = "#eef2f5"; g.lineWidth = 3; g.beginPath(); g.roundRect(x0, 46, wide, 54, 10); g.stroke();
    say("SIMULATED", x0 + 18, 85, 34, "#eef2f5", true);
    say(hitName(h), x0 + wide + 28, 88, 46, "#fffaf0", true);
    say(`${num(h.force)} N stopped in ${num(h.depth * 1000)} mm`, x0, 146, 34, "#cfd6dd");
    g.textAlign = "right"; say(`Kinetica   ${R.rate === 1 ? "1x" : "1/" + Math.round(1 / R.rate)} speed`, W - x0, 85, 34, "#cfd6dd"); g.textAlign = "left";
    let x = x0;
    for (const [label, value, unit, room] of [["Force", num(R.value("target.force")), "N", 260], ["Speed", num(R.value("fist.speed"), 1), "m/s", 260], ["From contact", num(R.t * 1000), "ms", 300]]) {
      say(label, x, H - 108, 28, "#aeb7c1");
      say(unit, say(value, x, H - 52, 58, "#fffaf0", true) + 12, H - 52, 32, "#cfd6dd");
      x += room;
    }
    g.shadowBlur = 0;
  }
  const link2 = (text, ext) => el("button.btn.small", { type: "button", title: `Every channel of what is shown here, as ${text}`, onclick: () => { if (A !== null) el("a", { href: `/api/hits/${encodeURIComponent(A)}/export.${ext}${B !== null ? "?second=" + encodeURIComponent(B) : ""}`, download: "" }).click(); } }, text);
  const vid = el("button.btn.small", { type: "button", title: "The replay as a film of 1920 x 1080, at the replay speed", onclick: video }, "Video");
  const zoom = el("button.btn.small", { type: "button", hidden: true, onclick: () => { view = null; fill(); zoom.hidden = true; } }, "Whole hit");
  const side = el("button.btn.small", { type: "button", onclick: () => { opt.chans.set(!opt.chans.get()); look(); } }, "Channels");
  const who = el("span.who"), stopB = el("button.btn.small", { type: "button", hidden: true, onclick: () => bus.emit("show", S.shown) }, "End comparison");
  const tools = el("div.tools", {}, who, stopB, el("span.space"), zoom, el("span.lab", {}, "Export"), link2("CSV", "csv"), link2("JSON", "json"), el("button.btn.small", { type: "button", title: "The plots as shown", onclick: () => { if (A !== null && plots.size) png(); } }, "PNG"), vid, side);
  const right = el("aside.chanbox", {}, el("div.find", {}, search, none), chanbox);
  const mid = el("div.mid", {}, tools, grid), look = () => { const on = opt.chans.get(); opt.onChans(on); side.setAttribute("aria-pressed", on); };

  function pick() {
    const two = [...S.picked].filter(hitOf).sort((a, b) => (hitOf(a).created || "").localeCompare(hitOf(b).created || "") || hitOf(a).t - hitOf(b).t);      // the older one first: Change reads as before to after
    [A, B] = two.length === 2 ? two : [S.shown, null];
    if (A !== null && hitOf(A)?.lost) A = S.live.find(h => h.ready)?.id ?? S.saved.find(h => h.ready)?.id ?? null;
    const key = `${A}|${B}`;
    who.replaceChildren(...(A === null ? [] : [A, B].filter(x => x !== null).map((x, i) => el("span", {}, B !== null ? dot(i === 1) : null, el("b", {}, hitName(hitOf(x))), B !== null ? "" : ` ${num(hitOf(x).force)} N in ${num(hitOf(x).depth * 1000)} mm`))));
    stopB.hidden = B === null;
    if (key !== drawn) { drawn = key; planned === form() ? fill() : plan(); }
    if (factbox.classList.contains("two") !== (B !== null)) { factbox.classList.toggle("two", B !== null); opt.onPair(B !== null); }
    numbers();
  }
  const refresh = fresh => { if (!grid.isConnected) return; rows(); if (fresh === true) list.scrollTop = 0; if (!facts.contains(document.activeElement)) pick(); };
  bus.on("hits", refresh);
  bus.on("curves", () => { most.clear(); planned = null; drawn = ""; if (meta) refresh(); });
  return { list, facts: factbox, mid, chans: right, again: look,
    /** Only the hits with these words, by "t", "force" or "speed". */
    look: (text, by) => { words = text.toLowerCase().split(/\s+/).filter(Boolean); order = by; rows(); },
    async show() {
      look();
      if (!meta) { [meta] = await Promise.all([get("/api/channels"), fetchCurves()]); channels(); drawn = ""; }
      refresh();
    }, step() {
      zoom.hidden = !view;
      const R = stage.replay;
      for (const p of plots.values()) if (p.at) p.at(R && (R.hit.id === A || R.hit.id === B) ? R.t * 1000 : null);
    } };
}

export function hitsTab(ctx) {
  const node = el("div.tab.hitstab"), narrow = () => node.clientWidth < U(840);      // no room for four: the channels stand in for the numbers
  let two = false;                                             // two hits side by side need a wider list of numbers, with a size of its own
  const P = hitsParts(ctx, { rows: "hits.row", chans: { get: () => S.ui.chans ?? !narrow(), set: v => keep({ chans: v }) }, onChans: on => { split.show("chans", on); split.show("facts", !(on && narrow())); },
    onPair: v => { two = v; split.panes[1].box.style.setProperty("--w0", v ? 38 : 29); split.layout(); } });
  const split = new Split("hits", "x", [{ id: "list", label: "Hit list", node: P.list, size: (W, rem) => Math.max(27 * rem, W * (two ? 0.2 : 0.26)), min: 17, w0: 46, hi: 1.35 },
    { id: "facts", label: "Hit numbers", memory: () => two ? "facts2" : "facts", node: P.facts, size: (W, rem) => (two ? 38 : 29) * rem, min: () => two ? 26 : 20, w0: 29, hi: 1.4 },
    { id: "mid", label: "Charts", node: P.mid, size: () => null, min: 25, w0: 66, hi: 1.3 },
    { id: "chans", label: "Channel list", node: P.chans, size: (W, rem) => Math.max(18, Math.min(21.4, W / rem * 0.135)) * rem, min: () => Math.max(16.5, 148 / U(10)), w0: 20, hi: 1.3 }]);
  node.append(split.node);
  new ResizeObserver(() => { if (node.clientWidth) P.again(); }).observe(node);
  return { node, show: P.show, step: P.step };
}
