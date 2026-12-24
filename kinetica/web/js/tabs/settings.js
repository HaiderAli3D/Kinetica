// Settings: every number the simulation stands on, with its unit and where it came from.
import { el, num, cap, shown, unshown, scaled, shownUnit } from "../util.js";
import { get, post, link } from "../link.js";
import { S, bus, keep } from "../store.js";
import { seg } from "../ui/topbar.js";
import { Split, Columns } from "../ui/split.js";

const GROUP = { sim: "Reference runner", geometry: "Geometry", mass: "Parts list", fist: "Fitted fist", fist_plain: "Plain fist", fist_gauntlet: "Gauntlet fist", pad: "Pad contact", contact: "Part contact", sensor: "Motor sensors", board: "Controller board", supply: "Supply", wiring: "Wiring", clamp: "Regen clamp", control: "Control", environment: "Environment", engine: "Engine", follow: "Following", strike: "Strikes", punch: "Punches", route: "Ways round", power: "Power limits" };
const ORDER = ["fist", "fist_plain", "fist_gauntlet", "body", "mass", "geometry", "motor", "gearbox", "limits", "thermal", "power", "supply", "wiring", "clamp", "pad", "contact", "board", "sensor", "control", "environment", "follow", "strike", "punch", "route", "engine", "sim"];
const KIND = { body: "mass", motor: "motor", gearbox: "gearbox", thermal: "heat", limits: "range" };
const groupName = g => { const [a, b] = g.split("."); return b ? `${cap(b)} ${KIND[a] || a}` : GROUP[g] || cap(g); };
const UNIT = { "N.m": "N\u00b7m", degC: "\u00b0C", "m/s^2": "m/s\u00b2", "rad/s^2": "rad/s\u00b2", "kg.m^2": "kg\u00b7m\u00b2" };
/** Why changing a value does nothing now. */
const idle = e => e.group === "mass" ? "Not used: the masses come from the bodies (Parts list, Masses from)" : e.group.startsWith("body") ? "Not used: the masses come from the parts list (Parts list, Masses from)" : e.group.startsWith("fist") ? "Not used: the other fist is fitted" : "Not used now";
const nice = u => UNIT[u] || shownUnit(u).replace(/\^2/g, "\u00b2").replace(/\^3/g, "\u00b3").replace(/\./g, "\u00b7").replace("degC", "\u00b0C");

/** Which fist is on, each with its own mass: speed and force go with it. */
export function fistChoice() {
  const fist = seg("seg.small.fists", "Fist", S.fists.map(f => [f.name, f.label.replace(/ fist$/i, "")]), v => post("/api/fist", { name: v }).catch(e => bus.emit("notice", e.message)));
  const mass = S.fists.map((f, i) => { const m = el("small"); fist.box.children[i].append(m); return m; }), show = () => S.fists.forEach((f, i) => { mass[i].textContent = `${num(f.mass * 1000)} g`; fist.box.children[i].title = `${f.label}, ${num(f.mass * 1000)} g complete`; });
  fist.set(S.fist); show();
  link.on("fist", m => { fist.set(m.fist); const f = S.fists.find(x => x.name === m.fist); if (f && m.mass > 0) f.mass = m.mass; show(); });
  link.on("params", async () => { try { S.fists = (await get("/api/fist")).fists; show(); } catch { /* the old ones will do */ } });
  return fist.box;
}

const same = (a, b) => typeof a === "number" && typeof b === "number" ? Math.abs(a - b) <= Math.abs(b) * 1e-6 : a === b;

/** The pieces: search, changed, preset, all (buttons and boxes), groups (the list), table. first: the group that is up to begin with.
    cols: [width, least, gone] of each column, as in Columns.
    onChange(key): the user has changed that one, or "" for several at once. */
export function settingsParts({ first = "app", key = "params", cols = [[24, 10], [17, 9], [8, 4.6], [9.4, 8.6], [null, 9], [8.4, 7.6]], onChange = () => {} } = {}) {
  let P = null, group = first, only = false;
  const search = el("input.field", { type: "search", placeholder: "Search settings", "aria-label": "Search settings", oninput: () => draw() });
  const changed = el("button.btn.small", { type: "button", "aria-pressed": "false", onclick: () => { only = !only; search.value = ""; draw(); } }, "Changed");
  const preset = el("select.field", { "aria-label": "Preset", onchange: () => { const n = preset.value; preset.value = ""; if (n) send({ preset: n }); } });
  let sure = false;
  const all = el("button.btn.small", { type: "button", onclick: () => {
    if (!sure) { sure = true; all.textContent = "Sure?"; setTimeout(() => { sure = false; all.textContent = "Reset all"; }, 2500); return; }
    sure = false; all.textContent = "Reset all"; send({ reset: "all" });
  } }, "Reset all");
  const groups = el("div.scroll.glist"), table = el("div.scroll.ptable");
  const widths = new Columns(key, ["name", "value", "unit", "source", "note", "reset"].map((id, i) => ({ id, w: cols[i][0], min: cols[i][1], gone: cols[i][2] })));

  async function send(body, input) {
    const keys = [...Object.keys(body.set || {}), ...(Array.isArray(body.reset) ? body.reset : [])];
    onChange(keys.length === 1 ? keys[0] : "");
    try { P = { ...P, ...await post("/api/params", body) }; input?.classList.remove("bad"); draw(); } catch (e) { input?.classList.add("bad"); bus.emit("notice", plain(e.message)); }
  }
  /** A refusal in the words and units of this table: the server speaks of keys and radians. */
  const plain = t => t.replace(/^bad parameters: /, "").replace(/([a-z_]+(?:\.[a-z_0-9]+)+) = (-?[\d.]+(?:e[+-]?\d+)?)/g, (all, k, v) => { const e = P.entries.find(x => x.key === k); return e ? `${e.label.toLowerCase()} ${+shown(+v, e.unit).toPrecision(4)}${e.unit === "rad" ? "" : " "}${nice(e.unit)}` : all; });

  function row(e, where) {
    const now = JSON.stringify(e.value) !== JSON.stringify(e.default);
    let input;
    if (e.type === "bool") input = el("input.switch", { type: "checkbox", checked: e.value, onchange: () => send({ set: { [e.key]: input.checked } }) });
    else if (e.type === "choice") { input = el("select.field", { onchange: () => send({ set: { [e.key]: input.value } }) }, ...e.choices.map(c => el("option", { value: c }, String(c)))); input.value = e.value; }
    else {
      // angles are shown and typed in degrees and kept in radians, and stresses in MPa
      const other = scaled(e.unit), lo = shown(e.min, e.unit), hi = shown(e.max, e.unit);
      input = el("input.field", { type: "text", inputMode: "decimal", value: e.value === null ? "" : String(other ? shown(+e.value, e.unit) : +(+e.value).toPrecision(8)) });
      input.onchange = () => {
        const v = Number(input.value.replace(",", ".").replace(/\s*\u00b0$/, ""));
        if (input.value.trim() === "" || !Number.isFinite(v)) { input.classList.add("bad"); return; }
        if (!other) return send({ set: { [e.key]: v } }, input);
        if (e.min !== null && v < lo || e.max !== null && v > hi) { input.classList.add("bad"); bus.emit("notice", `${num(lo)} to ${num(hi)} ${nice(e.unit)}`); return; }
        const r = unshown(v, e.unit);                                    // the value it comes with, typed again, is that value and no change
        send({ set: { [e.key]: Math.abs(r - e.default) <= Math.max(Math.abs(e.default), 0.1) * 1e-6 ? e.default : r } }, input);
      };
      input.onkeydown = k => { if (k.key === "Enter") input.blur(); };
      if (e.min !== null || e.max !== null) input.title = `${shown(e.min, e.unit) ?? "any"} to ${shown(e.max, e.unit) ?? "any"} ${nice(e.unit)}`;
    }
    input.setAttribute("aria-label", e.label);
    const dead = e.used === false, span = e.low !== null && e.low !== undefined && e.high !== null ? `${+shown(e.low, e.unit).toPrecision(4)} to ${+shown(e.high, e.unit).toPrecision(4)}` : null;
    return el("tr" + (now ? ".changed" : "") + (dead ? ".unused" : ""), {}, el("td.l", { title: [dead ? idle(e) : "", e.label, e.note, span ? `The true value may be anywhere from ${span} ${nice(e.unit)}` : "", e.key].filter(Boolean).join("\n") }, where ? el("span.unit", {}, groupName(e.group) + "  ") : null, e.label, span ? el("small", {}, `may be ${span}`) : null, dead ? el("small", {}, "not used") : null), el("td.in", {}, input), el("td.l.unit", {}, nice(e.unit)),
      el("td.l", {}, el("span.src." + e.source, {}, e.source)), el("td.l.note", { title: e.note || "" }, el("span", {}, e.note || "")), el("td.rs", {}, now ? el("button.btn.small", { type: "button", title: `Back to ${shown(e.default, e.unit)}`, onclick: () => send({ reset: [e.key] }) }, "Reset") : null));
  }

  function app() {
    const sw = (k, label) => { const i = el("input.switch", { type: "checkbox", "aria-label": label, checked: S.ui[k] !== false, onchange: () => { keep({ [k]: i.checked }); bus.emit("ui"); } }); return el("tr", {}, el("td.l", {}, label), el("td.in", {}, i)); };
    const chips = el("button.btn.small", { type: "button", onclick: () => { keep({ "done.fist": null, "done.hit": null, "done.pad": null, sizes: null, menus: null, side: null, drawer: null, tab: null }); setTimeout(() => location.reload(), 600); } }, "Reset window");
    return el("table.dense.app", {}, el("tbody", {}, el("tr", {}, el("td.l", {}, "Fist"), el("td.in", {}, fist)), sw("sound", "Sound"), sw("kick", "Camera kick"),
      el("tr", {}, el("td.l", {}, "Panels and hints"), el("td.in", {}, chips)), el("tr", {}, el("td.l", {}, "Version"), el("td.in.txt", {}, `${S.version}, SIMULATED`))));
  }

  const rank = g => { const i = ORDER.indexOf(g.split(".")[0]); return i < 0 ? 99 : i; };
  function draw() {
    if (!P) return;
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean), many = words.length > 0 || only, n = Object.keys(P.changed).length;
    chosen();
    changed.textContent = n ? `Changed ${n}` : "Changed"; changed.disabled = !n && !only; if (!n) only = false;
    changed.setAttribute("aria-pressed", only);
    const count = g => P.entries.filter(e => e.group === g && e.key in P.changed).length;
    const dead = g => g !== "app" && P.entries.filter(e => e.group === g).every(e => e.used === false || e.key === "mass.source" && e.value === "cad");
    const item = (id, text) => { const c = id === "app" ? 0 : count(id); return el("button" + (dead(id) ? ".unused" : ""), { type: "button", title: dead(id) ? "Not used now" : null, "aria-pressed": !many && group === id, onclick: () => { group = id; only = false; search.value = ""; draw(); table.scrollTop = 0; } }, text, c ? el("b", {}, num(c)) : null); };
    const at = groups.scrollTop;
    groups.replaceChildren(item("app", "Window"), ...[...P.groups].sort((a, b) => rank(a) - rank(b)).map(g => item(g, groupName(g))));
    groups.scrollTop = at;
    if (!many && group === "app") { table.replaceChildren(app()); return; }
    const list = P.entries.filter(e => many ? (!only || e.key in P.changed) && words.every(w => `${e.key} ${e.label} ${e.note || ""} ${e.source} ${e.unit} ${groupName(e.group)}`.toLowerCase().includes(w)) : e.group === group);
    table.replaceChildren(list.length ? el("table.dense.params", {}, el("thead", {}, el("tr", {}, el("th.l", {}, "Setting"), el("th.l", {}, "Value"), el("th.l", {}, "Unit"), el("th.l", {}, "Source"), el("th.l.note", {}, "Note"), el("th"))), el("tbody", {}, ...list.map(e => row(e, many)))) : el("p.none", {}, "No match"));
    if (list.length) { widths.attach(table.firstChild); widths.layout(); }
  }

  link.on("params", async m => { if (P && table.isConnected && JSON.stringify(m.changed) !== JSON.stringify(P.changed)) { P = await get("/api/params"); draw(); } });
  const fist = fistChoice();
  // two things that are not known before they are measured, each with the few values that are plausible
  const ROTOR = "motor.pitch.rotor_inertia", rotors = [[null, S.labels[ROTOR]?.base], ...S.presets.filter(p => p.name.startsWith("rotor_")).map(p => [p.name, p.set[ROTOR]])];
  const by = { rotor: rotors.sort((a, b) => a[1] - b[1]).map(([n, v]) => [n, String(v)]), infill: [[null, "Solid"], ["infill", "Infill"]] }, choices = {};
  const presetOf = n => P?.presets.find(p => p.name === n);
  for (const [k, list] of Object.entries(by)) choices[k] = seg("seg.small.wide", k === "rotor" ? "Rotor inertia" : "Printed parts", list.map(([n, text]) => [n || "", text, text]), n => send(n ? { preset: n } : { reset: Object.keys(presetOf(list.find(x => x[0])[0]).set) }));
  function chosen() {
    const at = Object.fromEntries(P.entries.map(e => [e.key, e]));
    for (const [k, list] of Object.entries(by)) {
      const keys = Object.keys(presetOf(list.find(x => x[0])?.[0])?.set || {}), is = list.find(([n]) => keys.every(q => same(at[q]?.value, n ? presetOf(n).set[q] : at[q]?.default)));
      choices[k].set(is ? is[0] || "" : null);
      for (const b of choices[k].box.children) b.title = b._v ? presetOf(b._v)?.note || "" : k === "rotor" ? "As assumed" : "As the bodies have them";
    }
  }
  bus.on("ui", () => { if (table.isConnected && group === "app") draw(); });
  return { search, changed, preset, all, groups, table, rotor: choices.rotor.box, infill: choices.infill.box, go(what) { if (what === "changed") { only = true; search.value = ""; draw(); } }, async show() {
    P = await get("/api/params");
    const own = p => /^(rotor_|infill)/.test(p.name), option = p => el("option", { value: p.name, title: p.note }, p.label);
    preset.replaceChildren(el("option", { value: "" }, "Presets"), el("optgroup", { label: "Not known yet" }, ...P.presets.filter(own).map(option)), el("optgroup", { label: "Others" }, ...P.presets.filter(p => !own(p)).map(option)));
    draw();
  } };
}

export function settingsTab() {
  const P = settingsParts();
  const node = el("div.tab.settab", {}, el("div.tools", {}, P.search, P.changed, el("span.space"), P.preset, P.all), new Split("settings", "x", [{ id: "groups", label: "Groups", node: P.groups, size: (W, rem) => 19.6 * rem, min: 12, w0: 18, hi: 1.3 }, { id: "table", label: "Settings", node: P.table, size: () => null, min: 46, w0: 118, hi: 1.3 }]).node);
  return { node, go: P.go, show: P.show };
}
