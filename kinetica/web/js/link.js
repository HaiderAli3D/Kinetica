// The line to the server: frames, messages, commands and plain requests. PROTOCOL.md is the contract.
import { Bus } from "./util.js";

const READ = { u8: "getUint8", u32: "getUint32", f32: "getFloat32", f64: "getFloat64" };
const SIZE = { u8: 1, u32: 4, f32: 4, f64: 8 };

class Link extends Bus {
  constructor() {
    super();
    this.n = 0;
    this.asked = new Map();
    this.up = false;
    this.fields = null;
    this.tries = 0;
  }

  open() {
    const ws = this.ws = new WebSocket(`ws://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = e => typeof e.data === "string" ? this._text(JSON.parse(e.data)) : this._frame(e.data);
    ws.onopen = () => { this.up = true; this.tries = 0; this.emit("up", true); };
    ws.onclose = () => {
      this.up = false;
      this.emit("up", false);
      setTimeout(() => this.open(), Math.min(300 * 2 ** this.tries++, 3000));
    };
  }

  _text(m) {
    if (m.type === "hello") {
      this.tables = m.tables;
      this.fields = m.layout.filter(f => f.name !== "bodies");
      this.bodiesAt = m.layout.find(f => f.name === "bodies").offset;
    }
    if (m.type === "reply" && this.asked.has(m.id)) {
      const { ok, no } = this.asked.get(m.id);
      this.asked.delete(m.id);
      m.ok ? ok(m) : no(new Error(m.error));
      return;
    }
    this.emit(m.type, m);
  }

  _frame(buf) {
    if (!this.fields) return;
    const d = new DataView(buf), f = {};
    for (const { name, type, offset, count } of this.fields) {
      if (count === 1) f[name] = d[READ[type]](offset, true);
      else {
        const a = f[name] = new Array(count);
        for (let i = 0; i < count; i++) a[i] = d[READ[type]](offset + i * SIZE[type], true);
      }
    }
    f.bodies = new Float32Array(buf, this.bodiesAt, f.n_bodies * 7);
    f.contact = !!(f.flags & 1); f.stalled = !!(f.flags & 2); f.auto = !!(f.flags & 8); f.far = !!(f.flags & 16); f.tooFar = !!(f.flags & 32); f.swinging = !!(f.flags & 64);
    f.state = this.tables.states[f.state];
    f.mode = this.tables.modes[f.mode];
    f.pad_kind = this.tables.pad_kinds[f.pad_kind];
    f.strike = this.tables.strikes[f.strike];
    this.emit("frame", f);
  }

  /** Send a command. Returns its number, which comes back as a frame's ack. */
  send(type, fields = {}) {
    if (!this.up) return 0;
    this.ws.send(JSON.stringify({ type, n: ++this.n, ...fields }));
    this.emit("sent", type);
    return this.n;
  }

  /** Send a command and wait for its reply. */
  ask(type, fields = {}) {
    return new Promise((ok, no) => {
      const id = "a" + (this.n + 1);
      this.asked.set(id, { ok, no });
      if (!this.send(type, { id, ...fields })) { this.asked.delete(id); no(new Error("Not connected")); }
    });
  }
}

export const link = new Link();

/** The numbers of every channel ten times a second, for as long as someone shows them. who: any name. */
const wanted = new Set(), ask = () => link.send("details", { hz: wanted.size ? 10 : 0 });
export function want(who, on) { const was = wanted.size; on ? wanted.add(who) : wanted.delete(who); if (!was !== !wanted.size) ask(); }
link.on("hello", ask);

export async function get(path) {
  const r = await fetch(path);
  const d = await r.json();
  if (!r.ok) throw Object.assign(new Error(d.error || r.statusText), d);
  return d;
}

export async function post(path, body = {}, method = "POST") {
  const r = await fetch(path, { method, headers: { "Content-Type": "application/json" }, body: method === "DELETE" ? undefined : JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok) throw Object.assign(new Error(d.error || r.statusText), d);
  return d;
}

/** The channels of a hit: {t, ch: {name: Float32Array}, units, poses, bodies}. */
export async function hitData(id, channels, { poses = false, rate } = {}) {
  const q = new URLSearchParams({ channels: Array.isArray(channels) ? channels.join(",") : channels, poses });
  if (rate) q.set("rate", rate);
  const r = await fetch(`/api/hits/${encodeURIComponent(id)}/data?${q}`);
  if (!r.ok) throw new Error((await r.json()).error);
  const buf = await r.arrayBuffer();
  const len = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len)));
  let at = 4 + len;
  const take = n => { const a = new Float32Array(buf, at, n); at += 4 * n; return a; };
  const out = { t: take(head.rows), ch: {}, units: {}, bodies: head.bodies };
  head.channels.forEach((c, i) => { out.ch[c] = take(head.rows); out.units[c] = head.units[i]; });
  if (poses) out.poses = take(head.rows * head.bodies.length * 7);
  return out;
}
