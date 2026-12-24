// How a length is shared out between panes or columns. Sums only, so that they can be tested without a window.
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
export const sum = a => a.reduce((s, x) => s + x, 0);
/** Lengths that fill W: as wanted where they can be, never under min unless nothing else is left. The one at flex takes up the rest. */
export function solve(W, want, min, flex) {
  const x = want.map((v, i) => Math.max(v, min[i]));
  let over = sum(x) - W;
  if (over <= 0) x[flex] -= over;
  else {
    const give = Math.min(over, x[flex] - min[flex]);
    x[flex] -= give; over -= give;
    const room = x.map((v, i) => v - min[i]), all = sum(room);
    if (over > 0 && all > 0) { const k = Math.min(1, over / all); room.forEach((r, i) => { x[i] -= r * k; }); over = sum(x) - W; }
    if (over > 0.5) { const k = W / sum(x); x.forEach((v, i) => { x[i] = v * k; }); }
  }
  const out = x.map(Math.floor);
  out[flex] += Math.floor(W) - sum(out);
  return out;
}
/** The border after i moved by d: the side that gives does so one neighbour after the other, each down to its min. */
export function push(x, min, i, d) {
  const y = [...x], up = d > 0;
  let left = Math.abs(d), got = 0;
  for (let k = up ? i + 1 : i; up ? k < x.length : k >= 0; k += up ? 1 : -1) { const g = clamp(y[k] - min[k], 0, left); y[k] -= g; got += g; left -= g; }
  y[up ? i : i + 1] += got;
  return y;
}
