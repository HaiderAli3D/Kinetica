// How far the elbow can swing round the line from the shoulder to the fist, with the fist where it is: the joint ranges cut
// that circle short. The same sums as physics/ik.py, for the ends of a slider.
const STEP = Math.PI / 180, FINE = 12, GAP = 3;      // GAP: steps, a hole in the circle narrower than that is no end: the arm goes past it

/** Angle in range [lo, hi], give or take a whole turn, or null. */
const into = (a, [lo, hi]) => [a, a - 2 * Math.PI, a + 2 * Math.PI].find(v => v >= lo - 1e-9 && v <= hi + 1e-9) ?? null;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const mix = (a, x, b, y) => a.map((v, i) => v * x + b[i] * y);

/** fist: m from the shoulder, now: the swivel it has (rad), l: [upper arm, forearm] m, ranges: of pitch, abduction, rotation.
    [lo, hi] rad round now, or null: the elbow is straight and has nowhere to go. */
export function swivelRange(fist, now, l, ranges) {
  const r = Math.hypot(...fist), [l1, l2] = l, u = fist.map(v => v / r), b = Math.acos(Math.min(Math.max((l1 * l1 + r * r - l2 * l2) / (2 * l1 * r), -1), 1)), e = Math.acos(Math.min(Math.max((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1), 1));
  let ref = mix([0, 0, -1], 1, u, u[2]);
  const n = Math.hypot(...ref);
  if (!(n > 1e-4) || Math.sin(b) < 0.03 || Math.sin(e) < 1e-3) return null;
  ref = ref.map(v => v / n);
  const side = cross(ref, u);
  const fits = s => {
    const d = mix(u, Math.cos(b), mix(ref, Math.cos(s), side, Math.sin(s)), Math.sin(b)), a1 = Math.asin(Math.min(Math.max(d[0], -1), 1)), v = fist.map((x, i) => (x - d[i] * l1) / l2);
    return [[Math.atan2(d[1], -d[2]), a1], [Math.atan2(-d[1], d[2]), Math.PI - a1]].some(([p, a]) => {
      if (into(a, ranges[1]) === null || into(p, ranges[0]) === null) return false;
      // the forearm as the upper arm sees it: (-sin r sin e, cos r sin e, -cos e)
      const y = Math.cos(p) * v[1] + Math.sin(p) * v[2], z = -Math.sin(p) * v[1] + Math.cos(p) * v[2];
      return into(Math.atan2(-(Math.cos(a) * v[0] + Math.sin(a) * z), y), ranges[2]) !== null;
    });
  };
  const end = way => {
    let k = 0;
    for (let on = 1; k < 360 && on; ) { on = 0; for (let g = 1; g <= GAP && !on; g++) if (fits(now + way * (k + g) * STEP)) on = g; k += on; }
    let a = k * STEP, c = a + STEP;
    for (let i = 0; i < FINE; i++) { const m = (a + c) / 2; if (fits(now + way * m)) a = m; else c = m; }
    return now + way * a;
  };
  const out = [end(-1), end(1)];
  return out[1] - out[0] >= 2 * Math.PI ? [-Math.PI, Math.PI] : out;
}
