// The foam and glove round the plain fist, as far out as the simulation lets it touch. Its mesh is only the core inside. This is a
// look and nothing else: its weight is in the fist's already, and its shape is assumed.
import * as THREE from "three";

/** r: m, the ball that touches. at: its centre, in the forearm's frame. The arm comes in from +z. */
export function glove(r, at, material) {
  const P = [], cuff = r * 0.8, top = r * 1.42, turn = 0.62;            // the ball as far as turn past its middle, then in to the cuff
  for (let i = 0; i <= 40; i++) { const a = -Math.PI / 2 + (Math.PI / 2 + turn) * i / 40; P.push([r * Math.cos(a), r * Math.sin(a)]); }
  const [x0, y0] = P[P.length - 1];
  for (let i = 1; i <= 8; i++) { const s = i / 8, e = s * s * (3 - 2 * s); P.push([x0 + (cuff - x0) * e, y0 + (top - r * 0.2 - y0) * s]); }
  for (let i = 1; i <= 6; i++) { const a = i / 6 * Math.PI / 2; P.push([cuff - r * 0.1 * (1 - Math.cos(a)), top - r * 0.2 + r * 0.1 * Math.sin(a)]); }
  P.push([cuff * 0.72, top - r * 0.1]);
  const g = new THREE.LatheGeometry(P.map(([x, y]) => new THREE.Vector2(Math.max(x, 0), y)), 72);
  g.rotateX(Math.PI / 2);
  const m = new THREE.Mesh(g, material);
  m.position.fromArray(at);
  m.castShadow = m.receiveShadow = true;
  return m;
}
