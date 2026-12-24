// Marks on the arm for the hand: the goal of a drag, the elbow ring, how far the fist can go. The tilt handle is in tilt.js.
import * as THREE from "three";

function drawn(size, draw) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  draw(c.getContext("2d"), size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

const flat = (map, opacity = 1) => new THREE.SpriteMaterial({ map, transparent: true, depthTest: false, depthWrite: false, toneMapped: false, opacity });

export class Handles {
  constructor(scene) {
    this.root = new THREE.Group();
    scene.add(this.root);
    const halo = drawn(256, (g, n) => {
      g.strokeStyle = "#5ab2ff"; g.lineWidth = 9; g.beginPath(); g.arc(n / 2, n / 2, n / 2 - 14, 0, 7); g.stroke();
      g.strokeStyle = "rgba(6,18,30,.35)"; g.lineWidth = 3; g.beginPath(); g.arc(n / 2, n / 2, n / 2 - 7, 0, 7); g.stroke();
    });
    this.halo = new THREE.Sprite(flat(halo));
    this.halo.renderOrder = 8;
    const goal = drawn(256, (g, n) => {
      const m = n / 2;
      const f = g.createRadialGradient(m, m, 10, m, m, m - 16);
      f.addColorStop(0, "rgba(90,178,255,.42)"); f.addColorStop(1, "rgba(90,178,255,.10)");
      g.fillStyle = f; g.beginPath(); g.arc(m, m, m - 16, 0, 7); g.fill();
      g.strokeStyle = "#9ed2ff"; g.lineWidth = 6; g.beginPath(); g.arc(m, m, m - 16, 0, 7); g.stroke();
      g.fillStyle = "#cfe8ff"; g.beginPath(); g.arc(m, m, 9, 0, 7); g.fill();
    });
    this.goal = new THREE.Sprite(flat(goal));
    this.goal.scale.setScalar(0.105);
    this.goal.renderOrder = 9;

    const ring = drawn(256, (g, n) => {
      const m = n / 2, r = m - 34;
      g.strokeStyle = g.fillStyle = "#5ab2ff"; g.lineWidth = 13; g.lineCap = "round";
      for (const a of [0.42, 0.42 + Math.PI]) {
        g.beginPath(); g.arc(m, m, r, a, a + 2.0); g.stroke();
        const e = a + 2.12;
        g.save(); g.translate(m + r * Math.cos(e), m + r * Math.sin(e)); g.rotate(e);
        g.beginPath(); g.moveTo(-25, -9); g.lineTo(25, -9); g.lineTo(0, 24); g.closePath(); g.fill(); g.restore();
      }
    });
    this.ring = new THREE.Sprite(flat(ring, 0.5));
    this.ring.scale.setScalar(0.15);
    this.ring.renderOrder = 7;
    // how far the fist can go, in the plane of the drag
    const N = 160, a = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) { a[i * 3] = Math.cos(i / N * 2 * Math.PI); a[i * 3 + 1] = Math.sin(i / N * 2 * Math.PI); }
    this.reach = new THREE.LineLoop(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(a, 3)), new THREE.LineBasicMaterial({ color: "#c5ced7", transparent: true, opacity: 0.34, depthTest: false, toneMapped: false }));
    this.reach.renderOrder = 5; this.reach.frustumCulled = false; this.reach.visible = false;
    this.root.add(this.halo, this.goal, this.ring, this.reach);
    this.halo.visible = this.goal.visible = false;
  }

  /** hot: which thing is under the pointer or held ("fist", "tilt", "elbow", "pad"). */
  update(dt, { fist, elbow, hot, held, goal }) {
    this.halo.visible = hot === "fist" && !held;
    if (this.halo.visible) { this.halo.position.fromArray(fist); this.halo.scale.setScalar(0.15); }
    this.goal.visible = !!goal;
    if (goal) this.goal.position.copy(goal);
    this.ring.position.fromArray(elbow);
    const on = hot === "elbow";
    this.ring.material.opacity += ((on ? 1 : 0.42) - this.ring.material.opacity) * Math.min(1, dt * 16);
    this.ring.scale.setScalar(on ? 0.165 : 0.15);
  }

  /** The circle in which a sphere round the shoulder (centre o, radius r, m) meets the plane n.x = c. n null: hide it. */
  showReach(n, c, o, r) {
    const d = n ? c - o.dot(n) : r;
    this.reach.visible = Math.abs(d) < r;
    if (!this.reach.visible) return;
    this.reach.position.copy(o).addScaledVector(n, d);
    this.reach.quaternion.setFromUnitVectors(Z, n);
    this.reach.scale.setScalar(Math.sqrt(r * r - d * d));
  }
}
const Z = new THREE.Vector3(0, 0, 1);
