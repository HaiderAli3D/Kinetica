// What a hit looks and sounds like: flash, rings on the face, the number at the pad, a deep thump.
import * as THREE from "three";
import { clamp } from "../util.js";

export class Impact {
  constructor(scene) {
    this.light = new THREE.PointLight("#fff3dc", 0, 1.6, 1.6);
    scene.add(this.light);
    this.mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false,
      uniforms: { a: { value: 1 }, k: { value: 0 } },
      vertexShader: "varying vec2 u; void main(){ u = uv*2.-1.; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }",
      fragmentShader: `uniform float a, k; varying vec2 u;
        float ring(float r, float at, float w){ return exp(-pow((r-at)/w, 2.)); }
        void main(){ float r = length(u);
          float e = 1.-pow(1.-a, 3.);
          float c = ring(r, e*.92, .035+.05*a)*(1.-a) + .5*ring(r, e*.6, .03)*(1.-a)*(1.-a) + exp(-r*r*34.)*pow(1.-a, 6.)*1.6;
          gl_FragColor = vec4(vec3(1., .97, .9)*c*k, 1.); }`,
    });
    this.ring = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.mat);
    this.ring.renderOrder = 12;
    this.ring.visible = false;
    scene.add(this.ring);
    this.age = 9;
    this.sound = true;
  }

  /** size 0..1 */
  go(at, normal, quaternion, size) {
    this.age = 0; this.size = size;
    this.ring.position.copy(at).addScaledVector(normal, 0.012);
    this.ring.quaternion.copy(quaternion);
    this.ring.scale.setScalar(0.28 + 0.42 * size);
    this.light.position.copy(at).addScaledVector(normal, 0.12);
    this.thump(size);
  }

  step(dt) {
    this.age += dt;
    const a = clamp(this.age / 0.42, 0, 1);
    this.ring.visible = a < 1;
    this.mat.uniforms.a.value = a;
    this.mat.uniforms.k.value = 0.35 + 0.95 * (this.size || 0);
    this.light.intensity = 2.6 * (this.size || 0) * Math.exp(-this.age * 15);
  }

  /** Sound, made ready while the window loads. Opening the sound card can hold the page up for 2.5 s (measured in the
      desktop window), so the context starts without one and is joined to it in the background. */
  prepare() {
    try { this.ac = new AudioContext({ latencyHint: "interactive", sinkId: { type: "none" } }); } catch { return; }
    const ac = this.ac, n = this.noise = ac.createBuffer(1, ac.sampleRate * 0.3, ac.sampleRate), d = n.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    this.out = ac.createDynamicsCompressor();
    this.out.connect(ac.destination);
    if (ac.setSinkId) ac.setSinkId("").catch(() => {});
  }

  /** Browsers allow sound only after a click or a key. */
  wake() { if (this.ac?.state === "suspended") this.ac.resume(); }

  thump(size) {
    const ac = this.ac;
    if (!this.sound || !ac || ac.state !== "running") return;
    const t = ac.currentTime + 0.001, v = 0.15 + 0.75 * size;
    const o = ac.createOscillator(), g = ac.createGain();
    o.frequency.setValueAtTime(150 - 40 * size, t); o.frequency.exponentialRampToValueAtTime(41, t + 0.11);
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(v, t + 0.003); g.gain.exponentialRampToValueAtTime(0.001, t + 0.2 + 0.22 * size);
    o.connect(g).connect(this.out); o.start(t); o.stop(t + 0.5);
    const n = ac.createBufferSource(), f = ac.createBiquadFilter(), h = ac.createGain();
    n.buffer = this.noise; f.type = "lowpass"; f.frequency.setValueAtTime(900 + 2600 * size, t); f.frequency.exponentialRampToValueAtTime(180, t + 0.09);
    h.gain.setValueAtTime(v * 0.75, t); h.gain.exponentialRampToValueAtTime(0.001, t + 0.12);
    n.connect(f).connect(h).connect(this.out); n.start(t); n.stop(t + 0.2);
  }
}
