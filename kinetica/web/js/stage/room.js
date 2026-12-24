// The place the arm stands in: backdrop, floor with a soft reflection, lights, contact shadow.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { ground } from "../store.js";

const LOW = new THREE.Color("#0c0e11"), HIGH = new THREE.Color("#13161a"), GLOW = new THREE.Color("#3a4148");

export class Room {
  constructor(scene, renderer) {
    this.scene = scene;
    this.renderer = renderer;
    this.z = ground();
    const pm = new THREE.PMREMGenerator(renderer);
    scene.environment = pm.fromScene(new RoomEnvironment(), 0.05).texture;
    scene.environmentIntensity = 0.5;
    scene.environmentRotation.set(Math.PI / 2, 0, 0);
    pm.dispose();
    this._lights();
    this._backdrop();
    this._floor();
    this._contact();
  }

  _lights() {
    const s = this.scene;
    const key = this.key = new THREE.DirectionalLight("#ffeedb", 3.2);
    key.position.set(1.5, 0.35, 2.1);
    key.target.position.set(0, 0.2, -0.2);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -1.25, right: 1.25, top: 1.25, bottom: -1.25, near: 0.4, far: 4.5 });
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.002;
    key.shadow.radius = 5;
    const rim = new THREE.DirectionalLight("#b4d6ff", 5.2);
    rim.position.set(-1.6, -0.9, 1.3);
    const front = new THREE.DirectionalLight("#dfe8f2", 0.9);
    front.position.set(1.4, 1.8, 0.2);
    s.add(key, key.target, rim, front);
  }

  _backdrop() {
    this.backdrop = new THREE.Mesh(new THREE.SphereGeometry(20, 32, 16), new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, toneMapped: false,
      uniforms: { low: { value: LOW }, high: { value: HIGH }, glow: { value: GLOW }, size: { value: new THREE.Vector2(1, 1) }, low0: { value: 0 } },
      vertexShader: "varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }",
      fragmentShader: `uniform vec3 low, high, glow; uniform vec2 size; uniform float low0; varying vec3 d;
        float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233)))*43758.5453); }
        void main(){
          vec2 u = (gl_FragCoord.xy - vec2(0., low0)) / size;
          float e = normalize(d).z;
          vec3 c = mix(low, high, smoothstep(-.35, .3, e) * (1. - .55*smoothstep(.2, 1., e)));
          float r = length((u - vec2(.5, .56)) * vec2(1.25, 1.35));
          c += glow * .30 * exp(-r*r*5.);
          c *= 1. - .34 * smoothstep(.45, 1.05, r);
          c += (hash(gl_FragCoord.xy) - .5) / 200.;
          gl_FragColor = vec4(c, 1.);
          #include <colorspace_fragment>
        }`,
    }));
    this.backdrop.renderOrder = -10;
    this.scene.add(this.backdrop);
  }

  _floor() {
    this.mirrorTarget = new THREE.WebGLRenderTarget(512, 512, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    this.mirrorCam = new THREE.PerspectiveCamera();
    const u = this.floorU = { mirror: { value: this.mirrorTarget.texture }, mirrorMat: { value: new THREE.Matrix4() }, mirrorOn: { value: 1 } };
    const mat = new THREE.MeshStandardMaterial({ color: "#0f1114", roughness: 0.9, metalness: 0, transparent: true, depthWrite: false, envMapIntensity: 0.35 });
    mat.onBeforeCompile = sh => {
      Object.assign(sh.uniforms, u);
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nuniform mat4 mirrorMat; varying vec4 vMir; varying vec2 vXY;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvec4 w4 = modelMatrix * vec4(position,1.); vXY = w4.xy; vMir = mirrorMat * w4;");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", `#include <common>
        uniform sampler2D mirror; uniform float mirrorOn; varying vec4 vMir; varying vec2 vXY;
        float h2(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
        float noise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h2(i),h2(i+vec2(1,0)),f.x), mix(h2(i+vec2(0,1)),h2(i+vec2(1,1)),f.x), f.y); }`)
        .replace("#include <color_fragment>", `#include <color_fragment>
          float grain = noise(vXY*3.)*.5 + noise(vXY*11.)*.3 + noise(vXY*140.)*.2;
          diffuseColor.rgb *= .86 + .28*grain;
          vec2 seam = abs(fract(vXY + .5) - .5);
          float px = fwidth(vXY.x) + fwidth(vXY.y);
          float gap = 1. - smoothstep(.0035, .0035 + px, min(seam.x, seam.y));
          diffuseColor.rgb *= 1. - .25*gap;`)
        .replace("#include <opaque_fragment>", `
          vec2 muv = vMir.xy / vMir.w;
          float k = .012;
          vec3 m = texture2D(mirror, muv, 2.4).rgb * .28;
          m += (texture2D(mirror, muv + vec2(k,0.), 3.2).rgb + texture2D(mirror, muv - vec2(k,0.), 3.2).rgb
             +  texture2D(mirror, muv + vec2(0.,k), 3.2).rgb + texture2D(mirror, muv - vec2(0.,k), 3.2).rgb) * .18;
          float fres = pow(1. - max(dot(normalize(vViewPosition), normal), 0.), 2.);
          outgoingLight *= .5;
          outgoingLight += m * mirrorOn * (.07 + .5*fres) * (.75 + .5*grain) * (1. - gap);
          float far = length(vXY - vec2(0., .15));
          diffuseColor.a *= 1. - smoothstep(.9, 3.1, far);
          #include <opaque_fragment>`);
    };
    const f = this.floor = new THREE.Mesh(new THREE.CircleGeometry(3.2, 64), mat);
    f.receiveShadow = true;
    f.renderOrder = -5;
    this.scene.add(f);
  }

  _contact() {
    const N = 512, W = this.contactW = 2.2;
    this.ctA = new THREE.WebGLRenderTarget(N, N);
    this.ctB = new THREE.WebGLRenderTarget(N, N);
    this.ctCam = new THREE.OrthographicCamera(-W / 2, W / 2, W / 2, -W / 2, 0, 1);
    this.depth = new THREE.MeshDepthMaterial({ side: THREE.DoubleSide });
    this.depth.onBeforeCompile = sh => {
      sh.fragmentShader = sh.fragmentShader.replace("gl_FragColor = vec4( vec3( 1.0 - fragCoordZ ), opacity );",
        "gl_FragColor = vec4(vec3(0.), pow(1. - fragCoordZ, 1.6));");
    };
    this.depth.blending = THREE.CustomBlending;
    this.depth.blendEquation = THREE.MaxEquation;
    this.depth.depthTest = false;
    const quad = new THREE.PlaneGeometry(2, 2);
    this.blurMat = new THREE.ShaderMaterial({
      uniforms: { t: { value: null }, dir: { value: new THREE.Vector2() } }, depthTest: false, depthWrite: false,
      vertexShader: "varying vec2 u; void main(){ u = uv; gl_Position = vec4(position.xy,0.,1.); }",
      fragmentShader: `uniform sampler2D t; uniform vec2 dir; varying vec2 u;
        void main(){ float a = 0., w = 0.; for (int i=-9;i<=9;i++){ float k = exp(-float(i*i)/38.); a += k*texture2D(t, u + dir*float(i)).a; w += k; } gl_FragColor = vec4(0.,0.,0.,a/w); }`,
    });
    this.blurScene = new THREE.Scene();
    this.blurScene.add(new THREE.Mesh(quad, this.blurMat));
    this.blurCam = new THREE.Camera();
    const p = this.shade = new THREE.Mesh(new THREE.PlaneGeometry(W, W), new THREE.MeshBasicMaterial({ map: this.ctA.texture, transparent: true, depthWrite: false, opacity: 0.85, toneMapped: false }));
    p.renderOrder = -4;
    this.scene.add(p);
  }

  /** Put the floor at height z (m). */
  setFloor(z) {
    this.z = z;
    this.floor.position.z = z;
    this.shade.position.set(0, 0.2, z + 0.001);
    this.ctCam.position.set(0, 0.2, z);
    this.ctCam.up.set(0, 1, 0);
    this.ctCam.lookAt(0, 0.2, z + 1);
    // seen from below, x runs the other way: turn the picture back
    this.shade.scale.x = -1;
    this.shade.material.side = THREE.DoubleSide;
  }

  resize(w, h) {
    const k = Math.min(1, 900 / h) * 0.6;
    this.mirrorTarget.setSize(Math.max(2, Math.round(w * k)), Math.max(2, Math.round(h * k)));
  }

  /** w, h: px of the picture, low: how far above the bottom of the canvas it starts. */
  backdropSize(w, h, low = 0) { const k = this.renderer.getPixelRatio(), u = this.backdrop.material.uniforms; u.size.value.set(w * k, h * k); u.low0.value = low * k; }

  /** hide: things that throw neither reflection nor shadow. */
  before(camera, hide, moved) {
    const r = this.renderer, s = this.scene, was = hide.map(o => o.visible);
    hide.forEach(o => { o.visible = false; });
    this.floor.visible = this.shade.visible = this.backdrop.visible = false;
    const auto = r.shadowMap.autoUpdate;
    r.shadowMap.autoUpdate = false;
    const bg = r.getClearAlpha();
    r.setClearAlpha(0);
    if (moved) {
      s.overrideMaterial = this.depth;
      r.setRenderTarget(this.ctA); r.clear(); r.render(s, this.ctCam);
      s.overrideMaterial = null;
      const px = 1 / 512;
      for (const k of [1.7, 0.8]) {
        this.blurMat.uniforms.t.value = this.ctA.texture; this.blurMat.uniforms.dir.value.set(px * k, 0);
        r.setRenderTarget(this.ctB); r.render(this.blurScene, this.blurCam);
        this.blurMat.uniforms.t.value = this.ctB.texture; this.blurMat.uniforms.dir.value.set(0, px * k);
        r.setRenderTarget(this.ctA); r.render(this.blurScene, this.blurCam);
      }
    }
    if (this.floorU.mirrorOn.value && camera.position.z > this.z) {
      this._mirror(camera);
      r.setRenderTarget(this.mirrorTarget); r.clear(); r.render(s, this.mirrorCam);
    }
    r.setRenderTarget(null);
    r.setClearAlpha(bg);
    r.shadowMap.autoUpdate = auto;
    this.floor.visible = this.shade.visible = this.backdrop.visible = true;
    hide.forEach((o, i) => { o.visible = was[i]; });
  }

  _mirror(camera) {
    const m = this.mirrorCam, z = this.z;
    camera.updateMatrixWorld();
    m.projectionMatrix.copy(camera.projectionMatrix);
    m.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    const p = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    const look = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion).add(p);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
    m.position.set(p.x, p.y, 2 * z - p.z);
    m.up.set(up.x, up.y, -up.z);
    m.lookAt(look.x, look.y, 2 * z - look.z);
    m.updateMatrixWorld();

    this.floorU.mirrorMat.value.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1)
      .multiply(m.projectionMatrix).multiply(m.matrixWorldInverse);
  }
}
