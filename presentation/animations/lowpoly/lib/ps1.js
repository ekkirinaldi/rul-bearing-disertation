// Shared PS1/N64 low-poly toolkit for the 16:9 sidang animations.
// Style rules follow the /low-poly skill: render small (640x360), show 3x with
// nearest-neighbour scaling, snap vertices in the shader, dither to 15-bit colour,
// draw textures in code at 16-64 px, keep models to boxes, cones and cylinders.
import * as THREE from "three";
import { GL } from "./glyphs.js";

export { THREE };
export const RW = 640, RH = 360;

// ---------------------------------------------------------------- maths
let seed = 2026;
export const reseed = (s) => { seed = s; };
export const rnd = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const lerp = (a, b, k) => a + (b - a) * k;
export const ease = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return 1 - Math.pow(1 - t, 3); };

// ---------------------------------------------------------------- renderer
export function setup({ fog = 0x1d2433, near = 12, far = 40, fov = 42 } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById("c"), antialias: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1); renderer.setSize(RW, RH, false);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(fog);
  scene.fog = new THREE.Fog(fog, near, far);
  const camera = new THREE.PerspectiveCamera(fov, RW / RH, 0.05, 120);
  return { renderer, scene, camera };
}

// vertex snapping + Bayer-dithered 15-bit colour, as in the skill's template
const SNX = (RW / 2).toFixed(1), SNY = (RH / 2).toFixed(1);
export function ps1(m) {
  m.onBeforeCompile = (sh) => {
    sh.vertexShader = sh.vertexShader.replace("#include <project_vertex>", `#include <project_vertex>
      if (gl_Position.w > 0.0) { vec2 sn = vec2(${SNX}, ${SNY});
        gl_Position.xy = floor(gl_Position.xy / gl_Position.w * sn + 0.5) / sn * gl_Position.w; }`);
    sh.fragmentShader = sh.fragmentShader.replace("#include <dithering_fragment>", `#include <dithering_fragment>
      { const float BY[16] = float[16](0.,8.,2.,10.,12.,4.,14.,6.,3.,11.,1.,9.,15.,7.,13.,5.);
        ivec2 q = ivec2(mod(gl_FragCoord.xy, 4.0));
        float th = (BY[q.x + q.y * 4] + 0.5) / 16.0 - 0.5;
        gl_FragColor.rgb = clamp(floor(gl_FragColor.rgb * 31.0 + th + 0.5) / 31.0, 0.0, 1.0); }`);
  };
  m.customProgramCacheKey = () => "ps1";
  return m;
}
export const lam = (o) => ps1(new THREE.MeshLambertMaterial(Object.assign({ flatShading: true }, o)));
export const basic = (o) => ps1(new THREE.MeshBasicMaterial(o));

// ---------------------------------------------------------------- textures drawn in code
export function tex(w, h, draw) {
  const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
  const g = cv.getContext("2d"); g.imageSmoothingEnabled = false; draw(g, w, h);
  const t = new THREE.CanvasTexture(cv);
  t.magFilter = THREE.NearestFilter; t.minFilter = THREE.NearestFilter; t.generateMipmaps = false;
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace;
  t.userData = { canvas: cv, g };
  return t;
}
const rgbOf = (h) => [(h >> 16) & 255, (h >> 8) & 255, h & 255];
export const col = (h, k = 1) => { const [r, g, b] = rgbOf(h); return `rgb(${clamp(r * k, 0, 255) | 0},${clamp(g * k, 0, 255) | 0},${clamp(b * k, 0, 255) | 0})`; };
export const px = (g, x, y, c, w = 1, h = 1) => { g.fillStyle = c; g.fillRect(x, y, w, h); };
export const noise = (g, x0, y0, w, h, base, j) => { for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++) px(g, x, y, col(base, 1 + (rnd() * 2 - 1) * j)); };
export const flat = (base, j = 0.06, n = 16) => tex(n, n, (g) => noise(g, 0, 0, n, n, base, j));

// bitmap text (5x7 glyphs, 6 px advance): letters, digits and - . , : % / = + ( ) ?
export function bitText(g, str, x, y, s, c) {
  for (const ch of String(str).toUpperCase()) {
    const gl = GL[ch] || GL[ch.toLowerCase()];
    if (gl) gl.forEach((row, j) => { for (let i = 0; i < 5; i++) if (row[i] === "#") px(g, x + i * s, y + j * s, c, s, s); });
    x += 6 * s;
  }
}
export const textWidth = (str, s) => String(str).length * 6 * s - s;

// a flat sign with pixel text, sized in world units
export function sign(text, { s = 1, fg = 0xfff21a, bg = 0x101522, pad = 3, height = 0.3, border = null } = {}) {
  const tw = textWidth(text, s) + pad * 2, th = 7 * s + pad * 2;
  const W = Math.max(8, tw), H = th;
  const t = tex(W, H, (g) => {
    px(g, 0, 0, col(bg), W, H);
    if (border !== null) { px(g, 0, 0, col(border), W, 1); px(g, 0, H - 1, col(border), W, 1); px(g, 0, 0, col(border), 1, H); px(g, W - 1, 0, col(border), 1, H); }
    bitText(g, text, Math.round((W - textWidth(text, s)) / 2), pad, s, col(fg));
  });
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(height * W / H, height), basic({ map: t, transparent: bg === null }));
  return m;
}

// ---------------------------------------------------------------- primitives
export function box(parent, w, h, d, mat, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat); m.position.set(x, y, z); parent.add(m); return m;
}
export function cyl(parent, rt, rb, h, seg, mat, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(rt, rb, h, seg), mat); m.position.set(x, y, z); parent.add(m); return m;
}
export function sphere(parent, r, mat, x = 0, y = 0, z = 0, seg = 6) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, seg, Math.max(3, seg - 2)), mat); m.position.set(x, y, z); parent.add(m); return m;
}
export function ring(parent, rIn, rOut, depth, seg, mat) {   // a low-poly annulus (bearing race) along +z
  const shape = new THREE.Shape(); shape.absarc(0, 0, rOut, 0, Math.PI * 2, false);
  const hole = new THREE.Path(); hole.absarc(0, 0, rIn, 0, Math.PI * 2, true); shape.holes.push(hole);
  const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: seg });
  g.translate(0, 0, -depth / 2);
  const m = new THREE.Mesh(g, mat); parent.add(m); return m;
}
// a polyline drawn as thin boxes would alias badly at 640x360; a flat ribbon reads better
export function ribbon(parent, pts, width, mat) {
  const pos = [], idx = [];
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[Math.min(pts.length - 1, i + 1)], o = pts[Math.max(0, i - 1)];
    const dx = q.x - o.x, dy = q.y - o.y, L = Math.hypot(dx, dy) || 1;
    const nx = -dy / L * width / 2, ny = dx / L * width / 2;
    pos.push(p.x + nx, p.y + ny, p.z || 0, p.x - nx, p.y - ny, p.z || 0);
    if (i < pts.length - 1) { const a = i * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
  }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx);
  const m = new THREE.Mesh(g, mat); parent.add(m); return m;
}
export function setRibbon(mesh, pts, width) {
  const a = mesh.geometry.attributes.position;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[Math.min(pts.length - 1, i + 1)], o = pts[Math.max(0, i - 1)];
    const dx = q.x - o.x, dy = q.y - o.y, L = Math.hypot(dx, dy) || 1;
    const nx = -dy / L * width / 2, ny = dx / L * width / 2;
    a.setXYZ(i * 2, p.x + nx, p.y + ny, p.z || 0); a.setXYZ(i * 2 + 1, p.x - nx, p.y - ny, p.z || 0);
  }
  a.needsUpdate = true;
}

// ---------------------------------------------------------------- captions and labels (DOM, upscaled frame)
// Captions: small yellow text with a thin black outline, about two thirds down.
export function captions(list) {
  const els = list.map((c) => {
    const d = document.createElement("div"); d.className = "cap " + (c.cls || ""); d.textContent = c.text;
    if (c.top) d.style.top = c.top + "px";
    document.getElementById("root").appendChild(d); return { ...c, d };
  });
  return (t) => { for (const c of els) c.d.style.visibility = (t >= c.from && t < c.to) ? "visible" : "hidden"; };
}
// screen-space tag that follows a 3D point (projected each frame)
export function tag(text, cls = "tag") {
  const d = document.createElement("div"); d.className = cls; d.innerHTML = text;
  document.getElementById("root").appendChild(d);
  const v = new THREE.Vector3();
  return {
    el: d,
    at(camera, p, show = true, dx = 0, dy = 0) {
      v.copy(p).project(camera);
      const x = (v.x * 0.5 + 0.5) * 1920, y = (-v.y * 0.5 + 0.5) * 1080;
      d.style.left = Math.round((x + dx) / 3) * 3 + "px"; d.style.top = Math.round((y + dy) / 3) * 3 + "px";
      d.style.visibility = show && v.z < 1 ? "visible" : "hidden";
    },
    set(html) { d.innerHTML = html; },
    show(on) { d.style.visibility = on ? "visible" : "hidden"; },
    opacity(o) { d.style.opacity = o; },
  };
}

export function run(renderAt) {
  window.addEventListener("hf-seek", (e) => renderAt(e.detail.time));
  renderAt(window.__hfThreeTime || 0);
}
