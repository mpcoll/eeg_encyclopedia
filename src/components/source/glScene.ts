/**
 * Minimal WebGL 1 renderer for the source-localization views: opaque or translucent triangle meshes
 * with per-vertex colours, a head-light, an orthographic camera, several viewports per canvas and
 * "ghost" drawing of the parts of a mesh hidden behind others (for markers inside the brain).
 * No dependencies; meshes must have < 65536 vertices (Uint16 indices).
 */

export type Mat3 = Float64Array; // row-major 3 × 3; rows = screen right, screen up, towards viewer

export interface MeshData {
  pos: Float32Array;
  nrm: Float32Array;
  col: Float32Array;
  idx: Uint16Array;
}

interface GpuMesh {
  pos: WebGLBuffer;
  nrm: WebGLBuffer;
  col: WebGLBuffer;
  idx: WebGLBuffer;
  count: number;
}

export interface DrawItem {
  id: string;
  alpha?: number;
  /** Draw only indices [start, start + count) (in index units). */
  range?: [number, number];
  /** Also draw the hidden parts faintly (depth test inverted, no depth write). */
  ghost?: number;
  /** Translucent: no depth write. Draw after opaque items. */
  translucent?: boolean;
  ambient?: number;
}

export interface Viewport {
  /** In device pixels, origin bottom-left (GL convention). */
  x: number;
  y: number;
  w: number;
  h: number;
  R: Mat3;
  center: [number, number, number];
  /** Half-width and half-height of the visible region (metres). */
  halfW: number;
  halfH: number;
  items: DrawItem[];
}

const VS = `
attribute vec3 aPos; attribute vec3 aNrm; attribute vec3 aCol;
uniform mat3 uR; uniform vec3 uC; uniform vec3 uS;
varying vec3 vCol; varying vec3 vN;
void main() {
  vec3 v = uR * (aPos - uC);
  gl_Position = vec4(v.x * uS.x, v.y * uS.y, -v.z * uS.z, 1.0);
  vN = uR * aNrm;
  vCol = aCol;
}`;

const FS = `
precision mediump float;
varying vec3 vCol; varying vec3 vN;
uniform float uAlpha; uniform float uAmbient;
void main() {
  vec3 n = normalize(vN);
  float d = abs(n.z);
  float spec = pow(d, 30.0) * 0.10;
  vec3 c = vCol * (uAmbient + (1.0 - uAmbient) * d) + spec;
  gl_FragColor = vec4(c, uAlpha);
}`;

function compile(gl: WebGLRenderingContext, type: number, src: string): WebGLShader {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? 'shader error');
  return s;
}

export class GLScene {
  gl: WebGLRenderingContext;
  private prog: WebGLProgram;
  private meshes = new Map<string, GpuMesh>();
  private loc: Record<string, WebGLUniformLocation | number>;

  constructor(public canvas: HTMLCanvasElement) {
    const gl = (canvas.getContext('webgl', { antialias: true, alpha: true, premultipliedAlpha: false, preserveDrawingBuffer: false }) ??
      canvas.getContext('experimental-webgl')) as WebGLRenderingContext | null;
    if (!gl) throw new Error('WebGL unavailable');
    this.gl = gl;
    const p = gl.createProgram()!;
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? 'link error');
    this.prog = p;
    this.loc = {
      aPos: gl.getAttribLocation(p, 'aPos'),
      aNrm: gl.getAttribLocation(p, 'aNrm'),
      aCol: gl.getAttribLocation(p, 'aCol'),
      uR: gl.getUniformLocation(p, 'uR')!,
      uC: gl.getUniformLocation(p, 'uC')!,
      uS: gl.getUniformLocation(p, 'uS')!,
      uAlpha: gl.getUniformLocation(p, 'uAlpha')!,
      uAmbient: gl.getUniformLocation(p, 'uAmbient')!,
    };
  }

  /** Upload (or replace) a mesh. */
  set(id: string, m: MeshData) {
    const gl = this.gl;
    let g = this.meshes.get(id);
    if (!g) {
      g = { pos: gl.createBuffer()!, nrm: gl.createBuffer()!, col: gl.createBuffer()!, idx: gl.createBuffer()!, count: 0 };
      this.meshes.set(id, g);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, g.pos);
    gl.bufferData(gl.ARRAY_BUFFER, m.pos, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, g.nrm);
    gl.bufferData(gl.ARRAY_BUFFER, m.nrm, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, g.col);
    gl.bufferData(gl.ARRAY_BUFFER, m.col, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, g.idx);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.idx, gl.STATIC_DRAW);
    g.count = m.idx.length;
  }

  /** Replace only the colours of a mesh. */
  setColors(id: string, col: Float32Array) {
    const g = this.meshes.get(id);
    if (!g) return;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, g.col);
    gl.bufferData(gl.ARRAY_BUFFER, col, gl.DYNAMIC_DRAW);
  }

  has(id: string) {
    return this.meshes.has(id);
  }

  delete(id: string) {
    const g = this.meshes.get(id);
    if (!g) return;
    const gl = this.gl;
    [g.pos, g.nrm, g.col].forEach((b) => gl.deleteBuffer(b));
    gl.deleteBuffer(g.idx);
    this.meshes.delete(id);
  }

  render(viewports: Viewport[]) {
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.prog);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const L = this.loc;
    for (const vp of viewports) {
      gl.viewport(vp.x, vp.y, vp.w, vp.h);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(vp.x, vp.y, vp.w, vp.h);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      const R = vp.R;
      gl.uniformMatrix3fv(L.uR as WebGLUniformLocation, false, new Float32Array([R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]));
      gl.uniform3f(L.uC as WebGLUniformLocation, vp.center[0], vp.center[1], vp.center[2]);
      const depth = Math.max(vp.halfW, vp.halfH) * 3;
      gl.uniform3f(L.uS as WebGLUniformLocation, 1 / vp.halfW, 1 / vp.halfH, 1 / depth);
      const opaque = vp.items.filter((i) => !i.translucent);
      const trans = vp.items.filter((i) => i.translucent);
      for (const it of opaque) this.drawItem(it, false);
      for (const it of opaque) if (it.ghost) this.drawItem(it, true);
      for (const it of trans) this.drawItem(it, false);
    }
    gl.disable(gl.SCISSOR_TEST);
  }

  private drawItem(it: DrawItem, ghost: boolean) {
    const g = this.meshes.get(it.id);
    if (!g || g.count === 0) return;
    const gl = this.gl;
    const L = this.loc;
    const bind = (buf: WebGLBuffer, loc: number) => {
      if (loc < 0) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    };
    bind(g.pos, L.aPos as number);
    bind(g.nrm, L.aNrm as number);
    bind(g.col, L.aCol as number);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, g.idx);
    gl.uniform1f(L.uAmbient as WebGLUniformLocation, it.ambient ?? 0.38);
    if (ghost) {
      gl.depthFunc(gl.GREATER);
      gl.depthMask(false);
      gl.uniform1f(L.uAlpha as WebGLUniformLocation, it.ghost ?? 0.3);
    } else {
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(!it.translucent);
      gl.uniform1f(L.uAlpha as WebGLUniformLocation, it.alpha ?? 1);
    }
    const [start, count] = it.range ?? [0, g.count];
    gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, start * 2);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
  }

  dispose() {
    for (const id of [...this.meshes.keys()]) this.delete(id);
    this.gl.deleteProgram(this.prog);
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}

// --- geometry helpers --------------------------------------------------------------------------

/** Area-weighted vertex normals of a triangle mesh. */
export function vertexNormals(pos: ArrayLike<number>, tris: ArrayLike<number>, nV: number): Float32Array {
  const n = new Float32Array(nV * 3);
  for (let i = 0; i < tris.length; i += 3) {
    const a = tris[i] * 3;
    const b = tris[i + 1] * 3;
    const c = tris[i + 2] * 3;
    const ux = pos[b] - pos[a];
    const uy = pos[b + 1] - pos[a + 1];
    const uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a];
    const vy = pos[c + 1] - pos[a + 1];
    const vz = pos[c + 2] - pos[a + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const k of [a, b, c]) {
      n[k] += nx;
      n[k + 1] += ny;
      n[k + 2] += nz;
    }
  }
  for (let v = 0; v < nV; v++) {
    const l = Math.hypot(n[3 * v], n[3 * v + 1], n[3 * v + 2]) || 1;
    n[3 * v] /= l;
    n[3 * v + 1] /= l;
    n[3 * v + 2] /= l;
  }
  return n;
}

let icoCache: { pos: Float32Array; idx: Uint16Array } | null = null;
/** Unit icosphere (one subdivision: 42 vertices, 80 triangles). */
export function icosphere(): { pos: Float32Array; idx: Uint16Array } {
  if (icoCache) return icoCache;
  const t = (1 + Math.sqrt(5)) / 2;
  const v: number[][] = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
  let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  const mid = new Map<string, number>();
  const m = (a: number, b: number) => {
    const k = a < b ? `${a},${b}` : `${b},${a}`;
    let i = mid.get(k);
    if (i === undefined) {
      i = v.length;
      v.push([(v[a][0] + v[b][0]) / 2, (v[a][1] + v[b][1]) / 2, (v[a][2] + v[b][2]) / 2]);
      mid.set(k, i);
    }
    return i;
  };
  const f2: number[][] = [];
  for (const [a, b, c] of f) {
    const ab = m(a, b);
    const bc = m(b, c);
    const ca = m(c, a);
    f2.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
  }
  f = f2;
  const pos = new Float32Array(v.length * 3);
  v.forEach((p, i) => {
    const l = Math.hypot(p[0], p[1], p[2]);
    pos[3 * i] = p[0] / l;
    pos[3 * i + 1] = p[1] / l;
    pos[3 * i + 2] = p[2] / l;
  });
  icoCache = { pos, idx: Uint16Array.from(f.flat()) };
  return icoCache;
}

/** Append geometry to growing arrays (for building marker meshes). */
export class MeshBuilder {
  pos: number[] = [];
  nrm: number[] = [];
  col: number[] = [];
  idx: number[] = [];

  sphere(c: ArrayLike<number>, r: number, rgb: [number, number, number]) {
    const s = icosphere();
    const base = this.pos.length / 3;
    for (let i = 0; i < s.pos.length / 3; i++) {
      this.pos.push(c[0] + r * s.pos[3 * i], c[1] + r * s.pos[3 * i + 1], c[2] + r * s.pos[3 * i + 2]);
      this.nrm.push(s.pos[3 * i], s.pos[3 * i + 1], s.pos[3 * i + 2]);
      this.col.push(...rgb);
    }
    for (const k of s.idx) this.idx.push(base + k);
  }

  /** Arrow from `c` along unit `d`, total length `len`, shaft radius `r`. */
  arrow(c: ArrayLike<number>, d: ArrayLike<number>, len: number, r: number, rgb: [number, number, number]) {
    const dl = Math.hypot(d[0], d[1], d[2]) || 1;
    const z = [d[0] / dl, d[1] / dl, d[2] / dl];
    const tmp = Math.abs(z[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    let x = [z[1] * tmp[2] - z[2] * tmp[1], z[2] * tmp[0] - z[0] * tmp[2], z[0] * tmp[1] - z[1] * tmp[0]];
    const xl = Math.hypot(x[0], x[1], x[2]);
    x = x.map((a) => a / xl);
    const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    const N = 10;
    const shaft = len * 0.68;
    const head = r * 2.6;
    const ring = (h: number, rad: number, nz: number) => {
      const base = this.pos.length / 3;
      for (let i = 0; i < N; i++) {
        const a = (i / N) * 2 * Math.PI;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        const dir = [x[0] * ca + y[0] * sa, x[1] * ca + y[1] * sa, x[2] * ca + y[2] * sa];
        this.pos.push(c[0] + z[0] * h + dir[0] * rad, c[1] + z[1] * h + dir[1] * rad, c[2] + z[2] * h + dir[2] * rad);
        const nn = [dir[0] + z[0] * nz, dir[1] + z[1] * nz, dir[2] + z[2] * nz];
        const l = Math.hypot(nn[0], nn[1], nn[2]);
        this.nrm.push(nn[0] / l, nn[1] / l, nn[2] / l);
        this.col.push(...rgb);
      }
      return base;
    };
    const tube = (b0: number, b1: number) => {
      for (let i = 0; i < N; i++) {
        const j = (i + 1) % N;
        this.idx.push(b0 + i, b0 + j, b1 + i, b1 + i, b0 + j, b1 + j);
      }
    };
    const s0 = ring(0, r, 0);
    const s1 = ring(shaft, r, 0);
    tube(s0, s1);
    const h0 = ring(shaft, head, 0.4);
    const tipBase = this.pos.length / 3;
    this.pos.push(c[0] + z[0] * len, c[1] + z[1] * len, c[2] + z[2] * len);
    this.nrm.push(z[0], z[1], z[2]);
    this.col.push(...rgb);
    for (let i = 0; i < N; i++) this.idx.push(h0 + i, h0 + ((i + 1) % N), tipBase);
    // caps (flat enough at this size)
    this.sphere(c, r * 1.05, rgb);
  }

  build(): MeshData {
    return { pos: new Float32Array(this.pos), nrm: new Float32Array(this.nrm), col: new Float32Array(this.col), idx: Uint16Array.from(this.idx) };
  }
}

// --- camera -------------------------------------------------------------------------------------

export type ViewName = 'lateral-left' | 'lateral-right' | 'medial-left' | 'medial-right' | 'dorsal' | 'ventral' | 'anterior' | 'posterior';

/** Camera rotation for a preset (rows: screen right, screen up, towards the viewer; MRI coords). */
export function viewMatrix(view: ViewName): Mat3 {
  const presets: Record<ViewName, { d: number[]; up: number[] }> = {
    'lateral-left': { d: [-1, 0, 0], up: [0, 0, 1] },
    'lateral-right': { d: [1, 0, 0], up: [0, 0, 1] },
    'medial-left': { d: [1, 0, 0], up: [0, 0, 1] },
    'medial-right': { d: [-1, 0, 0], up: [0, 0, 1] },
    dorsal: { d: [0, 0, 1], up: [0, 1, 0] },
    ventral: { d: [0, 0, -1], up: [0, 1, 0] },
    anterior: { d: [0, 1, 0], up: [0, 0, 1] },
    posterior: { d: [0, -1, 0], up: [0, 0, 1] },
  };
  return lookFrom(presets[view].d, presets[view].up);
}

/** Rotation whose third row is the direction from the object to the camera. */
export function lookFrom(d: number[], up: number[]): Mat3 {
  const dl = Math.hypot(d[0], d[1], d[2]);
  const z = d.map((a) => a / dl);
  const f = z.map((a) => -a);
  let r = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]];
  const rl = Math.hypot(r[0], r[1], r[2]);
  r = r.map((a) => a / rl);
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  return Float64Array.from([...r, ...u, ...z]);
}

/** Rotate a camera by screen-space drags: yaw about screen up, pitch about screen right. */
export function rotateView(R: Mat3, yaw: number, pitch: number): Mat3 {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  // Ry(yaw) then Rx(pitch), applied in view space: R' = Rx · Ry · R
  const Ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy];
  const Rx = [1, 0, 0, 0, cp, -sp, 0, sp, cp];
  const m = (A: ArrayLike<number>, B: ArrayLike<number>) => {
    const C = new Float64Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[i * 3 + j] += A[i * 3 + k] * B[k * 3 + j];
    return C;
  };
  return m(Rx, m(Ry, R));
}

/** Project a world point to view coordinates (x right, y up, z towards viewer), relative to center. */
export function toView(R: Mat3, c: ArrayLike<number>, p: ArrayLike<number>): [number, number, number] {
  const x = p[0] - c[0];
  const y = p[1] - c[1];
  const z = p[2] - c[2];
  return [R[0] * x + R[1] * y + R[2] * z, R[3] * x + R[4] * y + R[5] * z, R[6] * x + R[7] * y + R[8] * z];
}

/** Ray pick (orthographic): nearest triangle hit by the view ray through view point (vx, vy).
 * Returns the vertex of that triangle closest to the hit, or −1. */
export function pickVertex(R: Mat3, c: ArrayLike<number>, pos: ArrayLike<number>, tris: ArrayLike<number>, range: [number, number], vx: number, vy: number): number {
  let bestZ = -Infinity;
  let best = -1;
  const P = (i: number) => toView(R, c, [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]]);
  const cache = new Map<number, [number, number, number]>();
  const get = (i: number) => {
    let v = cache.get(i);
    if (!v) {
      v = P(i);
      cache.set(i, v);
    }
    return v;
  };
  for (let t = range[0]; t < range[0] + range[1]; t += 3) {
    const ia = tris[t];
    const ib = tris[t + 1];
    const ic = tris[t + 2];
    const a = get(ia);
    const b = get(ib);
    const cc = get(ic);
    // barycentric in the screen plane
    const d = (b[1] - cc[1]) * (a[0] - cc[0]) + (cc[0] - b[0]) * (a[1] - cc[1]);
    if (Math.abs(d) < 1e-18) continue;
    const l1 = ((b[1] - cc[1]) * (vx - cc[0]) + (cc[0] - b[0]) * (vy - cc[1])) / d;
    const l2 = ((cc[1] - a[1]) * (vx - cc[0]) + (a[0] - cc[0]) * (vy - cc[1])) / d;
    const l3 = 1 - l1 - l2;
    if (l1 < 0 || l2 < 0 || l3 < 0) continue;
    const z = l1 * a[2] + l2 * b[2] + l3 * cc[2];
    if (z > bestZ) {
      bestZ = z;
      best = l1 >= l2 && l1 >= l3 ? ia : l2 >= l3 ? ib : ic;
    }
  }
  return best;
}

// --- colours --------------------------------------------------------------------------------------

/** Resolve a CSS colour (hex, rgb(), or var(--name)) to [r, g, b] in 0..1. */
export function cssColor(c: string, el?: Element): [number, number, number] {
  let s = c.trim();
  const m = s.match(/^var\((--[\w-]+)\)$/);
  if (m && typeof window !== 'undefined') s = getComputedStyle(el ?? document.documentElement).getPropertyValue(m[1]).trim() || '#888888';
  if (s.startsWith('#')) {
    let h = s.slice(1);
    if (h.length === 3) h = h.split('').map((x) => x + x).join('');
    const n = parseInt(h.slice(0, 6), 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  }
  const r = s.match(/rgba?\(([^)]+)\)/);
  if (r) {
    const p = r[1].split(/[ ,/]+/).filter(Boolean).map(parseFloat);
    return [p[0] / 255, p[1] / 255, p[2] / 255];
  }
  return [0.5, 0.5, 0.5];
}
