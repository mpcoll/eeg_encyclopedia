/**
 * Colour helpers for the visualization page: matplotlib's jet, CIELAB lightness, colour-vision
 * deficiency simulation (Machado, Oliveira & Fernandes, 2009, severity 1) and greyscale.
 * Tested against matplotlib and colorspacious (src/components/demos/reporting/__tests__/vzColor.test.ts).
 */
import { colormaps } from '../../../lib/dsp/colormaps';

export type RGB = [number, number, number];

type Seg = [number, number][];
/** matplotlib's _jet_data (segmentdata: x, value; continuous at every break). */
const JET: { r: Seg; g: Seg; b: Seg } = {
  r: [[0, 0], [0.35, 0], [0.66, 1], [0.89, 1], [1, 0.5]],
  g: [[0, 0], [0.125, 0], [0.375, 1], [0.64, 1], [0.91, 0], [1, 0]],
  b: [[0, 0.5], [0.11, 1], [0.34, 1], [0.65, 0], [1, 0]],
};

function seg(s: Seg, x: number): number {
  for (let i = 1; i < s.length; i++)
    if (x <= s[i][0]) {
      const [x0, y0] = s[i - 1];
      const [x1, y1] = s[i];
      return y0 + ((x - x0) / (x1 - x0)) * (y1 - y0);
    }
  return s[s.length - 1][1];
}

/** matplotlib's jet as a 256-entry LUT (index i = round(x · 255), as matplotlib samples it). */
export const jet: Uint8ClampedArray = (() => {
  const out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    out[i * 3] = Math.round(255 * seg(JET.r, x));
    out[i * 3 + 1] = Math.round(255 * seg(JET.g, x));
    out[i * 3 + 2] = Math.round(255 * seg(JET.b, x));
  }
  return out;
})();

export type VzMap = 'jet' | 'viridis' | 'rdbu';
export const VZ_MAPS: Record<VzMap, Uint8ClampedArray> = { jet, viridis: colormaps.viridis, rdbu: colormaps.rdbu };
export const VZ_MAP_LABEL: Record<VzMap, string> = { jet: 'Jet (rainbow)', viridis: 'Viridis', rdbu: 'RdBu_r (diverging)' };

/** Colour of value v for limits [vmin, vmax] (clipped). */
export function mapColor(map: Uint8ClampedArray, v: number, vmin: number, vmax: number): RGB {
  const k = Math.max(0, Math.min(255, Math.round(((v - vmin) / (vmax - vmin || 1)) * 255)));
  return [map[k * 3], map[k * 3 + 1], map[k * 3 + 2]];
}

/* ---------- sRGB, CIE XYZ, CIELAB ---------- */
const toLin = (c: number) => {
  const x = c / 255;
  return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
};
const fromLin = (x: number) => {
  const c = Math.max(0, Math.min(1, x));
  return 255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
};

/** Relative luminance Y (0–1) of an sRGB colour (D65). */
export function luminance([r, g, b]: RGB): number {
  return 0.2126 * toLin(r) + 0.7152 * toLin(g) + 0.0722 * toLin(b);
}

const fLab = (t: number) => (t > (6 / 29) ** 3 ? Math.cbrt(t) : t / (3 * (6 / 29) ** 2) + 4 / 29);

/** CIELAB lightness L* (0–100) of an sRGB colour. */
export function lightness(c: RGB): number {
  return 116 * fLab(luminance(c)) - 16;
}

/** CIELAB L*, a*, b* (D65 white) of an sRGB colour. */
export function lab([r, g, b]: RGB): [number, number, number] {
  const R = toLin(r);
  const G = toLin(g);
  const B = toLin(b);
  const X = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047;
  const Y = 0.2126 * R + 0.7152 * G + 0.0722 * B;
  const Z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883;
  const fx = fLab(X);
  const fy = fLab(Y);
  const fz = fLab(Z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

/** Euclidean distance in CIELAB (ΔE*ab, CIE76) between two sRGB colours. */
export function deltaE(a: RGB, b: RGB): number {
  const p = lab(a);
  const q = lab(b);
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

/* ---------- Colour-vision deficiency ---------- */
export type Vision = 'normal' | 'deuteranopia' | 'protanopia' | 'tritanopia' | 'grey';
export const VISION_LABEL: Record<Vision, string> = {
  normal: 'Normal',
  deuteranopia: 'Deuteranopia',
  protanopia: 'Protanopia',
  tritanopia: 'Tritanopia',
  grey: 'Greyscale',
};

/** Machado et al. (2009) matrices for full dichromacy (severity 1), applied to linear RGB. */
const MACHADO: Record<'deuteranopia' | 'protanopia' | 'tritanopia', number[]> = {
  protanopia: [0.152286, 1.052583, -0.204868, 0.114503, 0.786281, 0.099216, -0.003882, -0.048116, 1.051998],
  deuteranopia: [0.367322, 0.860646, -0.227968, 0.280085, 0.672501, 0.047413, -0.01182, 0.04294, 0.968881],
  tritanopia: [1.255528, -0.076749, -0.178779, -0.078411, 0.930809, 0.147602, 0.004733, 0.691367, 0.3039],
};

/** How a colour looks with the given vision (greyscale keeps CIELAB lightness). */
export function simulate(c: RGB, vision: Vision): RGB {
  if (vision === 'normal') return c;
  if (vision === 'grey') {
    const v = Math.round(fromLin(luminance(c)));
    return [v, v, v];
  }
  const M = MACHADO[vision];
  const l = [toLin(c[0]), toLin(c[1]), toLin(c[2])];
  const o = [0, 1, 2].map((i) => M[i * 3] * l[0] + M[i * 3 + 1] * l[1] + M[i * 3 + 2] * l[2]);
  return [Math.round(fromLin(o[0])), Math.round(fromLin(o[1])), Math.round(fromLin(o[2]))];
}

/** A LUT as seen with the given vision. */
export function simulateLut(map: Uint8ClampedArray, vision: Vision): Uint8ClampedArray {
  if (vision === 'normal') return map;
  const out = new Uint8ClampedArray(map.length);
  for (let i = 0; i < map.length / 3; i++) {
    const s = simulate([map[i * 3], map[i * 3 + 1], map[i * 3 + 2]], vision);
    out[i * 3] = s[0];
    out[i * 3 + 1] = s[1];
    out[i * 3 + 2] = s[2];
  }
  return out;
}

/** Lightness L* along a LUT (n samples). */
export function lightnessProfile(map: Uint8ClampedArray, n = 64): number[] {
  return Array.from({ length: n }, (_, i) => {
    const k = Math.round((i / (n - 1)) * 255);
    return lightness([map[k * 3], map[k * 3 + 1], map[k * 3 + 2]]);
  });
}

/**
 * Perceptual step between neighbouring colours along a LUT, as a percentage of the total
 * (n steps): flat for a perceptually uniform map.
 */
export function stepProfile(map: Uint8ClampedArray, n = 32): number[] {
  const col = (i: number): RGB => {
    const k = Math.round((i / n) * 255);
    return [map[k * 3], map[k * 3 + 1], map[k * 3 + 2]];
  };
  const d = Array.from({ length: n }, (_, i) => deltaE(col(i), col(i + 1)));
  const tot = d.reduce((a, b) => a + b, 0);
  return d.map((v) => (100 * v) / tot);
}
