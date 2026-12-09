/** Perceptually uniform colormaps as RGB lookup tables (256 entries). */

type RGB = [number, number, number];

function lut(stops: RGB[]): Uint8ClampedArray {
  const out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (stops.length - 1);
    const k = Math.min(Math.floor(x), stops.length - 2);
    const a = x - k;
    for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.round(stops[k][c] * (1 - a) + stops[k + 1][c] * a);
  }
  return out;
}

/** Viridis (matplotlib), sampled at 9 stops. For non-negative quantities (power, ITC). */
export const viridis = lut([
  [68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141],
  [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37],
]);

/** RdBu_r-like diverging map (blue = decrease, red = increase). For baseline-normalized values. */
export const rdbu = lut([
  [5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [247, 247, 247],
  [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31],
]);

export type ColormapName = 'viridis' | 'rdbu';
export const colormaps: Record<ColormapName, Uint8ClampedArray> = { viridis, rdbu };

export function colorAt(map: Uint8ClampedArray, v: number, vmin: number, vmax: number): RGB {
  const i = Math.max(0, Math.min(255, Math.round(((v - vmin) / (vmax - vmin || 1)) * 255)));
  return [map[i * 3], map[i * 3 + 1], map[i * 3 + 2]];
}
