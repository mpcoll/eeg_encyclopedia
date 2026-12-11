/**
 * Tests for the visualization page helpers. Fixtures from matplotlib 3.11 (jet), colorspacious 1.1
 * (CIELAB and Machado et al. 2009 CVD simulation at severity 100) and scipy 1.18 (t intervals);
 * script: data/scripts/make_visualization_fixtures.py.
 */
import { describe, expect, it } from 'vitest';
import { jet, lab, simulate, lightnessProfile, stepProfile, type RGB } from '../vzColor';
import { betweenCI, withinCI, differences } from '../vzErp';
import { contourSegments, convexHull, gfp, makeLayout, projectU, rereference, topoGrid, unproject, windowMean, type Vec3 } from '../vzTopo';
import { viridis } from '../../../../lib/dsp/colormaps';

const F = {"jet": {"0": [0.0, 0.0, 127.5], "30": [0.0, 0.0, 255.0], "64": [0.0, 128.5, 255.0], "100": [34.677, 255.0, 212.097], "128": [125.0, 255.0, 121.774], "160": [228.226, 255.0, 18.548], "200": [255.0, 118.704, 0.0], "230": [241.136, 7.593, 0.0], "255": [127.5, 0.0, 0.0]}, "lab": [[53.2314, 80.1144, 67.22], [54.718, 18.7878, -70.9254], [71.2833, -61.6544, 39.1613], [90.8548, -10.3068, 85.303], [14.9027, 40.6424, -32.3366], [53.584, 0.0045, -0.0072]], "cvd": {"deuteranopia": [[163.215, 144.281, 0.0], [0.0, 121.405, 252.535], [183.331, 169.531, 106.465], [255.0, 232.816, 56.792], [4.23, 39.335, 82.402], [128.0, 128.0, 128.0]], "protanopia": [[108.785, 95.027, 0.0], [41.175, 141.626, 255.0], [201.173, 182.149, 90.488], [253.528, 223.63, 0.0], [0.0, 33.569, 85.985], [128.0, 128.0, 128.0]], "tritanopia": [[255.0, 0.0, 14.888], [0.0, 159.378, 179.419], [0.0, 196.407, 176.577], [255.0, 213.587, 197.692], [67.345, 23.477, 46.096], [128.0, 128.0, 128.0]]}, "cols": [[255, 0, 0], [0, 128, 255], [37, 200, 99], [253, 231, 37], [68, 1, 84], [128, 128, 128]], "between": {"a": [[-0.834733, -10.027901, -4.080374, -6.052111, -5.82187], [-0.247134, -3.855912, -0.279804, -1.546366, 6.83006], [-2.440726, -3.597561, -3.454874, -4.228392, -5.0026], [1.490061, 3.235554, 1.794556, 4.187181, 1.872059], [-6.053983, -3.01086, -5.012291, -7.112959, -6.46818], [-1.662433, 1.126692, -3.282724, -3.230601, -0.738856], [0.35582, 1.545299, 3.893818, 3.28944, 2.311773], [4.809412, -2.187121, 5.511817, 1.549914, 0.131963], [-5.921125, -5.072926, -7.363551, -8.626828, -6.421766], [-1.599614, 1.317077, 0.000696, -1.106488, 0.729147], [0.573014, -0.867739, 2.152177, 2.149137, 0.554402], [-3.393266, -1.369341, -6.815437, -0.447399, -0.844912]], "b": [[-0.244093, -12.219128, -4.725842, -8.100516, -5.415907], [-1.268785, -5.228162, -2.997989, -0.86454, 6.582838], [-2.687162, -3.459679, -4.105647, -5.867638, -6.802841], [-0.310139, 3.605626, -0.665825, 2.590811, 0.550815], [-6.829364, -3.435511, -7.261388, -9.842973, -7.472594], [-1.44887, 0.883751, -4.067073, -4.547757, -1.445623], [-0.887515, 1.362506, 2.099371, 2.42368, 1.200993], [4.352771, -2.962483, 7.061851, 2.048568, 0.628701], [-8.960628, -6.413243, -8.972162, -9.094106, -9.700793], [-1.425115, 1.38406, -2.301374, -3.085037, -1.072025], [-0.38369, -1.226768, 3.200063, 0.951692, 0.321905], [-4.237848, -0.609414, -7.073279, -0.078848, -2.922587]], "mean": [-1.2437254868966001, -1.8970615474853052, -1.4113325764255025, -1.7646226560760185, -1.072398337938795], "half": [1.939562883983364, 2.2929036885576437, 2.6732740325602573, 2.6529902630962883, 2.6113545508493967]}, "within": {"half_a": [0.4414588240164308, 0.3747035715042915, 0.6180949973685432, 0.49207513664586267, 0.49165963305047955], "half_b": [0.44145882401643094, 0.37470357150429157, 0.6180949973685432, 0.49207513664586283, 0.49165963305047927]}, "diff": {"mean": [0.7838109527836484, 0.46280892155249487, 1.0727753426735382, 1.0242660328032216, 1.0565281873846004], "half": [0.624317056153314, 0.5299108726910059, 0.8741183281135563, 0.695899331951173, 0.6953117211313672]}};

describe('vzColor', () => {
  it('matches matplotlib jet', () => {
    for (const [i, rgb] of Object.entries(F.jet)) for (let c = 0; c < 3; c++) expect(Math.abs(jet[Number(i) * 3 + c] - (rgb as number[])[c])).toBeLessThanOrEqual(0.51);
  });
  it('matches colorspacious CIELAB', () => {
    F.cols.forEach((c, i) => lab(c as RGB).forEach((v, k) => expect(v).toBeCloseTo(F.lab[i][k], 1)));
  });
  it('matches colorspacious CVD simulation', () => {
    for (const v of ['deuteranopia', 'protanopia', 'tritanopia'] as const)
      F.cols.forEach((c, i) => simulate(c as RGB, v).forEach((x, k) => expect(Math.abs(x - F.cvd[v][i][k])).toBeLessThanOrEqual(1.01)));
  });
  it('jet lightness is not monotonic; viridis is', () => {
    const lj = lightnessProfile(jet);
    const lv = lightnessProfile(viridis);
    const peak = lj.indexOf(Math.max(...lj));
    expect(peak).toBeGreaterThan(10);
    expect(peak).toBeLessThan(54);
    for (let i = 1; i < lv.length; i++) expect(lv[i]).toBeGreaterThan(lv[i - 1]);
    const sj = stepProfile(jet);
    const sv = stepProfile(viridis);
    expect(Math.max(...sj) / Math.min(...sj)).toBeGreaterThan(1.8 * (Math.max(...sv) / Math.min(...sv)));
  });
});

describe('vzErp', () => {
  const a = F.between.a.map((r: number[]) => Float64Array.from(r));
  const b = F.between.b.map((r: number[]) => Float64Array.from(r));
  it('between-participant interval matches scipy', () => {
    const band = betweenCI(a);
    band.mean.forEach((v, t) => expect(v).toBeCloseTo(F.between.mean[t], 5));
    band.half.forEach((v, t) => expect(v).toBeCloseTo(F.between.half[t], 4));
  });
  it('Cousineau–Morey interval matches numpy', () => {
    const [wa, wb] = withinCI([a, b]);
    wa.half.forEach((v, t) => expect(v).toBeCloseTo(F.within.half_a[t], 4));
    wb.half.forEach((v, t) => expect(v).toBeCloseTo(F.within.half_b[t], 4));
  });
  it('difference interval matches scipy', () => {
    const band = betweenCI(differences(a, b));
    band.half.forEach((v, t) => expect(v).toBeCloseTo(F.diff.half[t], 4));
  });
});

describe('vzTopo', () => {
  it('projects and unprojects', () => {
    expect(projectU([0, 0, 1])).toEqual([0, 0]);
    const p = projectU([1, 0, 0]);
    expect(p[0]).toBeCloseTo(1, 9);
    const u = unproject(0.3, -0.5);
    const q = projectU(u);
    expect(q[0]).toBeCloseTo(0.3, 9);
    expect(q[1]).toBeCloseTo(-0.5, 9);
  });
  it('finds a convex hull', () => {
    const h = convexHull([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]);
    expect(h.length).toBe(4);
  });
  it('draws a circle as a closed contour', () => {
    const n = 41;
    const g = Float64Array.from({ length: n * n }, (_, i) => Math.hypot((i % n) - 20, Math.floor(i / n) - 20));
    const segs = contourSegments(g, n, 10);
    const len = segs.reduce((s, [x1, y1, x2, y2]) => s + Math.hypot(x2 - x1, y2 - y1), 0);
    expect(len).toBeCloseTo(2 * Math.PI * 10, 0);
  });
  it('interpolates electrode values and masks the extents', () => {
    const u: Vec3[] = [];
    for (let th = 20; th <= 60; th += 20) for (let ph = 0; ph < 360; ph += 45) u.push([Math.sin((th * Math.PI) / 180) * Math.cos((ph * Math.PI) / 180), Math.sin((th * Math.PI) / 180) * Math.sin((ph * Math.PI) / 180), Math.cos((th * Math.PI) / 180)]);
    u.push([0, 0, 1]);
    const L = makeLayout(u, 41);
    const vals = u.map((v) => v[0]);
    const g = topoGrid(L, vals, 'spline', 'box');
    const centre = 20 * 41 + 20;
    expect(g[centre]).toBeCloseTo(0, 2);
    const n = (e: 'local' | 'head' | 'box') => L.mask[e].reduce((s, v) => s + v, 0);
    expect(n('local')).toBeLessThan(n('head'));
    expect(n('head')).toBeLessThan(n('box'));
    expect(topoGrid(L, vals, 'nearest', 'head').filter((v) => Number.isFinite(v)).every((v) => vals.includes(v))).toBe(true);
  });
  it('GFP is reference-free and window means average samples', () => {
    const d = [Float64Array.from([1, 2, 3]), Float64Array.from([0, 0, 1]), Float64Array.from([2, -1, 0])];
    const g1 = gfp(d);
    const g2 = gfp(rereference(d, [1]));
    g1.forEach((v, t) => expect(v).toBeCloseTo(g2[t], 12));
    expect(rereference(d, [1])[1].every((v) => v === 0)).toBe(true);
    expect(windowMean(d, [0, 0.1, 0.2], 0.05, 0.25)[0]).toBeCloseTo(2.5, 12);
  });
});
