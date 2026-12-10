import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeLeadfield, decodeMesh, DEFAULT_MONTAGES, ico3ToIco4, ico4ToIco3, labelVertices, leadfieldColumn, pickMontage, simulateScalp } from '../sourceModel';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}

describe('template source model', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const fixed = decodeLeadfield(...pair('src_lf_fixed'));
  const free = decodeLeadfield(...pair('src_lf_free'));

  it('has the expected sizes', () => {
    expect(mesh.nVertices).toBe(5124);
    expect(mesh.nLh).toBe(2562);
    expect(mesh.tris.length).toBe(10240 * 3);
    expect(mesh.nTrisLh).toBe(5120);
    expect(mesh.ico3.length).toBe(1284);
    expect(fixed.nChan).toBe(86);
    expect(fixed.nSrc).toBe(5124);
    expect(free.nSrc).toBe(1284);
    expect(free.nOri).toBe(3);
    expect(mesh.montages).toEqual(DEFAULT_MONTAGES);
  });

  it('left hemisphere is on the left, frontal pole in front', () => {
    expect(mesh.pos[0]).toBeLessThan(0);
    expect(mesh.pos[3 * 3000]).toBeGreaterThan(0);
    const fp = mesh.electrodes.names.indexOf('Fpz');
    const oz = mesh.electrodes.names.indexOf('Oz');
    expect(mesh.electrodes.pos[3 * fp + 1]).toBeGreaterThan(mesh.electrodes.pos[3 * oz + 1]);
  });

  it('pickMontage subsets in order and applies the average reference', () => {
    const lf = pickMontage(fixed, ['Cz', 'Oz', 'fp1']);
    expect(lf.channels).toEqual(['Cz', 'Oz', 'Fp1']);
    const raw = [fixed.channels.indexOf('Cz'), fixed.channels.indexOf('Oz'), fixed.channels.indexOf('Fp1')];
    for (const j of [0, 100, 4000]) {
      const g = raw.map((c) => fixed.G[c * fixed.nSrc + j]);
      const m = (g[0] + g[1] + g[2]) / 3;
      for (let c = 0; c < 3; c++) expect(lf.G[c * lf.nSrc + j]).toBeCloseTo(g[c] - m, 10);
    }
    const lf64 = pickMontage(fixed, '64');
    expect(lf64.nChan).toBe(64);
    let s = 0;
    for (let c = 0; c < 64; c++) s += lf64.G[c * lf64.nSrc + 77];
    expect(Math.abs(s)).toBeLessThan(1e-9);
    expect(() => pickMontage(fixed, ['Cz', 'XX'])).toThrow();
  });

  it('free leadfield along the normal equals the fixed leadfield', () => {
    for (const k of [0, 500, 1283]) {
      const v = mesh.ico3[k];
      const n: [number, number, number] = [mesh.normals[3 * v], mesh.normals[3 * v + 1], mesh.normals[3 * v + 2]];
      const a = leadfieldColumn(free, k, n);
      const b = leadfieldColumn(fixed, v);
      for (let c = 0; c < 86; c++) expect(a[c]).toBeCloseTo(b[c], 3);
    }
  });

  it('ico-3 ⇄ ico-4 round trip and linear upsampling', () => {
    const v3 = Float32Array.from(mesh.ico3, (v) => mesh.pos[3 * v]); // x coordinate
    const up = ico3ToIco4(mesh, v3);
    expect(Array.from(ico4ToIco3(mesh, up))).toEqual(Array.from(v3));
    let err = 0;
    for (let v = 0; v < mesh.nVertices; v++) err = Math.max(err, Math.abs(up[v] - mesh.pos[3 * v]));
    expect(err).toBeLessThan(0.012); // midpoint of a ~1 cm edge on a curved surface
  });

  it('labels', () => {
    const lh = labelVertices(mesh, 'fusiform', 'lh');
    const rh = labelVertices(mesh, 'fusiform', 'rh');
    expect(lh.length).toBeGreaterThan(20);
    expect(lh.every((v) => v < 2562)).toBe(true);
    expect(rh.every((v) => v >= 2562)).toBe(true);
    expect(mesh.labelNames.length).toBe(34);
  });

  it('simulateScalp reaches the requested SNR and keeps the reference', () => {
    const lf = pickMontage(fixed, '32');
    const amp = Float64Array.from({ length: 200 }, (_, t) => 10 * Math.sin(t / 5));
    const { data, signal, noise } = simulateScalp(lf, [{ index: 1000, amplitude: amp }], { snr: 2, seed: 3 });
    let ps = 0;
    let pn = 0;
    for (let c = 0; c < 32; c++)
      for (let t = 0; t < 200; t++) {
        ps += signal[c][t] ** 2;
        pn += noise[c][t] ** 2;
        expect(data[c][t]).toBeCloseTo(signal[c][t] + noise[c][t], 12);
      }
    expect(Math.sqrt(ps / pn)).toBeCloseTo(2, 6);
    let m = 0;
    for (let c = 0; c < 32; c++) m += noise[c][50];
    expect(Math.abs(m)).toBeLessThan(1e-9);
  });
});
