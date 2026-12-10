import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { NearestGrid, icp, fitFiducials, applyT, dist, rotationAngleDeg, type V3 } from '../digitization';
import { headShape, type DigHead } from '../digSim';
import { gaussian, rng } from '../random';
const head: DigHead = JSON.parse(readFileSync(resolve(__dirname, '../../../../public/data/src_dig_head.json'), 'utf8'));
const grid = new NearestGrid(head.scalp, 8);
it('icp convergence', () => {
  const f = head.fiducials;
  const dig = { ...f, lpa: [f.lpa[0], f.lpa[1], f.lpa[2] - 10] as V3, rpa: [f.rpa[0], f.rpa[1], f.rpa[2] - 10] as V3 };
  const hsp = headShape(head, 1, 1);
  const g = gaussian(rng(5));
  const face = head.face.filter((_, i) => i % 18 === 0).map((i) => head.scalp[i].map((v) => v + g()) as V3);
  for (const n of [20, 50, 200, 1000]) for (const [nm, pts] of [['hsp', hsp], ['hsp+face', [...hsp, ...face]]] as const) {
    const T = icp({ fid: dig, hsp: pts as V3[] }, { fid: f, surface: grid }, { nIter: n, useFiducials: false });
    const e = head.pos.map((p) => dist(applyT(T, p), p));
    console.log('RES', n, nm, pts.length, rotationAngleDeg(T.R).toFixed(2), (e.reduce((a, b) => a + b) / e.length).toFixed(2));
  }
});
