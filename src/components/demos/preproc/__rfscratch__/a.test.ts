import { it } from 'vitest';
import { capElectrodes, scalpOf, potentials, scenarioDipoles, schemeMatrix, relError, pearsonIdx, SCENARIO_TARGET, backgroundLeadField, transformedCov, unitOf, sourceGrid, type Scenario, type Scheme, type ChannelSet } from '../rfSim';
import { applyVec } from '../../../../lib/dsp/reference';
it('arena', () => {
  console.log('grid', sourceGrid().length);
  for (const sc of ['posterior','temporal','n170','vertex'] as Scenario[]) for (const set of ['32','64'] as ChannelSet[]) {
    const names = capElectrodes(set); const scalp = scalpOf(set);
    const idx = scalp.map(n => names.indexOf(n)); const t = names.indexOf(SCENARIO_TARGET[sc]);
    const v = potentials(scenarioDipoles(sc), names);
    const L = backgroundLeadField(names);
    const pairs: [number, number][] = [];
    for (const i of idx) for (const j of idx) if (i < j) { const a = unitOf(names[i]), b = unitOf(names[j]); if (0.09*Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]) > 0.10) pairs.push([i,j]); }
    const row: string[] = [];
    for (const s of ['infinity','cz','mastoids','nose','average','rest','csd'] as Scheme[]) {
      const M = schemeMatrix(s, names, scalp); const y = applyVec(M, v);
      const C = transformedCov(M, L, 1, 0.25);
      let r = 0; for (const [i,j] of pairs) r += Math.abs(C[i][j]/Math.sqrt(C[i][i]*C[j][j])); r /= pairs.length;
      row.push(`${s}: amp ${y[t].toFixed(2)} snr ${(Math.abs(y[t])/Math.sqrt(C[t][t])).toFixed(2)} noise ${Math.sqrt(C[t][t]).toFixed(2)} shape ${pearsonIdx(y,v,idx).toFixed(3)} |r| ${r.toFixed(2)}`);
    }
    console.log(sc, set, pairs.length, '\n  ' + row.join('\n  '));
  }
});
