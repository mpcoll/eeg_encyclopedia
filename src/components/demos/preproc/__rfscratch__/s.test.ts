import { it } from 'vitest';
import { capElectrodes, scalpOf, potentials, scenarioDipoles, schemeMatrix, relError, SCENARIO_TARGET, type Scenario, type Scheme, type ChannelSet } from '../rfSim';
import { applyVec } from '../../../../lib/dsp/reference';
it('scan', () => {
  for (const sc of ['posterior','temporal','n170','vertex'] as Scenario[]) {
    for (const set of ['19','32','64'] as ChannelSet[]) {
      const names = capElectrodes(set); const scalp = scalpOf(set);
      const v = potentials(scenarioDipoles(sc), names);
      const idx = scalp.map(n => names.indexOf(n));
      const t = names.indexOf(SCENARIO_TARGET[sc]);
      const row: string[] = [];
      for (const s of ['infinity','cz','mastoids','nose','average','rest','csd'] as Scheme[]) {
        const t0 = performance.now();
        const M = schemeMatrix(s, names, scalp);
        const y = applyVec(M, v);
        row.push(`${s}:${y[t].toFixed(2)}${s!=='csd'?'/'+(100*relError(y,v,idx)).toFixed(0)+'%':''}(${(performance.now()-t0).toFixed(0)}ms)`);
      }
      const yw = applyVec(schemeMatrix('rest', names, scalp, 'wrong'), v);
      console.log(sc, set, 'P8', v[names.indexOf('P8')].toFixed(2), 'Cz', v[names.indexOf('Cz')].toFixed(2), 'TP9', v[names.indexOf('TP9')].toFixed(2), 'Nose', v[names.indexOf('Nose')].toFixed(2), row.join(' '), 'restWrong', (100*relError(yw,v,idx)).toFixed(0)+'%');
    }
  }
});
