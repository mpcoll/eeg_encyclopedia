import { test } from 'vitest';
import { connectivityData, summarize, CN_SCHEMES } from '../RFConnectivity';
import { FAR_CM } from '../rfConstants';
test('c', () => {
  const d = connectivityData();
  for (const s of CN_SCHEMES) {
    const sm = summarize(d, s);
    const si = d.names.indexOf('O1');
    const far = d.names.map((_, i) => i).filter((i) => i !== si && d.scalpIdx.includes(i) && d.dist[si][i] >= FAR_CM && Number.isFinite(d.corr[s][si][i]));
    console.log(s, sm.farAbs.toFixed(3), 'O1far', (far.reduce((a, i) => a + d.corr[s][si][i], 0) / far.length).toFixed(3), sm.curve.map((v) => v.toFixed(2)).join(' '));
  }
});
