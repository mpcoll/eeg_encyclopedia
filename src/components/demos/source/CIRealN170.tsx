/**
 * Real data, no ground truth: the ERP CORE N170 (faces − cars, grand average of 37 participants,
 * 110–150 ms) localized with six methods on the fsaverage template and the 28 ERP CORE channels.
 * Where do the methods put the peak, and how similar are their maps?
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { Checkbox } from '../ui';
import { WrapSeg } from './resSeg';
import CodeBlock from '../CodeBlock';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { makeLcmv, makeMinNorm, type GainMatrix } from '../../../lib/dsp/inverse';
import { mxne } from '../../../lib/dsp/sparse';
import { absCorrelation, erpInverseInputs, ARENA_MXNE_ALPHA } from '../../../lib/dsp/inverseCompare';
import { afterPaint, loadModel, regionName, type Model } from './resShared';
import { realN170Code } from './code/compareInverse';

type M = 'MNE' | 'dSPM' | 'sLORETA' | 'eLORETA' | 'LCMV' | 'MxNE';
const METHODS: M[] = ['MNE', 'dSPM', 'sLORETA', 'eLORETA', 'LCMV', 'MxNE'];
export const N170_WINDOW_MS: [number, number] = [110, 150];

export interface N170Result {
  method: M;
  map: Float64Array;
  peak: number;
}

/** All six estimates of the N170 difference (exported for tests). */
export function n170Estimates(model: Model, avg: ErpcoreAverages): N170Result[] {
  const diff = avg.data[0].map((subj, s) => subj.map((x, c) => x.map((v, t) => v - avg.data[1][s][c][t])));
  const inp = erpInverseInputs(diff, avg.times, N170_WINDOW_MS, [-200, 0], [0, 500]);
  const gain: GainMatrix = model.gain;
  const out: N170Result[] = [];
  for (const m of METHODS) {
    let e: Float64Array;
    if (m === 'LCMV') e = makeLcmv(gain, inp.dataCov, inp.noiseCov).apply(inp.x);
    else if (m === 'MxNE') e = mxne(gain, inp.noiseCov, inp.xs, { alpha: ARENA_MXNE_ALPHA }).rms;
    else e = makeMinNorm(gain, inp.noiseCov, m).apply(inp.x);
    let mx = 0;
    let pk = 0;
    for (let i = 0; i < e.length; i++)
      if (Math.abs(e[i]) > mx) {
        mx = Math.abs(e[i]);
        pk = i;
      }
    out.push({ method: m, map: e.map((v) => Math.abs(v) / (mx || 1)), peak: pk });
  }
  return out;
}

export default function CIRealN170() {
  const [model, setModel] = useState<Model | null>(null);
  const [res, setRes] = useState<N170Result[] | null>(null);
  const [method, setMethod] = useState<M>('MNE');
  const [inflated, setInflated] = useState(false);
  useEffect(() => {
    let cancel = () => {};
    loadErpcoreAverages('n170').then(async (avg) => {
      const m = await loadModel(avg.meta.channels);
      setModel(m);
      cancel = afterPaint(() => setRes(n170Estimates(m, avg)));
    });
    return () => cancel();
  }, []);

  const shown = res?.find((r) => r.method === method) ?? null;
  const markers = useMemo(() => (shown && model ? [{ vertex: shown.peak, color: 'var(--fig-pos)', label: 'peak', size: 0.003 }] : []), [shown, model]);
  const corr = useMemo(() => {
    if (!res) return null;
    const lin = res.filter((r) => r.method !== 'MxNE');
    return lin.map((a) => lin.map((b) => absCorrelation(a.map, b.map)));
  }, [res]);

  return (
    <div>
      <div className="demo-controls">
        <WrapSeg label="Map shown" options={METHODS.map((m) => ({ value: m, label: m }))} value={method} onChange={setMethod} />
        <Checkbox label="Inflated surface" checked={inflated} onChange={setInflated} />
      </div>
      <BrainView
        mesh={model?.mesh ?? null}
        values={shown?.map ?? null}
        colormap="sequential"
        limits={[0, 1]}
        threshold={0.5}
        views={['lateral-left', 'ventral', 'lateral-right']}
        columns={3}
        surface={inflated ? 'inflated' : 'pial'}
        markers={markers}
        colorbar={{ label: `${method}, |estimate| / max` }}
        ariaLabel={`${method} estimate of the N170 difference`}
      />
      {res && model && (
        <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
          <table className="demo-table">
            <thead>
              <tr>
                <th>Method</th>
                <th>Peak</th>
                {corr && res.filter((r) => r.method !== 'MxNE').map((r) => <th key={r.method}>r with {r.method}</th>)}
              </tr>
            </thead>
            <tbody>
              {res.map((r, i) => (
                <tr key={r.method} onClick={() => setMethod(r.method)} style={{ cursor: 'pointer', background: r.method === method ? 'var(--accent-soft)' : undefined }}>
                  <td>{r.method === method ? <b>{r.method}</b> : r.method}</td>
                  <td>{regionName(model.mesh, r.peak)}</td>
                  {corr && corr.map((_, j) => <td key={j}>{r.method === 'MxNE' ? '' : i === j ? '1' : corr[i][j].toFixed(2)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="demo-readout">{!res && <span>Loading the ERP CORE N170 and computing six estimates…</span>}</div>
      <p className="demo-note">
        Real data: the ERP CORE N170, faces − cars, grand average of the authors’ averages for 37 participants, mean over 110–150 ms, on the 28 scalp channels of the
        excerpt (average reference) and the fsaverage template with template electrode positions. Noise covariance: the baseline (−200 to 0 ms) of the participants’
        difference waves, divided by 37; LCMV’s data covariance: the same over 0–500 ms (an unusual choice, forced by having averages only). λ² = 1/9, depth 0.8; MxNE on
        the 10 samples of the window, α = {ARENA_MXNE_ALPHA}%. r: correlation between the absolute maps of two methods over the 5124 sources. Click a row to show its map.
      </p>
      <CodeBlock code={realN170Code()} title="MNE-Python: the same six estimates" />
    </div>
  );
}
