/**
 * Real data: the ERP CORE N170 grand average (37 participants, 28 electrodes) localized on the
 * fsaverage template with the minimum-norm family, with the noise covariance of the grand average
 * estimated from the participants' pre-stimulus intervals.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { loadN170NoiseCov, type GaContrast, type N170NoiseCov } from '../../../lib/data/erpcoreSource';
import { loadLeadfieldFixed, loadSourceMesh, pickMontage, vertexPlace, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import type { MinNormMethod } from '../../../lib/dsp/inverse';
import CodeBlock from '../CodeBlock';
import { erpcoreLoader } from '../erp/code/erpcore';
import { LinePlot, Segmented, Slider } from '../ui';
import { n170Code } from './code/minimumNorm';
import { CONTRAST_LABEL, column, grandAverageData, maxOverTime, n170Operator, sampleAt, topRegions } from './mnReal';
import { METHOD_UNIT, absArgmax, fmtSig, useDebounced } from './mnShared';

export const N170_DEFAULT_MS = 129;
const METHODS: MinNormMethod[] = ['MNE', 'dSPM', 'sLORETA', 'eLORETA'];

export default function MNRealN170() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [lf, setLf] = useState<Leadfield | null>(null);
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [nc, setNc] = useState<N170NoiseCov | null>(null);
  const [error, setError] = useState('');
  const [contrast, setContrast] = useState<GaContrast>('diff');
  const [method, setMethod] = useState<MinNormMethod>('dSPM');
  const [msUi, setMs] = useState(N170_DEFAULT_MS);
  const ms = useDebounced(msUi, 60);

  useEffect(() => {
    Promise.all([loadSourceMesh(), loadLeadfieldFixed(), loadErpcoreAverages('n170'), loadN170NoiseCov()]).then(
      ([m, l, a, n]) => {
        setMesh(m);
        setLf(pickMontage(l, n.meta.channels));
        setAvg(a);
        setNc(n);
      },
      (e) => setError(String(e?.message ?? e)),
    );
  }, []);

  const data = useMemo(() => (avg ? grandAverageData(avg, contrast) : null), [avg, contrast]);
  const inv = useMemo(() => (lf && nc ? n170Operator(lf, nc, contrast, method) : null), [lf, nc, contrast, method]);
  const lim = useMemo(() => (inv && data && avg ? maxOverTime(inv, data, avg, 0, 400) : 1), [inv, data, avg]);
  const t = avg ? sampleAt(avg, ms) : 0;
  const tMs = avg ? (avg.meta.tmin + t / avg.meta.sfreq) * 1000 : ms;
  const est = useMemo(() => (inv && data ? inv.apply(column(data, t)) : null), [inv, data, t]);
  const values = useMemo(() => (est ? Float32Array.from(est, Math.abs) : null), [est]);
  const peak = est ? absArgmax(est) : 0;
  const markers = useMemo(() => (est ? [{ vertex: peak, color: 'var(--fig-pos)' }] : []), [est, peak]);
  const regions = useMemo(() => (mesh && est ? topRegions(mesh, est) : []), [mesh, est]);

  const tAxis = useMemo(() => (avg ? Array.from(avg.times, (x) => x * 1000) : []), [avg]);
  const ch = (name: string) => (avg ? avg.meta.channels_mne.indexOf(name) : -1);

  const code = avg && lf ? (
    <CodeBlock
      code={n170Code({ subjects: avg.meta.subjects, loader: erpcoreLoader('N170', avg.meta.subjects), channels: lf.channels, contrast, method, tMs })}
      note="Downloads the 37 participants’ epoch files from OSF (about 300 MB) and fsaverage (about 240 MB) the first time; prints the peak shown above."
    />
  ) : null;

  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Data" options={(['faces', 'cars', 'diff'] as GaContrast[]).map((c) => ({ value: c, label: CONTRAST_LABEL[c] }))} value={contrast} onChange={setContrast} />
        <Segmented label="Method" options={METHODS.map((m) => ({ value: m, label: m }))} value={method} onChange={setMethod} />
      </div>
      <div className="demo-controls">
        <Slider label="Time" value={msUi} min={-100} max={400} step={4} unit="ms" format={(v) => (avg ? ((avg.meta.tmin + sampleAt(avg, v) / avg.meta.sfreq) * 1000).toFixed(1) : String(v))} onChange={setMs} />
      </div>
      {error ? (
        <p className="demo-readout">Could not load the data: {error}</p>
      ) : (
        <BrainView
          mesh={values ? mesh : null}
          values={values}
          colormap="sequential"
          limits={[0, lim]}
          threshold={0.4 * lim}
          views={['posterior', 'ventral', 'lateral-left', 'lateral-right']}
          columns={2}
          markers={markers}
          colorbar={{ label: METHOD_UNIT[method] === 'nA·m' ? `|${method}|, nA·m` : `|${method}|`, format: (v) => fmtSig(v, 2) }}
          ariaLabel="Source estimate of the N170 grand average on the template cortex"
        />
      )}
      <p className="demo-note" style={{ marginTop: '0.3rem' }}>
        <span style={{ color: 'var(--fig-pos)' }}>●</span> peak at this time (faded where the cortex hides it). Colour scale: the largest value from 0 to 400 ms; shown above 40% of it.
      </p>
      {avg && data && mesh && est && lf && (
        <>
          <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
            <div>
              <div className="demo-panel-title">{CONTRAST_LABEL[contrast]}, grand average, average reference</div>
              <LinePlot
                x={tAxis}
                width={400}
                height={230}
                xDomain={[-100, 400]}
                xLabel="Time from the stimulus (ms)"
                yLabel="µV"
                vlines={[{ x: tMs, color: 'var(--text-muted)' }]}
                series={[
                  { y: Array.from(data[ch('PO8')]), color: 'var(--accent)', label: 'PO8' },
                  { y: Array.from(data[ch('PO7')]), color: 'var(--c-pitfall)', label: 'PO7' },
                ]}
              />
              <p className="demo-note">Blue: PO8. Red: PO7. The vertical line is the time shown on the cortex and the scalp.</p>
            </div>
            <div>
              <div className="demo-panel-title">Scalp map at {tMs.toFixed(1)} ms</div>
              <ScalpMap mesh={mesh} channels={lf.channels} values={column(data, t)} unit="µV" highlight={['PO7', 'PO8']} />
            </div>
          </div>
          <div className="demo-readout">
            <span>
              {tMs.toFixed(1)} ms, peak: <b>{vertexPlace(mesh, peak)}</b> ({fmtSig(est[peak])})
            </span>
            <span>
              most of the strongest 3%: <b>{regions.map((r) => `${r.name} (${r.n})`).join(', ')}</b>
            </span>
          </div>
        </>
      )}
      {code}
    </div>
  );
}
