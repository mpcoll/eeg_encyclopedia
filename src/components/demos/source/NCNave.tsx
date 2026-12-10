/**
 * Checking the whitening on real data: the ERP CORE N170 grand average whitened with the right
 * noise covariance (that of the grand average) or with common mistakes, and what each does to the
 * dSPM values (fsaverage template, 28 electrodes).
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { grandAverageNoiseCov, loadN170NoiseCov, meanSingleTrialCov, type N170NoiseCov } from '../../../lib/data/erpcoreSource';
import { loadLeadfieldFixed, loadSourceMesh, pickMontage, vertexPlace, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import { makeMinNorm } from '../../../lib/dsp/inverse';
import CodeBlock from '../CodeBlock';
import { erpcoreLoader } from '../erp/code/erpcore';
import { LinePlot, Segmented } from '../ui';
import { naveCode } from './code/minimumNorm';
import { CONTRAST_LABEL, column, grandAverageData, sampleAt } from './mnReal';
import { absArgmax } from './mnShared';
import { meanOver, whitenedGfp } from './ncSim';

export type NaveScale = 'correct' | 'S' | 'single' | 'tenth';
export const NAVE_LABEL: Record<NaveScale, string> = {
  correct: 'Grand average (correct)',
  S: 'Forgot ÷ participants',
  single: 'Single-trial covariance',
  tenth: 'Noise underestimated 10×',
};
/** dSPM display: fixed colour scale and threshold, so that the mistakes show. */
const LIM = 40;
const THR = 10;

export function naveCov(nc: N170NoiseCov, contrast: 'faces' | 'diff', scale: NaveScale): Float64Array {
  if (scale === 'single') return meanSingleTrialCov(nc);
  const C = grandAverageNoiseCov(nc, contrast);
  const f = scale === 'S' ? nc.meta.subjects.length : scale === 'tenth' ? 0.1 : 1;
  return C.map((v) => v * f);
}

export default function NCNave() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [lf, setLf] = useState<Leadfield | null>(null);
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [nc, setNc] = useState<N170NoiseCov | null>(null);
  const [error, setError] = useState('');
  const [contrast, setContrast] = useState<'faces' | 'diff'>('diff');
  const [scale, setScale] = useState<NaveScale>('correct');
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
  const C = useMemo(() => (nc ? naveCov(nc, contrast, scale) : null), [nc, contrast, scale]);
  const gfp = useMemo(() => (C && data ? whitenedGfp(C, data) : null), [C, data]);
  const t = avg ? sampleAt(avg, 129) : 0;
  const est = useMemo(() => {
    if (!lf || !C || !data) return null;
    const inv = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, C, 'dSPM', { lambda2: 1 / 9, depth: 0.8 });
    return inv.apply(column(data, t));
  }, [lf, C, data, t]);
  const values = useMemo(() => (est ? Float32Array.from(est, Math.abs) : null), [est]);
  const peak = est ? absArgmax(est) : 0;
  const nAbove = est ? est.reduce((n, v) => n + (Math.abs(v) >= THR ? 1 : 0), 0) : 0;
  const tAxis = useMemo(() => (avg ? Array.from(avg.times, (x) => x * 1000) : []), [avg]);
  const base = gfp && avg ? meanOver(gfp, 0, sampleAt(avg, 0)) : NaN;

  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Data" options={(['diff', 'faces'] as const).map((c) => ({ value: c, label: CONTRAST_LABEL[c] }))} value={contrast} onChange={setContrast} />
        <Segmented label="Noise covariance used" options={(Object.keys(NAVE_LABEL) as NaveScale[]).map((s) => ({ value: s, label: NAVE_LABEL[s] }))} value={scale} onChange={setScale} />
      </div>
      {error && <p className="demo-readout">Could not load the data: {error}</p>}
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Whitened global field power</div>
          {gfp ? (
            <LinePlot
              x={tAxis}
              width={400}
              height={250}
              xDomain={[-100, 400]}
              xLabel="Time from the stimulus (ms)"
              yLabel="whitened GFP"
              series={[
                { y: tAxis.map(() => 1), color: 'var(--text-muted)', dashed: true, label: 'expected for noise' },
                { y: Array.from(gfp), color: 'var(--accent)', label: 'whitened GFP' },
              ]}
              vlines={[{ x: (avg!.meta.tmin + t / avg!.meta.sfreq) * 1000, color: 'var(--text-muted)' }]}
            />
          ) : (
            !error && <p className="demo-readout">Loading…</p>
          )}
          <p className="demo-note">Dashed: 1, the value expected wherever the data are only noise. The vertical line marks 128.9 ms, the time shown on the cortex.</p>
        </div>
        <div>
          <div className="demo-panel-title">dSPM at 128.9 ms, shown above {THR}</div>
          <BrainView
            mesh={values ? mesh : null}
            values={values}
            colormap="sequential"
            limits={[0, LIM]}
            threshold={THR}
            views={['posterior', 'ventral']}
            columns={2}
            colorbar={{ label: '|dSPM|', format: (v) => (v >= LIM ? `≥ ${LIM}` : String(v)) }}
            ariaLabel="dSPM estimate at 128.9 ms with a fixed colour scale and threshold"
          />
        </div>
      </div>
      {gfp && est && mesh && avg && (
        <div className="demo-readout">
          <span>
            whitened GFP: baseline mean <b>{base.toFixed(3)}</b>, at 128.9 ms <b>{gfp[t].toFixed(2)}</b>
          </span>
          <span>
            dSPM peak <b>{est[peak].toFixed(2)}</b> ({vertexPlace(mesh, peak)})
          </span>
          <span>
            sources above {THR}: <b>{nAbove}</b> of {est.length}
          </span>
        </div>
      )}
      {avg && lf && (
        <CodeBlock
          code={naveCode({ subjects: avg.meta.subjects, loader: erpcoreLoader('N170', avg.meta.subjects), channels: lf.channels, contrast, scale })}
          note="Downloads the 37 participants’ epoch files (about 300 MB) and fsaverage the first time; prints the numbers shown above."
        />
      )}
    </div>
  );
}
