/**
 * What can you claim? One simulated source (click the cortex), localized with two montages at the
 * same signal-to-noise ratio per electrode: where does each estimate peak, and which atlas labels
 * does the area above half its maximum cover?
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView, { type BrainMarker, type ViewName } from '../../source/BrainView';
import type { Leadfield, MontageName, SourceMesh } from '../../../lib/data/sourceModel';
import { gaussian, rng } from '../../../lib/dsp/random';
import { labelsCovered, labelTitle, lobeOfVertex } from '../../../lib/dsp/lowDensity';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { LD_LABELS, LD_MONTAGES, loadLd, montageOperator } from './ldShared';
import { claimsCode } from './code/lowDensity';

const START = 531; // left superior temporal gyrus, near T7

function useEstimate(base: { mesh: SourceMesh; lf: Leadfield } | null, montage: MontageName, j: number, snr: number, seed: number) {
  return useMemo(() => {
    if (!base) return null;
    const { lf, inv } = montageOperator(base.lf, montage, 'sLORETA');
    const n = lf.nChan;
    const x = new Float64Array(n);
    let ss = 0;
    for (let c = 0; c < n; c++) {
      x[c] = 10 * lf.G[c * lf.nSrc + j];
      ss += x[c] * x[c];
    }
    const g = gaussian(rng(seed));
    const e = Float64Array.from({ length: n }, () => g());
    const mean = e.reduce((a, b) => a + b, 0) / n;
    const sigma = Math.sqrt(ss / n) / snr;
    for (let c = 0; c < n; c++) x[c] += sigma * (e[c] - mean);
    const est = inv.apply(x);
    let p = 0;
    for (let i = 0; i < est.length; i++) if (Math.abs(est[i]) > Math.abs(est[p])) p = i;
    const m = Math.abs(est[p]);
    const abs = Float32Array.from(est, (v) => Math.abs(v) / m);
    const pos = base.mesh.pos;
    const err = Math.hypot(pos[3 * p] - pos[3 * j], pos[3 * p + 1] - pos[3 * j + 1], pos[3 * p + 2] - pos[3 * j + 2]);
    return { abs, p, err, covered: labelsCovered(base.mesh, est, 0.5) };
  }, [base, montage, j, snr, seed]);
}

function where(mesh: SourceMesh, v: number) {
  const l = mesh.label[v];
  const lobe = lobeOfVertex(mesh, v);
  return `${mesh.hemi[v] ? 'right' : 'left'} ${l < 0 ? 'medial wall' : labelTitle(mesh.labelNames[l])}${lobe ? ` (${lobe})` : ''}`;
}

function Panel(props: { mesh: SourceMesh | null; montage: MontageName; setMontage: (m: MontageName) => void; j: number; onPick: (v: number) => void; est: ReturnType<typeof useEstimate>; view: ViewName }) {
  const { mesh, est, j } = props;
  const markers = useMemo<BrainMarker[]>(() => {
    const out: BrainMarker[] = [{ vertex: j, color: 'var(--fig-ink)', label: 'true' }];
    if (est && est.p !== j) out.push({ vertex: est.p, color: 'var(--fig-pos)', label: 'peak' });
    return out;
  }, [j, est]);
  const views = useMemo(() => [props.view], [props.view]);
  return (
    <div>
      <Segmented<MontageName> label="Electrodes" value={props.montage} onChange={props.setMontage} options={LD_MONTAGES.map((m) => ({ value: m, label: LD_LABELS[m].split(' ')[0] }))} />
      <BrainView mesh={mesh} values={est?.abs} colormap="sequential" limits={[0, 1]} threshold={0.5} views={views} viewAspect={1.25} markers={markers} onPick={props.onPick} colorbar={false} ariaLabel={`sLORETA estimate with ${LD_LABELS[props.montage]} electrodes`} />
      {mesh && est && (
        <div className="demo-readout" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: '0.2rem' }}>
          <span>
            peak <b>{(est.err * 1e3).toFixed(1)}</b> mm from the source, in the {where(mesh, est.p)}
          </span>
          <span>
            above half maximum:{' '}
            {est.covered
              .slice(0, 4)
              .map((c) => `${c.hemi} ${c.name === 'medial wall' ? c.name : labelTitle(c.name)} ${Math.round(c.share * 100)}%`)
              .join(', ')}
            {est.covered.length > 4 ? `, and ${est.covered.length - 4} more` : ''}
          </span>
        </div>
      )}
    </div>
  );
}

export default function LDClaims() {
  const [base, setBase] = useState<{ mesh: SourceMesh; lf: Leadfield } | null>(null);
  const [a, setA] = useState<MontageName>('19');
  const [b, setB] = useState<MontageName>('all');
  const [j, setJ] = useState(START);
  const [snr, setSnr] = useState(3);
  const [seed, setSeed] = useState(1);
  useEffect(() => {
    loadLd().then(setBase);
  }, []);
  const estA = useEstimate(base, a, j, snr, seed);
  const estB = useEstimate(base, b, j, snr, seed);
  const mesh = base?.mesh ?? null;
  const view: ViewName = mesh && mesh.hemi[j] ? 'lateral-right' : 'lateral-left';
  return (
    <div>
      <div className="demo-controls">
        <Slider label="Signal-to-noise ratio (per electrode, RMS)" value={snr} min={1} max={20} step={1} onChange={setSnr} />
        <button type="button" className="demo-button" style={{ alignSelf: 'end' }} onClick={() => setSeed((s) => s + 1)}>
          New noise
        </button>
      </div>
      {mesh && (
        <p className="demo-note">
          True source (marked ‘true’): <b>{where(mesh, j)}</b>. Click either brain to move it; drag to rotate.
        </p>
      )}
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <Panel mesh={mesh} montage={a} setMontage={setA} j={j} onPick={setJ} est={estA} view={view} />
        <Panel mesh={mesh} montage={b} setMontage={setB} j={j} onPick={setJ} est={estB} view={view} />
      </div>
      <CodeBlock title="The same comparison in MNE-Python" code={claimsCode(a, b, j, snr)} note="The noise is drawn with NumPy, so the numbers differ from the browser’s." />
    </div>
  );
}
