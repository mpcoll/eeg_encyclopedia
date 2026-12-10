/**
 * Classic result (Brodbeck et al., 2011): source localization is much better with dense arrays.
 * Simulated on the fsaverage template: 588 single cortical sources, each recorded once with noise,
 * localized with sLORETA from 19, 32, 64 or 86 electrodes; the error is the distance from the true
 * source to the peak of the estimate.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { gaussian, rng } from '../../../lib/dsp/random';
import { loadLeadfieldFixed, loadSourceMesh, pickMontage, type Leadfield, type MontageName, type SourceMesh } from '../../../lib/data/sourceModel';
import { makeMinNorm, type LinearInverse } from '../../../lib/dsp/inverse';
import { densityCode } from './code/whySource';

export const MONTAGES: MontageName[] = ['19', '32', '64', 'all'];
/**
 * Test sources: the ico-3 vertices (an evenly spread subset of the ico-4 source space) that are
 * not on the medial wall, every `step`-th one. Deterministic, so the MNE code can use the same list.
 */
export function testSources(mesh: SourceMesh, step = 2): number[] {
  const out: number[] = [];
  let k = 0;
  for (const v of mesh.ico3) {
    if (mesh.label[v] < 0) continue;
    if (k++ % step === 0) out.push(v);
  }
  return out;
}

/** One noisy single-sample recording of a 10 nA·m source; noise RMS = map RMS / snr. */
export function noisyMap(lf: Leadfield, v: number, snr: number, gauss: () => number): Float64Array {
  const n = lf.nChan;
  const g = Float64Array.from({ length: n }, (_, c) => lf.G[c * lf.nSrc + v] * 10);
  const rms = Math.sqrt(g.reduce((a, x) => a + x * x, 0) / n);
  const z = Float64Array.from({ length: n }, () => gauss());
  const m = z.reduce((a, x) => a + x, 0) / n;
  const zr = Math.sqrt(z.reduce((a, x) => a + (x - m) ** 2, 0) / n);
  return g.map((x, c) => x + ((z[c] - m) / zr) * (rms / snr));
}

export function peakError(mesh: SourceMesh, inv: LinearInverse, d: Float64Array, v: number): { err: number; peak: number; est: Float64Array } {
  const est = inv.apply(d);
  let pk = 0;
  for (let s = 0; s < est.length; s++) if (Math.abs(est[s]) > Math.abs(est[pk])) pk = s;
  const P = mesh.pos;
  return { err: Math.hypot(P[3 * pk] - P[3 * v], P[3 * pk + 1] - P[3 * v + 1], P[3 * pk + 2] - P[3 * v + 2]) * 1000, peak: pk, est };
}

/** Localization errors (mm) of the test sources for one montage. */
export function montageErrors(mesh: SourceMesh, lfAll: Leadfield, montage: MontageName, snr: number, sources: number[]): Float64Array {
  const lf = pickMontage(lfAll, montage, { mesh });
  const n = lf.nChan;
  const noiseCov = new Float64Array(n * n);
  for (let i = 0; i < n; i++) noiseCov[i * n + i] = 1;
  const inv = makeMinNorm({ G: lf.G, nChan: n, nSrc: lf.nSrc }, noiseCov, 'sLORETA', { lambda2: 1 / (snr * snr) });
  const gauss = gaussian(rng(5));
  return Float64Array.from(sources, (v) => peakError(mesh, inv, noisyMap(lf, v, snr, gauss), v).err);
}

const median = (x: Float64Array) => {
  const s = Array.from(x).sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};
const within = (x: Float64Array, mm: number) => (100 * x.filter((v) => v <= mm).length) / x.length;
const NCHAN: Record<string, number> = { '19': 19, '32': 32, '64': 64, all: 86 };

export default function WYClassicDensity() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [lfAll, setLfAll] = useState<Leadfield | null>(null);
  const [snr, setSnr] = useState(3);
  const [errs, setErrs] = useState<Record<string, Float64Array>>({});
  const [show, setShow] = useState<MontageName>('19');
  const [example, setExample] = useState(0);
  useEffect(() => {
    let live = true;
    Promise.all([loadSourceMesh(), loadLeadfieldFixed()]).then(([m, l]) => {
      if (!live) return;
      setMesh(m);
      setLfAll(l);
    });
    return () => {
      live = false;
    };
  }, []);
  const sources = useMemo(() => (mesh ? testSources(mesh) : null), [mesh]);
  // Compute one montage at a time so the page stays responsive.
  useEffect(() => {
    if (!mesh || !lfAll || !sources) return;
    let live = true;
    setErrs({});
    const out: Record<string, Float64Array> = {};
    const step = (i: number) => {
      if (!live || i >= MONTAGES.length) return;
      out[MONTAGES[i]] = montageErrors(mesh, lfAll, MONTAGES[i], snr, sources);
      setErrs({ ...out });
      setTimeout(() => step(i + 1), 0);
    };
    const t = setTimeout(() => step(0), 30);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [mesh, lfAll, sources, snr]);

  const ex = useMemo(() => {
    if (!mesh || !lfAll || !sources) return null;
    const lf = pickMontage(lfAll, show, { mesh });
    const n = lf.nChan;
    const noiseCov = new Float64Array(n * n);
    for (let i = 0; i < n; i++) noiseCov[i * n + i] = 1;
    const inv = makeMinNorm({ G: lf.G, nChan: n, nSrc: lf.nSrc }, noiseCov, 'sLORETA', { lambda2: 1 / (snr * snr) });
    const v = sources[(example * 97 + 40) % sources.length];
    const r = peakError(mesh, inv, noisyMap(lf, v, snr, gaussian(rng(100 + example))), v);
    return { v, ...r, values: Float32Array.from(r.est, Math.abs) };
  }, [mesh, lfAll, sources, show, snr, example]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Signal-to-noise ratio (RMS)" value={snr} min={1} max={20} step={0.5} onChange={setSnr} />
    </div>
  );
  const markers = useMemo(
    () =>
      !ex
        ? []
        : ex.peak === ex.v
          ? [{ vertex: ex.v, color: 'var(--fig-pos)', label: 'source = peak' }]
          : [{ vertex: ex.v, color: 'var(--fig-ink)', label: 'source' }, { vertex: ex.peak, color: 'var(--fig-pos)', label: 'peak' }],
    [ex],
  );
  const code = <CodeBlock code={densityCode(snr)} note="Same test sources as the browser; the noise is drawn by a different random generator, so the percentages differ by a few points." />;
  const done = MONTAGES.filter((m) => errs[m]);
  const x = done.map((m) => NCHAN[m]);
  return (
    <div>
      {controls}
      {done.length < MONTAGES.length && <p className="demo-readout">Localizing {sources?.length ?? ''} test sources… ({done.length}/4 montages)</p>}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <LinePlot
            x={x.length ? x : [19, 86]}
            series={[
              { y: done.map((m) => within(errs[m], 10)), color: 'var(--fig-accent)', label: 'within 1 cm' },
              { y: done.map((m) => within(errs[m], 20)), color: 'var(--fig-neg)', label: 'within 2 cm' },
            ]}
            dots={done.flatMap((m) => [
              { x: NCHAN[m], y: within(errs[m], 10), color: 'var(--fig-accent)' },
              { x: NCHAN[m], y: within(errs[m], 20), color: 'var(--fig-neg)' },
            ])}
            xDomain={[15, 90]}
            yDomain={[0, 100]}
            xLabel="Number of electrodes"
            yLabel="% of sources"
            width={400}
            height={220}
            title="Peak within 1 cm (green) and 2 cm (blue) of the source"
          />
          <div className="demo-readout">
            {done.map((m) => (
              <span key={m}>
                {NCHAN[m]} el.: median <b>{Math.round(median(errs[m]))}</b> mm
              </span>
            ))}
          </div>
        </div>
        <div>
          <Segmented<MontageName> label="Example source, recorded with" value={show} onChange={setShow} options={MONTAGES.map((m) => ({ value: m, label: `${NCHAN[m]}` }))} />
          <BrainView
            mesh={mesh}
            values={ex?.values ?? null}
            colormap="sequential"
            threshold={ex ? 0.4 * Math.max(...ex.values) : 0}
            views={['lateral-left', 'lateral-right']}
            markers={markers}
            colorbar={{ label: '|sLORETA|, shown above 40% of its maximum' }}
            ariaLabel="sLORETA estimate of one example source"
          />
          <div className="demo-readout">
            <span>
              peak <b>{ex ? Math.round(ex.err) : '–'}</b> mm from the source
            </span>
            <button type="button" className="demo-button" onClick={() => setExample((e) => e + 1)}>
              Another source
            </button>
          </div>
        </div>
      </div>
      {code}
    </div>
  );
}
