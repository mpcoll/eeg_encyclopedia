/**
 * Simulated frontal asymmetry: two lateral alpha sources with a known asymmetry, a midline alpha
 * source that reaches F3, F4 and Cz, and an optional noisy F4 electrode. The score is computed on
 * reference-free signals and after re-referencing to Cz, to show how the reference and a single
 * bad channel change it.
 */
import { useEffect, useMemo, useState } from 'react';
import { welch } from '../../../lib/dsp/spectrum';
import { bandNoise, colouredNoise } from '../../../lib/dsp/simulate';
import { gaussian, rng } from '../../../lib/dsp/random';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { asymmetryReferenceCode } from './code/asymmetry';

const SFREQ = 160;
const N = 60 * SFREQ;
const BAND: [number, number] = [8, 13]; // COBIDAS MEEG alpha band: 8 to < 13 Hz

/** Mean PSD over a band that includes its lower edge and excludes its upper one (COBIDAS MEEG: alpha = 8 to < 13 Hz). */
function bandMeanHalfOpen(freqs: ArrayLike<number>, psd: ArrayLike<number>, band: [number, number]): number {
  let s = 0;
  let c = 0;
  for (let i = 0; i < freqs.length; i++) if (freqs[i] >= band[0] && freqs[i] < band[1]) (s += psd[i]), c++;
  return c ? s / c : NaN;
}

const BG = 0.6; // background (non-alpha) pink noise at every electrode, relative to the lateral alpha
const CS = Array.from({ length: 21 }, (_, i) => i * 0.1); // midline alpha amplitudes for the curve

type View = 'free' | 'Cz';

function psd(x: Float64Array) {
  const n = 2 * SFREQ;
  return welch(x, SFREQ, { nFft: n, nPerSeg: n, nOverlap: n / 2, window: 'hamming', fmin: 1, fmax: 30 });
}
const alpha = (x: Float64Array) => {
  const p = psd(x);
  return bandMeanHalfOpen(p.freqs, p.psd, BAND);
};

export default function ASReferenceDemo() {
  const [ready, setReady] = useState(false);
  const [trueA, setTrueA] = useState(0.2);
  const [mid, setMid] = useState(1);
  const [offset, setOffset] = useState(0.1);
  const [noise, setNoise] = useState(0);
  const [view, setView] = useState<View>('Cz');
  useEffect(() => setReady(true), []);

  // Fixed source time courses (seeded): lateral alpha, midline alpha, background noise, F4 contact noise.
  const src = useMemo(() => {
    if (!ready) return null;
    const randn = gaussian(rng(20261209));
    // A peaked alpha rhythm: nested bands of noise (strongest at 9–11 Hz), scaled to unit SD.
    const alphaSource = () => {
      const parts = [bandNoise(N, SFREQ, 9, 11, randn), bandNoise(N, SFREQ, 8, 12, randn), bandNoise(N, SFREQ, 7, 13, randn)];
      const x = Float64Array.from(parts[0], (v, i) => v + 0.6 * parts[1][i] + 0.35 * parts[2][i]);
      const sd = Math.sqrt(x.reduce((a, v) => a + v * v, 0) / N);
      return x.map((v) => v / sd);
    };
    return {
      right: alphaSource(),
      left: alphaSource(),
      mid: alphaSource(),
      bg: ['F3', 'F4', 'Cz'].map(() => colouredNoise(N, 1, randn)),
      bad: colouredNoise(N, 1, randn),
    };
  }, [ready]);

  const res = useMemo(() => {
    if (!src) return null;
    const aR = Math.exp(trueA / 4);
    const aL = Math.exp(-trueA / 4);
    const w4 = 0.4 + offset; // projection of the midline source onto F4 and F3 (Cz gets 1)
    const w3 = 0.4 - offset;
    const signals = (c: number) => {
      const F4 = new Float64Array(N);
      const F3 = new Float64Array(N);
      const Cz = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        F4[i] = aR * src.right[i] + w4 * c * src.mid[i] + BG * src.bg[1][i] + noise * src.bad[i];
        F3[i] = aL * src.left[i] + w3 * c * src.mid[i] + BG * src.bg[0][i];
        Cz[i] = c * src.mid[i] + BG * src.bg[2][i];
      }
      return { F4, F3, Cz };
    };
    const reref = (x: Float64Array, cz: Float64Array) => Float64Array.from(x, (v, i) => v - cz[i]);
    const score = (r: Float64Array, l: Float64Array) => Math.log(alpha(r)) - Math.log(alpha(l));
    const curveFree: number[] = [];
    const curveCz: number[] = [];
    for (const c of CS) {
      const s = signals(c);
      curveFree.push(score(s.F4, s.F3));
      curveCz.push(score(reref(s.F4, s.Cz), reref(s.F3, s.Cz)));
    }
    const s = signals(mid);
    const free = score(s.F4, s.F3);
    const cz = score(reref(s.F4, s.Cz), reref(s.F3, s.Cz));
    const [r4, r3] = view === 'free' ? [s.F4, s.F3] : [reref(s.F4, s.Cz), reref(s.F3, s.Cz)];
    const p4 = psd(r4);
    const p3 = psd(r3);
    return {
      curveFree,
      curveCz,
      free,
      cz,
      freqs: Array.from(p4.freqs),
      db4: Array.from(p4.psd, (v) => 10 * Math.log10(v)),
      db3: Array.from(p3.psd, (v) => 10 * Math.log10(v)),
    };
  }, [src, trueA, mid, offset, noise, view]);

  const controls = (
    <div className="demo-controls">
      <Slider label="True asymmetry of the lateral sources" value={trueA} min={-0.6} max={0.6} step={0.05} format={(v) => v.toFixed(2)} onChange={setTrueA} />
      <Slider label="Midline alpha amplitude (at Cz)" value={mid} min={0} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={setMid} />
      <Slider label="Midline source shifted toward F4" value={offset} min={-0.3} max={0.3} step={0.05} format={(v) => v.toFixed(2)} onChange={setOffset} />
      <Slider label="Contact noise at F4 (broadband)" value={noise} min={0} max={3} step={0.25} format={(v) => v.toFixed(2)} onChange={setNoise} />
      <Segmented<View> label="Spectra shown" value={view} onChange={setView} options={[{ value: 'free', label: 'Reference-free' }, { value: 'Cz', label: 'Cz reference' }]} />
    </div>
  );
  const code = <CodeBlock code={asymmetryReferenceCode({ useCz: view === 'Cz' })} />;
  if (!res) return <div>{controls}<p className="demo-readout">Simulating…</p>{code}</div>;

  const all = [...res.curveFree, ...res.curveCz, trueA];
  const lo = Math.min(-0.3, Math.floor(Math.min(...all) * 10) / 10);
  const hi = Math.max(0.3, Math.ceil(Math.max(...all) * 10) / 10);
  const A = 'var(--accent)';
  const B = 'var(--c-pitfall)';
  const T = 'var(--text-muted)';
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Score as the midline alpha grows</div>
          <LinePlot
            x={CS}
            width={400}
            height={260}
            yDomain={[lo, hi]}
            xLabel="midline alpha amplitude"
            yLabel="ln(F4) − ln(F3)"
            series={[
              { y: CS.map(() => trueA), color: T, dashed: true },
              { y: res.curveFree, color: A },
              { y: res.curveCz, color: B },
            ]}
            vlines={[{ x: mid }]}
            dots={[{ x: mid, y: res.free, color: A }, { x: mid, y: res.cz, color: B }]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: T }}>true (lateral sources)</span>
            <span style={{ ['--sw' as string]: A }}>reference-free</span>
            <span style={{ ['--sw' as string]: B }}>Cz reference</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Spectra, {view === 'free' ? 'reference-free' : 'Cz reference'}</div>
          <LinePlot
            x={res.freqs}
            width={400}
            height={260}
            xLabel="frequency (Hz)"
            yLabel="power (dB)"
            spans={[{ x0: BAND[0], x1: BAND[1], label: 'alpha' }]}
            series={[
              { y: res.db4, color: 'var(--c-choose)' },
              { y: res.db3, color: 'var(--c-decide)' },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>F4</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>F3</span>
          </div>
        </div>
      </div>
      <div className="demo-readout">
        <span>true asymmetry <b>{trueA.toFixed(2)}</b></span>
        <span>reference-free <b>{res.free.toFixed(2)}</b></span>
        <span>Cz reference <b>{res.cz.toFixed(2)}</b></span>
        {Math.sign(res.cz) !== Math.sign(res.free) && Math.abs(trueA) > 0 && <span>the two references disagree on the sign</span>}
      </div>
      {code}
    </div>
  );
}
