/**
 * Why several tapers: the spectrum of one short segment estimated with a single Hann taper
 * and with multitapers, against the true (expected) spectrum. Resample to see the variance.
 */
import { useMemo, useState } from 'react';
import { dpss } from '../../../lib/dsp/dpss';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise } from '../../../lib/dsp/simulate';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { multitaperVarianceCode } from './code/spectral';

const SFREQ = 250;
const M = 125; // 500 ms
const FREQS = Array.from({ length: 50 }, (_, i) => 20 + i * 1.5); // 20–93.5 Hz
const N_REF = 400;

function segment(seed: number): Float64Array {
  const randn = gaussian(rng(seed));
  const bg = colouredNoise(M, 1, randn);
  const g = bandNoise(M, SFREQ, 55, 75, randn);
  return Float64Array.from(bg, (v, i) => v + 0.35 * g[i]);
}

const COS = FREQS.map((f) => Float64Array.from({ length: M }, (_, n) => Math.cos((2 * Math.PI * f * n) / SFREQ)));
const SIN = FREQS.map((f) => Float64Array.from({ length: M }, (_, n) => -Math.sin((2 * Math.PI * f * n) / SFREQ)));

/** Power at FREQS for one segment, averaged over tapers. */
function spectrum(x: Float64Array, tapers: Float64Array[]): number[] {
  const tx = tapers.map((w) => w.map((v, n) => v * x[n]));
  return FREQS.map((_, j) => {
    const c = COS[j];
    const sn = SIN[j];
    let s = 0;
    for (const y of tx) {
      let re = 0;
      let im = 0;
      for (let n = 0; n < M; n++) {
        re += y[n] * c[n];
        im += y[n] * sn[n];
      }
      s += re * re + im * im;
    }
    return s / tapers.length;
  });
}

const HANN = (() => {
  const w = Float64Array.from({ length: M }, (_, n) => Math.sin((Math.PI * (n + 0.5)) / M) ** 2);
  const e = Math.sqrt(w.reduce((a, v) => a + v * v, 0));
  return [w.map((v) => v / e)];
})();

const SEGMENTS = Array.from({ length: N_REF }, (_, k) => segment(1000 + k));
let hannCache: number[][] | null = null;

export default function MultitaperVariance() {
  const [tb, setTb] = useState(6);
  const [sample, setSample] = useState(0);

  const res = useMemo(() => {
    const K = Math.max(1, Math.floor(tb - 1));
    const { tapers } = dpss(M, tb / 2, K, false);
    const hannAll = (hannCache ??= SEGMENTS.map((x) => spectrum(x, HANN)));
    const mtAll = SEGMENTS.map((x) => spectrum(x, tapers));
    const mean = (rows: number[][]) => FREQS.map((_, j) => rows.reduce((a, r) => a + r[j], 0) / rows.length);
    const cv = (rows: number[][]) => {
      const m = mean(rows);
      const c = FREQS.map((_, j) => Math.sqrt(rows.reduce((a, r) => a + (r[j] - m[j]) ** 2, 0) / rows.length) / m[j]);
      return c.reduce((a, v) => a + v, 0) / c.length;
    };
    const truth = mean(hannAll);
    const db = (v: number[]) => v.map((p) => 10 * Math.log10(p));
    return {
      truth: db(truth),
      hann: db(hannAll[sample]),
      mt: db(mtAll[sample]),
      cvHann: cv(hannAll),
      cvMt: cv(mtAll),
      K,
      W: tb / (2 * (M / SFREQ)),
    };
  }, [tb, sample]);

  return (
    <div>
      <LinePlot
        x={FREQS}
        series={[
          { y: res.truth, color: 'var(--text)', dashed: true },
          { y: res.hann, color: 'var(--c-pitfall)' },
          { y: res.mt, color: 'var(--c-choose)' },
        ]}
        spans={[{ x0: 55, x1: 75, color: 'var(--c-classic)' }]}
        xLabel="Frequency (Hz)"
        yLabel="Power (dB)"
        yDomain={[Math.min(...res.truth) - 12, Math.max(...res.truth) + 8]}
        height={250}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>expected spectrum (average of {N_REF} segments)</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>one Hann taper</span>
        <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>multitaper ({res.K} tapers, ±{fmt(res.W, 0)} Hz)</span>
      </div>
      <div className="demo-controls">
        <Slider label="Time-bandwidth product" min={2} max={10} step={1} value={tb} onChange={setTb} />
        <div>
          <div className="demo-sub">Segment</div>
          <button type="button" className="demo-button" onClick={() => setSample((s) => (s + 1) % N_REF)}>New 500 ms segment</button>
        </div>
      </div>
      <div className="demo-readout">
        <span>coefficient of variation, one taper <b>{fmt(res.cvHann, 2)}</b></span>
        <span>multitaper <b>{fmt(res.cvMt, 2)}</b></span>
        <span>1/√K <b>{fmt(1 / Math.sqrt(res.K), 2)}</b></span>
      </div>
      <CodeBlock code={multitaperVarianceCode(tb)} note="The demo repeats this on 400 simulated segments to measure the variance; the New segment button changes only the data." />
    </div>
  );
}
