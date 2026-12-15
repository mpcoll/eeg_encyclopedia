/**
 * Mean vs median Welch with a few short artefacts in 60 s of simulated EEG whose PSD is known:
 * the mean is pulled up wherever the artefacts have power; the median ignores the few affected segments.
 */
import { useEffect, useMemo, useState } from 'react';
import { lfilter } from '../../../lib/dsp/arProcess';
import { gaussian, rng } from '../../../lib/dsp/random';
import { welch } from '../../../lib/dsp/spectrum';
import { interpDb } from '../../../lib/dsp/estimatorMC';
import { Checkbox, LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { CS_SFREQ, csRealizations, csTruth } from './csSignal';
import { artifactCode } from './code/compareSpectral';

type Kind = 'muscle' | 'movement';
const SECONDS = 60;
const SEG = 256; // 2 s
const HOP = 128; // 50% overlap
/** scipy.signal.butter(4, 20, "highpass", fs=128) */
const HP20 = {
  b: [0.2595466561, -1.0381866244, 1.5572799366, -1.0381866244, 0.2595466561],
  a: [1, -1.4713390748, 1.1780454126, -0.4355487104, 0.0678132999],
};
/**
 * Canonical bands with the COBIDAS MEEG report's edges (lower edge included, upper excluded, except
 * beta, which includes 30 Hz, and gamma, which starts above 30 Hz). Delta starts at 1 Hz and gamma
 * stops at 60 Hz here, below the 64 Hz Nyquist frequency of the simulation.
 */
const BANDS: [string, (f: number) => boolean][] = [
  ['delta 1 to <4 Hz', (f) => f >= 1 && f < 4],
  ['alpha 8 to <13 Hz', (f) => f >= 8 && f < 13],
  ['beta 13–30 Hz', (f) => f >= 13 && f <= 30],
  ['gamma >30–60 Hz', (f) => f > 30 && f <= 60],
];
const GRID = Array.from({ length: 64 * 4 + 1 }, (_, i) => i / 4);
const truth = csTruth(false);
const mask = (y: number[]) => y.map((v, i) => (GRID[i] < 0.5 ? NaN : v));
const truthDb = mask(GRID.map((f) => 10 * Math.log10(truth(f))));

export default function CSArtifact() {
  const [ready, setReady] = useState(false);
  const [kind, setKind] = useState<Kind>('muscle');
  const [count, setCount] = useState(2);
  const [ampMuscle, setAmpMuscle] = useState(10);
  const [ampMove, setAmpMove] = useState(100);
  const [duration, setDuration] = useState(1);
  const [showClean, setShowClean] = useState(true);
  const [seed, setSeed] = useState(1);
  useEffect(() => setReady(true), []);
  const amplitude = kind === 'muscle' ? ampMuscle : ampMove;

  const clean = useMemo(() => (ready ? csRealizations(false, SECONDS, 1, 77 + seed)[0] : null), [ready, seed]);

  const res = useMemo(() => {
    if (!clean) return null;
    const x = Float64Array.from(clean);
    const nb = Math.round(duration * CS_SFREQ);
    const randn = gaussian(rng(500 + seed));
    const onsets = Array.from({ length: count }, (_, i) => 5 + ((i + 1) * 50) / (count + 1));
    const spans: { x0: number; x1: number }[] = [];
    for (const on of onsets) {
      let burst: Float64Array;
      if (kind === 'muscle') {
        burst = lfilter(HP20.b, HP20.a, Array.from({ length: nb }, randn));
        let ss = 0;
        for (const v of burst) ss += v * v;
        const k = amplitude / Math.sqrt(ss / nb);
        for (let i = 0; i < nb; i++) burst[i] *= k * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (nb - 1)));
      } else {
        burst = Float64Array.from({ length: nb }, (_, i) => amplitude * Math.sin((Math.PI * i) / nb));
      }
      const i0 = Math.round(on * CS_SFREQ);
      for (let i = 0; i < nb; i++) x[i0 + i] += burst[i];
      spans.push({ x0: i0, x1: i0 + nb });
    }
    // Segments touched by an artefact
    let nSeg = 0;
    let hit = 0;
    for (let s = 0; s + SEG <= x.length; s += HOP) {
      nSeg++;
      if (spans.some((sp) => sp.x0 < s + SEG && sp.x1 > s)) hit++;
    }
    const opts = { nFft: SEG, nPerSeg: SEG, nOverlap: SEG - HOP, window: 'hann' as const };
    const mean = welch(x, CS_SFREQ, { ...opts, average: 'mean' });
    const median = welch(x, CS_SFREQ, { ...opts, average: 'median' });
    const ref = welch(clean, CS_SFREQ, { ...opts, average: 'mean' });
    const truthF = mean.freqs.map(truth);
    const err = (p: Float64Array) =>
      BANDS.map(([, inBand]) => {
        let sp = 0;
        let st = 0;
        mean.freqs.forEach((f, b) => inBand(f) && ((sp += p[b]), (st += truthF[b])));
        return 10 * Math.log10(sp / st);
      });
    const step = 2; // plot the signal at 64 Hz
    return {
      t: Array.from({ length: x.length / step }, (_, i) => (i * step) / CS_SFREQ),
      x: Array.from({ length: x.length / step }, (_, i) => x[i * step]),
      mean: mask(interpDb(mean.freqs, mean.psd, GRID)),
      median: mask(interpDb(median.freqs, median.psd, GRID)),
      ref: mask(interpDb(ref.freqs, ref.psd, GRID)),
      errMean: err(mean.psd),
      errMedian: err(median.psd),
      errRef: err(ref.psd),
      nSeg,
      hit,
    };
  }, [clean, kind, count, amplitude, duration, seed]);

  const sgn = (v: number) => (Math.abs(v) < 0.05 ? '0.0' : `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(1)}`);
  return (
    <div>
      <div className="demo-controls">
        <Segmented<Kind>
          label="Artefact"
          value={kind}
          onChange={setKind}
          options={[
            { value: 'muscle', label: 'Muscle' },
            { value: 'movement', label: 'Movement' },
          ]}
        />
        <Slider label="Number of artefacts" value={count} min={0} max={6} step={1} onChange={setCount} />
        {kind === 'muscle' ? (
          <Slider label="Amplitude (RMS)" value={ampMuscle} min={2} max={40} step={1} unit="µV" onChange={setAmpMuscle} />
        ) : (
          <Slider label="Amplitude (peak)" value={ampMove} min={10} max={300} step={10} unit="µV" onChange={setAmpMove} />
        )}
        <Slider label="Duration of each" value={duration} min={0.25} max={3} step={0.25} unit="s" onChange={setDuration} />
      </div>
      {res ? (
        <>
          <LinePlot x={res.t} height={120} xLabel="Time (s)" yLabel="µV" series={[{ y: res.x, color: 'var(--text-muted)' }]} />
          <LinePlot
            x={GRID}
            height={260}
            xDomain={[0, 64]}
            yDomain={[-35, 15]}
            xLabel="Frequency (Hz)"
            yLabel="dB re 1 µV²/Hz"
            series={[
              { y: truthDb, color: 'var(--text)', dashed: true },
              ...(showClean ? [{ y: res.ref, color: 'var(--border)' }] : []),
              { y: res.mean, color: 'var(--c-pitfall)' },
              { y: res.median, color: 'var(--accent)' },
            ]}
          />
          <p className="demo-note">
            Dashed: true PSD. <span style={{ color: 'var(--c-pitfall)' }}>Red: Welch, mean</span>. <span style={{ color: 'var(--accent)' }}>Blue: Welch, median</span>.
            {showClean ? ' Grey: mean Welch of the same data without artefacts.' : ''} Welch with 2 s Hann segments and 50% overlap.
          </p>
          <div className="demo-readout">
            <span>
              segments containing an artefact <b>{res.hit}</b> of {res.nSeg}
            </span>
          </div>
          <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
            <table className="demo-table">
              <thead>
                <tr>
                  <th>Error vs true PSD</th>
                  {BANDS.map(([name]) => (
                    <th key={name}>{name}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Mean</td>
                  {res.errMean.map((v, i) => <td key={i}>{sgn(v)} dB</td>)}
                </tr>
                <tr>
                  <td>Median</td>
                  {res.errMedian.map((v, i) => <td key={i}>{sgn(v)} dB</td>)}
                </tr>
                <tr>
                  <td className="demo-note">Mean, without artefacts</td>
                  {res.errRef.map((v, i) => <td key={i} className="demo-note">{sgn(v)} dB</td>)}
                </tr>
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p className="demo-note">Computing…</p>
      )}
      <div className="demo-controls">
        <Checkbox label="Show the clean data's spectrum" checked={showClean} onChange={setShowClean} />
        <div>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New realization</button>
        </div>
      </div>
      <CodeBlock code={artifactCode({ kind, amplitude, duration, count })} note="The random numbers differ from the demo's, so the errors differ in detail." />
    </div>
  );
}
