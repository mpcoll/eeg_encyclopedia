/**
 * Removing line noise: a notch filter, a low-pass filter or spectrum interpolation, applied to
 * simulated EEG with mains interference and one sharp transient. Shows the spectrum and the
 * error around the transient.
 */
import { useEffect, useMemo, useState } from 'react';
import { fft, ifft } from '../../../lib/dsp/fft';
import { firFilter, mneFir, mneNotch } from '../../../lib/dsp/filterDesign';
import { rng, gaussian } from '../../../lib/dsp/random';
import { colouredNoise } from '../../../lib/dsp/simulate';
import { welch } from '../../../lib/dsp/spectrum';
import { LinePlot, Segmented, Slider, Checkbox, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { lineNoiseCode } from './code/filtering';

const SF = 256;
const N = 4096; // 16 s
const DUR = N / SF;
const TT = DUR / 2; // transient time (s)

type Method = 'none' | 'notch' | 'lowpass' | 'interp';

function cleanEeg(): Float64Array {
  const randn = gaussian(rng(11));
  const x = colouredNoise(N, 1, randn);
  for (let i = 0; i < N; i++) {
    const t = i / SF;
    x[i] = 6 * x[i] + 4 * Math.sin(2 * Math.PI * 10 * t);
    if (t >= TT && t < TT + 0.02) x[i] += 60;
  }
  return x;
}

/** Spectrum interpolation (after Leske & Dalal, 2019), on the whole signal. */
function spectrumInterp(x: Float64Array, freqs: number[]): Float64Array {
  const re = Float64Array.from(x);
  const im = new Float64Array(N);
  fft(re, im);
  const df = SF / N;
  for (const f0 of freqs) {
    let s = 0;
    let c = 0;
    for (let k = 0; k <= N / 2; k++) {
      const d = Math.abs(k * df - f0);
      if (d > 1 && d <= 2) {
        s += Math.hypot(re[k], im[k]);
        c++;
      }
    }
    const a = s / c;
    for (let k = 0; k <= N / 2; k++) {
      if (Math.abs(k * df - f0) <= 1) {
        const ph = Math.atan2(im[k], re[k]);
        re[k] = a * Math.cos(ph);
        im[k] = a * Math.sin(ph);
        if (k > 0 && k < N / 2) {
          re[N - k] = re[k];
          im[N - k] = -im[k];
        }
      }
    }
  }
  ifft(re, im);
  return re;
}

export default function FLLineNoise() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [line, setLine] = useState<'50' | '60'>('60');
  const [method, setMethod] = useState<Method>('notch');
  const [amp, setAmp] = useState(20);
  const [harmonic, setHarmonic] = useState(true);
  const lf = Number(line);

  const clean = useMemo(() => (ready ? cleanEeg() : null), [ready]);
  const res = useMemo(() => {
    if (!clean) return null;
    const x = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const t = i / SF;
      x[i] = clean[i] + amp * Math.sin(2 * Math.PI * lf * t) + (harmonic ? (amp / 2) * Math.sin(2 * Math.PI * 2 * lf * t) : 0);
    }
    const freqs = harmonic ? [lf, 2 * lf] : [lf];
    let y: Float64Array;
    let note = '';
    if (method === 'notch') {
      const d = mneNotch(SF, freqs);
      y = firFilter(d.h, x, 'zero');
      note = `FIR band-stop, ${d.n} samples (${fmt(d.n / SF, 3)} s)`;
    } else if (method === 'lowpass') {
      const d = mneFir({ sfreq: SF, lFreq: null, hFreq: 40 });
      y = firFilter(d.h, x, 'zero');
      note = `FIR low-pass at 40 Hz, ${d.n} samples (${fmt(d.n / SF, 3)} s)`;
    } else if (method === 'interp') {
      y = spectrumInterp(x, freqs);
      note = 'amplitude at ±1 Hz replaced by the mean of the bins 1–2 Hz away';
    } else y = x;
    const opts = { nFft: 2 * SF, nPerSeg: 2 * SF, window: 'hann' as const };
    const pc = welch(clean, SF, opts);
    const py = welch(y, SF, opts);
    const fr = Array.from(pc.freqs);
    const at = (f: number) => fr.findIndex((v) => Math.abs(v - f) < 1e-9);
    const lineDb = 10 * Math.log10(py.psd[at(lf)] / pc.psd[at(lf)]);
    // power of the clean EEG above 45 Hz that survives (gamma range up to just below the line)
    let hiC = 0;
    let hiY = 0;
    for (let k = 0; k < fr.length; k++)
      if (fr[k] >= 30 && fr[k] <= 45) {
        hiC += pc.psd[k];
        hiY += py.psd[k];
      }
    // error around the transient, excluding the transient itself
    let e2 = 0;
    let ne = 0;
    let f2 = 0;
    let nf = 0;
    for (let i = 0; i < N; i++) {
      const d = Math.abs(i / SF - TT - 0.01);
      const e = y[i] - clean[i];
      if (d > 0.05 && d < 1) {
        e2 += e * e;
        ne++;
      }
      if (i / SF > 2 && i / SF < 6) {
        f2 += e * e;
        nf++;
      }
    }
    const w0 = Math.round((TT - 0.4) * SF);
    const w1 = Math.round((TT + 0.4) * SF);
    const tz = Array.from({ length: w1 - w0 }, (_, j) => ((w0 + j) / SF - TT) * 1000);
    return {
      fr,
      dbC: Array.from(pc.psd, (v) => 10 * Math.log10(v)),
      dbY: Array.from(py.psd, (v) => 10 * Math.log10(v)),
      lineDb,
      bandPct: (100 * hiY) / hiC,
      errNear: Math.sqrt(e2 / ne),
      errFar: Math.sqrt(f2 / nf),
      tz,
      zc: Array.from(clean.slice(w0, w1)),
      zy: Array.from(y.slice(w0, w1)),
      note,
    };
  }, [clean, amp, harmonic, lf, method]);

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Correction"
        value={method}
        onChange={setMethod}
        options={[
          { value: 'none', label: 'None' },
          { value: 'notch', label: 'Notch' },
          { value: 'lowpass', label: 'Low-pass 40 Hz' },
          { value: 'interp', label: 'Spectrum interpolation' },
        ]}
      />
      <Segmented
        label="Mains"
        value={line}
        onChange={setLine}
        options={[
          { value: '50', label: '50 Hz' },
          { value: '60', label: '60 Hz' },
        ]}
      />
      <Slider label="Line-noise amplitude" value={amp} min={0} max={50} step={5} unit="µV" onChange={setAmp} />
      <Checkbox label="Second harmonic (half amplitude)" checked={harmonic} onChange={setHarmonic} />
    </div>
  );
  const code = <CodeBlock code={lineNoiseCode({ line: lf, method, harmonic, amp }, SF, DUR)} note="The same simulation with NumPy’s random generator: the noise differs from the demo’s, so the numbers differ slightly." />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Spectrum (Welch, 2 s Hann)</div>
          <LinePlot
            x={res.fr}
            xDomain={[0, SF / 2]}
            yDomain={[-30, 30]}
            width={400}
            height={240}
            xLabel="Frequency (Hz)"
            yLabel="dB re 1 µV²/Hz"
            series={[
              { y: res.dbC, color: 'var(--text-muted)', dashed: true },
              { y: res.dbY, color: 'var(--accent)' },
            ]}
          />
        </div>
        <div>
          <div className="demo-panel-title">Around a 20 ms transient</div>
          <LinePlot
            x={res.tz}
            xDomain={[-400, 400]}
            yDomain={[-40, 70]}
            width={400}
            height={240}
            xLabel="Time from the transient (ms)"
            yLabel="µV"
            series={[
              { y: res.zc, color: 'var(--text-muted)', dashed: true },
              { y: res.zy, color: 'var(--accent)' },
            ]}
          />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>EEG without line noise</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>after correction</span>
      </div>
      <div className="demo-readout">
        <span>
          at {line} Hz: <b>{res.lineDb >= 0 ? '+' : ''}{fmt(res.lineDb, 2)}</b> dB re clean EEG
        </span>
        <span>
          error near the transient (50–1000 ms away): <b>{fmt(res.errNear, 2)}</b> µV RMS
        </span>
        <span>
          error elsewhere: <b>{fmt(res.errFar, 2)}</b> µV RMS
        </span>
        <span>
          30–45 Hz power kept: <b>{fmt(res.bandPct, 2)}</b>%
        </span>
        {res.note && <span>{res.note}</span>}
      </div>
      {code}
    </div>
  );
}
