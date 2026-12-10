/**
 * Harmonic analysis in the spirit of Dietsch (1932), on modern data: a short stretch of occipital EEG
 * is treated as one period of a periodic signal and written as a Fourier series, a fundamental at 1/T
 * and its harmonics k/T. Real data: resting-state runs of the PhysioNet EEG Motor Movement/Imagery
 * dataset (not Dietsch's recordings).
 */
import { useEffect, useMemo, useState } from 'react';
import { ampPhase } from '../../../lib/dsp/fourier';
import { loadEegbciRest, type EegbciRestData, type RestCondition } from '../../../lib/data/eegbciRest';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { Stems } from './fourierPlots';
import { dietschCode } from './code/fourier';

const CHANNEL = 'O1';
const LENGTHS = [0.25, 0.5, 1, 2];
const KSHOW = 11; // Dietsch reported up to the 11th harmonic in pathological records
const CONTEXT = 4; // s of the recording shown around the stretch

export default function FourierClassicDietsch() {
  const [data, setData] = useState<EegbciRestData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [subject, setSubject] = useState(1);
  const [cond, setCond] = useState<RestCondition>('closed');
  const [start, setStart] = useState(10);
  const [lenIdx, setLenIdx] = useState(1);
  const [nHarm, setNHarm] = useState(7);

  useEffect(() => {
    loadEegbciRest().then(setData, (e: Error) => setError(e.message));
  }, []);

  const T = LENGTHS[lenIdx];
  const res = useMemo(() => {
    if (!data) return null;
    const sfreq = data.meta.sfreq;
    const x = data.data[cond][subject - 1][CHANNEL];
    const n = Math.round(T * sfreq);
    const i0 = Math.min(Math.round(start * sfreq), x.length - n);
    const seg = Array.from(x.subarray(i0, i0 + n));
    const { amp, phase } = ampPhase(seg, sfreq);
    const mean = amp[0];
    const ts = seg.map((_, i) => i / sfreq);
    const rebuilt = ts.map((tt) => {
      let v = mean;
      for (let k = 1; k <= nHarm && k < amp.length; k++) v += amp[k] * Math.cos((2 * Math.PI * k * tt) / T + phase[k]);
      return v;
    });
    let ssRes = 0;
    let ssTot = 0;
    seg.forEach((v, i) => {
      ssRes += (v - rebuilt[i]) ** 2;
      ssTot += (v - mean) ** 2;
    });
    const ks = Array.from({ length: Math.min(KSHOW, amp.length - 1) }, (_, i) => i + 1);
    // Context: a few seconds around the stretch.
    const c0 = Math.max(0, Math.min(Math.round((start - (CONTEXT - T) / 2) * sfreq), x.length - Math.round(CONTEXT * sfreq)));
    const ctx = Array.from(x.subarray(c0, c0 + Math.round(CONTEXT * sfreq)));
    const tc = ctx.map((_, i) => (c0 + i) / sfreq);
    const biggest = ks.reduce((b, k) => (amp[k] > amp[b] ? k : b), 1);
    return { sfreq, seg, ts, rebuilt, r2: 1 - ssRes / ssTot, ks, amps: ks.map((k) => amp[k]), tc, ctx, t0: i0 / sfreq, biggest, maxStart: (x.length - n) / sfreq };
  }, [data, subject, cond, start, T, nHarm]);

  const controls = (
    <>
      <div className="demo-controls">
        <Slider label="Participant" value={subject} min={1} max={20} step={1} onChange={setSubject} />
        <Segmented
          label="Condition"
          options={[
            { value: 'closed', label: 'Eyes closed' },
            { value: 'open', label: 'Eyes open' },
          ]}
          value={cond}
          onChange={setCond}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Start of the stretch" value={start} min={0} max={58} step={0.05} format={(v) => v.toFixed(2)} unit="s" onChange={setStart} />
        <Slider label="Length T" value={lenIdx} min={0} max={LENGTHS.length - 1} step={1} format={(i) => `${LENGTHS[i]} s`} onChange={setLenIdx} />
        <Slider label="Harmonics kept" value={nHarm} min={1} max={KSHOW} step={1} onChange={setNHarm} />
      </div>
    </>
  );
  const code = <CodeBlock code={dietschCode({ subject, cond, start, T, nHarm })} />;
  if (error) return <p className="demo-readout">Could not load the demo data: {error}</p>;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the resting-state recordings…</p>
        {code}
      </div>
    );

  const lim = Math.max(20, Math.ceil(Math.max(...res.ctx.map(Math.abs)) / 10) * 10);
  const kept = res.ks.map((k) => (k <= nHarm ? 'var(--accent)' : 'var(--text-muted)'));
  return (
    <div>
      {controls}
      <div style={{ marginTop: '0.8rem' }}>
        <div className="demo-panel-title">
          {CHANNEL}, participant {subject}, eyes {cond}: the stretch analysed (shaded)
        </div>
        <LinePlot
          x={res.tc}
          series={[{ y: res.ctx, color: 'var(--text)' }]}
          spans={[{ x0: res.t0, x1: res.t0 + T, color: 'var(--accent)' }]}
          yDomain={[-lim, lim]}
          xLabel="Time (s)"
          yLabel="µV"
          height={150}
        />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">The stretch and its Fourier series ({nHarm} harmonic{nHarm > 1 ? 's' : ''})</div>
          <LinePlot
            x={res.ts}
            width={400}
            height={220}
            yDomain={[-lim, lim]}
            xLabel="Time within the stretch (s)"
            yLabel="µV"
            series={[
              { y: res.seg, color: 'var(--text)' },
              { y: res.rebuilt, color: 'var(--c-pitfall)', dashed: true },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text)' }}>EEG</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>mean + first {nHarm} harmonics</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Amplitude of each harmonic (k/T Hz)</div>
          <Stems
            x={res.ks.map((k) => k / T)}
            y={res.amps}
            base={0}
            xDomain={[0, (KSHOW + 0.5) / T]}
            yDomain={[0, Math.max(5, ...res.amps) * 1.1]}
            xLabel="Frequency (Hz)"
            yLabel="Amplitude (µV)"
            height={220}
            dotColors={kept}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          fundamental 1/T = <b>{fmt(1 / T, 3)} Hz</b>
        </span>
        <span>
          harmonic {nHarm} = <b>{fmt(nHarm / T, 3)} Hz</b>
        </span>
        <span>
          largest: harmonic <b>{res.biggest}</b> ({fmt(res.biggest / T, 3)} Hz)
        </span>
        <span>
          variance explained <b>{Math.round(100 * res.r2)}%</b>
        </span>
      </div>
      <p className="demo-note">
        Real data, not Dietsch’s records: the PhysioNet eyes-closed and eyes-open baselines (60 s each, {res.sfreq} Hz, average reference, 0.5 Hz
        high-pass). The harmonics are multiples of 1/T, set by the length of the stretch, not by the brain.
      </p>
      {code}
    </div>
  );
}
