/**
 * Morlet time-frequency analysis of real EEG: mu/beta desynchronization and beta rebound
 * around cued fist movements (PhysioNet EEG Motor Movement/Imagery dataset, 10 participants).
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { applyBaseline } from '../../../lib/dsp/baseline';
import { frequencies, nCyclesFor, type CyclesSpec } from '../../../lib/dsp/morlet';
import { edgeSamples, tfrMorlet } from '../../../lib/dsp/tfr';
import { loadEegbci, type EegbciData } from '../../../lib/data/eegbci';
import Heatmap from '../Heatmap';
import { LinePlot, Segmented } from '../ui';
import CyclesControl from './CyclesControl';
import CodeBlock from '../CodeBlock';
import { realDataTFRCode } from './code/morlet';

const FREQS = frequencies(4, 35, 28, 'log');
const BASELINE: [number, number] = [-1.5, -0.5];
const VIEW: [number, number] = [-1, 6.5];
const BANDS = { mu: [8, 12], beta: [15, 25] } as const;

type Cond = 'right' | 'left';
type Chan = 'C3' | 'C4';

export default function RealDataTFR() {
  const [data, setData] = useState<EegbciData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cond, setCond] = useState<Cond>('right');
  const [chan, setChan] = useState<Chan>('C3');
  const [spec, setSpec] = useState<CyclesSpec>({ mode: 'ramp', nMin: 3, nMax: 10 });
  const dSpec = useDeferredValue(spec);
  const dCond = useDeferredValue(cond);
  const dChan = useDeferredValue(chan);

  useEffect(() => {
    loadEegbci().then(setData, (e: Error) => setError(e.message));
  }, []);

  const res = useMemo(() => {
    if (!data) return null;
    const nCycles = nCyclesFor(dSpec, FREQS);
    const trials = data.trials[dCond][dChan];
    const { power } = tfrMorlet(trials, { sfreq: data.meta.sfreq, freqs: FREQS, nCycles, norm: 'amplitude' });
    const db = applyBaseline(power, data.times, BASELINE, 'db');
    const i0 = data.times.findIndex((t) => t >= VIEW[0]);
    const i1 = data.times.findIndex((t) => t > VIEW[1]);
    const crop = db.map((r) => r.slice(i0, i1));
    const times = data.times.slice(i0, i1);
    // Edge zone relative to the full epoch, expressed for the cropped window.
    const edges = FREQS.map((f, k) => {
      const e = edgeSamples(data.meta.sfreq, f, nCycles[k]) / data.meta.sfreq;
      const margin = Math.min(VIEW[0] - data.times[0], data.times[data.times.length - 1] - VIEW[1]);
      return Math.max(0, e - margin);
    });
    const band = (lo: number, hi: number) => {
      const rows = FREQS.map((f, k) => (f >= lo && f <= hi ? k : -1)).filter((k) => k >= 0);
      return Array.from(times, (_, t) => rows.reduce((s, k) => s + crop[k][t], 0) / rows.length);
    };
    return { crop, times, edges, mu: band(...BANDS.mu), beta: band(...BANDS.beta), nTrials: trials.length };
  }, [data, dSpec, dCond, dChan]);

  if (error)
    return (
      <p className="demo-readout">
        Real-data files are not available here ({error}). They are generated when the site is built; locally, run{' '}
        <code>python data/scripts/make_eegbci_data.py</code>.
      </p>
    );
  if (!data || !res) return <p className="demo-readout">Loading EEG data (~1.5 MB)…</p>;

  const busy = dSpec !== spec || dCond !== cond || dChan !== chan;
  const end = data.meta.movement_end_s;
  return (
    <div style={{ opacity: busy ? 0.7 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Cond> label="Movement" value={cond} onChange={setCond} options={[{ value: 'right', label: 'Right fist' }, { value: 'left', label: 'Left fist' }]} />
        <Segmented<Chan> label="Electrode" value={chan} onChange={setChan} options={[{ value: 'C3', label: 'C3 (left hemisphere)' }, { value: 'C4', label: 'C4 (right hemisphere)' }]} />
      </div>
      <Heatmap
        data={res.crop}
        times={res.times}
        freqs={FREQS}
        colormap="rdbu"
        vmin={-3}
        vmax={3}
        colorbarLabel="Power change (dB)"
        markers={[{ t: 0, label: 'cue' }, { t: end, label: 'stop' }]}
        edgeSeconds={res.edges}
        height={290}
      />
      <CyclesControl value={spec} onChange={setSpec} />
      <LinePlot
        title={`Band power at ${chan} (dB re. baseline)`}
        x={Array.from(res.times)}
        series={[
          { y: res.mu, label: 'mu' },
          { y: res.beta, label: 'beta', color: 'var(--c-pitfall)' },
          { y: res.mu.map(() => 0), color: 'var(--text-muted)', dashed: true },
        ]}
        yDomain={[-3.5, 2.5]}
        xLabel="Time (s)"
        yLabel="dB"
        vlines={[{ x: 0, label: 'cue' }, { x: end, label: 'stop' }]}
        height={200}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>mu ({BANDS.mu[0]}–{BANDS.mu[1]} Hz)</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>beta ({BANDS.beta[0]}–{BANDS.beta[1]} Hz)</span>
      </div>
      <div className="demo-readout">
        <span><b>{res.nTrials}</b> trials from <b>{data.meta.subjects.length}</b> participants</span>
        <span>baseline <b>{BASELINE[0]} to {BASELINE[1]} s</b></span>
      </div>
      <CodeBlock code={realDataTFRCode(cond, chan, spec)} />
    </div>
  );
}
