/**
 * Event-related desynchronization measured as Pfurtscheller & Aranibar (1977) did in spirit:
 * band-pass filter each trial, square, average over trials, and express power as a percentage of
 * a reference period. Shown next to the ERP of the same trials. Real data: PhysioNet EEG Motor
 * Movement/Imagery dataset, cued fist movements, 10 participants.
 */
import { useEffect, useMemo, useState } from 'react';
import { average } from '../../../lib/dsp/baseline';
import { hilbertKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { loadEegbci, type EegbciData } from '../../../lib/data/eegbci';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { classicERDCode } from './code/phaseInduced';

const REF: [number, number] = [-1.5, -0.5];
const VIEW: [number, number] = [-1.6, 6.5]; // the first ~0.85 s are within a filter half-length of the epoch start
const BANDS = { mu: { lo: 8, hi: 12 }, beta: { lo: 16, hi: 24 } } as const;

type Cond = 'right' | 'left';
type Chan = 'C3' | 'C4';

export default function ClassicERD() {
  const [data, setData] = useState<EegbciData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cond, setCond] = useState<Cond>('right');
  const [chan, setChan] = useState<Chan>('C3');

  useEffect(() => {
    loadEegbci().then(setData, (e: Error) => setError(e.message));
  }, []);

  const res = useMemo(() => {
    if (!data) return null;
    const sfreq = data.meta.sfreq;
    const trials = data.trials[cond][chan];
    const i0 = data.times.findIndex((t) => t >= VIEW[0]);
    const i1 = data.times.findIndex((t) => t > VIEW[1]);
    const ref = data.times.map((t) => (t >= REF[0] && t <= REF[1] ? 1 : 0));
    const erd = (lo: number, hi: number) => {
      const { power } = tfrKernels(trials, [hilbertKernel(sfreq, (lo + hi) / 2, hi - lo)]);
      const p = power[0];
      let r = 0;
      let n = 0;
      for (let i = 0; i < p.length; i++) if (ref[i]) (r += p[i]), n++;
      r /= n;
      return Array.from(p.slice(i0, i1), (v) => (100 * (v - r)) / r);
    };
    const erp = Array.from(average(trials).slice(i0, i1));
    return {
      times: Array.from(data.times.slice(i0, i1)),
      erp,
      mu: erd(BANDS.mu.lo, BANDS.mu.hi),
      beta: erd(BANDS.beta.lo, BANDS.beta.hi),
      nTrials: trials.length,
      erpMax: Math.ceil(Math.max(...erp.map(Math.abs)) * 1.1),
    };
  }, [data, cond, chan]);

  if (error)
    return (
      <p className="demo-readout">
        Real-data files are not available here ({error}). They are generated when the site is built; locally, run{' '}
        <code>python data/scripts/make_eegbci_data.py</code>.
      </p>
    );
  if (!data || !res) return <p className="demo-readout">Loading EEG data (~1.5 MB)…</p>;

  const end = data.meta.movement_end_s;
  const vlines = [{ x: 0, label: 'cue' }, { x: end, label: 'stop' }];
  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Cond> label="Movement" value={cond} onChange={setCond} options={[{ value: 'right', label: 'Right fist' }, { value: 'left', label: 'Left fist' }]} />
        <Segmented<Chan> label="Electrode" value={chan} onChange={setChan} options={[{ value: 'C3', label: 'C3 (left hemisphere)' }, { value: 'C4', label: 'C4 (right hemisphere)' }]} />
      </div>
      <LinePlot title={`Average of the trials (ERP) at ${chan}`} x={res.times} series={[{ y: res.erp, color: 'var(--text)' }]} yDomain={[-res.erpMax, res.erpMax]} xLabel="Time (s)" yLabel="µV" vlines={vlines} height={180} />
      <LinePlot
        title={`Band power of the same trials, % change from ${REF[0]} to ${REF[1]} s`}
        x={res.times}
        series={[
          { y: res.mu, label: 'mu' },
          { y: res.beta, color: 'var(--c-pitfall)', label: 'beta' },
          { y: res.times.map(() => 0), color: 'var(--text-muted)', dashed: true },
        ]}
        yDomain={[-60, 80]}
        xLabel="Time (s)"
        yLabel="% change"
        vlines={vlines}
        spans={[{ x0: REF[0], x1: REF[1], label: 'reference', color: 'var(--text-muted)' }]}
        height={220}
        xDomain={[VIEW[0], VIEW[1]]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>mu ({BANDS.mu.lo}–{BANDS.mu.hi} Hz)</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>beta ({BANDS.beta.lo}–{BANDS.beta.hi} Hz)</span>
      </div>
      <div className="demo-readout">
        <span><b>{res.nTrials}</b> trials from <b>{data.meta.subjects.length}</b> participants</span>
        <span>band power: zero-phase band-pass filter, squared envelope, averaged over trials</span>
      </div>
      <CodeBlock code={classicERDCode({ cond, chan })} />
    </div>
  );
}
