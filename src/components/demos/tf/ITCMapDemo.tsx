/**
 * Inter-trial phase coherence of real EEG around the visual cue, and how its bias depends on the
 * number of trials. PhysioNet EEG Motor Movement/Imagery dataset, 10 participants.
 */
import { useEffect, useMemo, useState } from 'react';
import { morletKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { frequencies, nCyclesFor } from '../../../lib/dsp/morlet';
import { itcBias, itcCritical } from '../../../lib/dsp/phase';
import { rng } from '../../../lib/dsp/random';
import { loadEegbci, type EegbciData } from '../../../lib/data/eegbci';
import Heatmap from '../Heatmap';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { itcMapCode } from './code/phaseInduced';

const FREQS = frequencies(3, 35, 26, 'log');
const NCYC = nCyclesFor({ mode: 'ramp', nMin: 3, nMax: 8 }, FREQS);
const VIEW: [number, number] = [-0.6, 1.6];

type Measure = 'itc' | 'ppc';
type Chan = 'C3' | 'C4';

export default function ITCMapDemo() {
  const [data, setData] = useState<EegbciData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nTrials, setNTrials] = useState(219);
  const [measure, setMeasure] = useState<Measure>('itc');
  const [chan, setChan] = useState<Chan>('C3');

  useEffect(() => {
    loadEegbci().then(setData, (e: Error) => setError(e.message));
  }, []);

  // A fixed random order of trials, so that "n trials" is a random subset that grows.
  const order = useMemo(() => {
    if (!data) return [];
    const n = data.trials.right.C3.length;
    const rand = rng(99);
    const idx = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    return idx;
  }, [data]);

  const res = useMemo(() => {
    if (!data) return null;
    const all = data.trials.right[chan];
    const n = Math.min(nTrials, all.length);
    const trials = order.slice(0, n).map((i) => all[i]);
    const bank = FREQS.map((f, k) => morletKernel(data.meta.sfreq, f, NCYC[k]));
    const { itc } = tfrKernels(trials, bank, { itc: true });
    const i0 = data.times.findIndex((t) => t >= VIEW[0]);
    const i1 = data.times.findIndex((t) => t > VIEW[1]);
    const rows = itc!.map((r) => r.slice(i0, i1));
    return { n, times: data.times.slice(i0, i1), itc: rows, ppc: rows.map((r) => r.map((v) => (n * v * v - 1) / (n - 1))) };
  }, [data, order, nTrials, chan]);

  if (error)
    return (
      <p className="demo-readout">
        Real-data files are not available here ({error}). They are generated when the site is built; locally, run{' '}
        <code>python data/scripts/make_eegbci_data.py</code>.
      </p>
    );
  if (!data || !res) return <p className="demo-readout">Loading EEG data (~1.5 MB)…</p>;

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Measure> label="Measure" value={measure} onChange={setMeasure} options={[{ value: 'itc', label: 'ITC' }, { value: 'ppc', label: 'PPC (bias-free estimate of ITC²)' }]} />
        <Segmented<Chan> label="Electrode" value={chan} onChange={setChan} options={[{ value: 'C3', label: 'C3' }, { value: 'C4', label: 'C4' }]} />
      </div>
      {measure === 'itc' ? (
        <Heatmap data={res.itc} times={res.times} freqs={FREQS} colormap="viridis" vmin={0} vmax={0.25} colorbarLabel="ITC" markers={[{ t: 0, label: 'cue' }]} height={280} />
      ) : (
        <Heatmap data={res.ppc} times={res.times} freqs={FREQS} colormap="rdbu" vmin={-0.04} vmax={0.04} colorbarLabel="PPC" markers={[{ t: 0, label: 'cue' }]} height={280} />
      )}
      <Slider label="Trials (random subset)" value={nTrials} min={10} max={data.trials.right[chan].length} onChange={setNTrials} />
      <div className="demo-readout">
        <span>expected ITC of random phases with {res.n} trials <b>{itcBias(res.n).toFixed(3)}</b></span>
        <span>p &lt; 0.05 above <b>{itcCritical(res.n).toFixed(3)}</b> (one point, uncorrected)</span>
        <span>Morlet wavelets, 3 → 8 cycles</span>
      </div>
      <CodeBlock code={itcMapCode({ nTrials: res.n, nTotal: data.trials.right[chan].length, measure, chan })} />
    </div>
  );
}
