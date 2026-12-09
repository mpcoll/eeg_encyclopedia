/**
 * Baseline normalization on real data: the same trial-averaged Morlet power shown raw and
 * under the common normalizations, with an adjustable baseline window and the MNE code.
 * PhysioNet EEG Motor Movement/Imagery dataset, right-fist movements, 10 participants.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { applyBaseline, baselineIndices } from '../../../lib/dsp/baseline';
import { morletKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { frequencies, nCyclesFor } from '../../../lib/dsp/morlet';
import { loadEegbci, type EegbciData } from '../../../lib/data/eegbci';
import CodeBlock from '../CodeBlock';
import Heatmap from '../Heatmap';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import { BASELINE_MODES, baselineCode, type DisplayMode } from './baselineModes';

const FREQS = frequencies(4, 35, 28, 'log');
const NCYC = nCyclesFor({ mode: 'ramp', nMin: 3, nMax: 10 }, FREQS);
const VIEW: [number, number] = [-2, 6.5];

type Chan = 'C3' | 'C4';

export default function BaselineExplorer() {
  const [data, setData] = useState<EegbciData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [chan, setChan] = useState<Chan>('C3');
  const [mode, setMode] = useState<DisplayMode>('db');
  const [b0, setB0] = useState(-1.5);
  const [b1, setB1] = useState(-0.5);
  const [fi, setFi] = useState(FREQS.findIndex((f) => f >= 20));
  const dChan = useDeferredValue(chan);

  useEffect(() => {
    loadEegbci().then(setData, (e: Error) => setError(e.message));
  }, []);

  const power = useMemo(() => {
    if (!data) return null;
    const bank = FREQS.map((f, k) => morletKernel(data.meta.sfreq, f, NCYC[k]));
    return tfrKernels(data.trials.right[dChan], bank).power;
  }, [data, dChan]);

  const res = useMemo(() => {
    if (!data || !power) return null;
    const win: [number, number] = [b0, Math.max(b1, b0 + 0.1)];
    const info = BASELINE_MODES[mode];
    const norm = mode === 'raw' ? power.map((r) => r.map((v) => 10 * Math.log10(v))) : applyBaseline(power, data.times, win, info.mode!);
    const i0 = data.times.findIndex((t) => t >= VIEW[0]);
    const i1 = data.times.findIndex((t) => t > VIEW[1]);
    const crop = norm.map((r) => r.slice(i0, i1));
    const idx = baselineIndices(data.times, win);
    const baseSpec = power.map((r) => 10 * Math.log10(idx.reduce((s, i) => s + r[i], 0) / idx.length));
    let lim = info.lim;
    if (!lim) {
      const vals = crop.flatMap((r) => Array.from(r, Math.abs)).sort((a, b) => a - b);
      const q = vals[Math.floor(0.98 * (vals.length - 1))];
      lim = [-q, q];
    }
    return { crop, times: data.times.slice(i0, i1), baseSpec, lim, win };
  }, [data, power, mode, b0, b1]);

  if (error)
    return (
      <p className="demo-readout">
        Real-data files are not available here ({error}). They are generated when the site is built; locally, run{' '}
        <code>python data/scripts/make_eegbci_data.py</code>.
      </p>
    );
  if (!data || !res) return <p className="demo-readout">Loading EEG data (~1.5 MB)…</p>;

  const info = BASELINE_MODES[mode];
  const trace = Array.from(res.crop[fi]);
  const t = Array.from(res.times);
  const ref = mode === 'raw' ? null : info.neutral;
  return (
    <div style={{ opacity: dChan !== chan ? 0.7 : 1 }}>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<DisplayMode>
          label="Normalization"
          value={mode}
          onChange={setMode}
          options={(Object.keys(BASELINE_MODES) as DisplayMode[]).map((m) => ({ value: m, label: BASELINE_MODES[m].label }))}
        />
        <Segmented<Chan> label="Electrode" value={chan} onChange={setChan} options={[{ value: 'C3', label: 'C3' }, { value: 'C4', label: 'C4' }]} />
      </div>
      <Heatmap
        data={res.crop}
        times={res.times}
        freqs={FREQS}
        colormap={mode === 'raw' ? 'viridis' : 'rdbu'}
        vmin={mode === 'raw' ? undefined : res.lim[0]}
        vmax={mode === 'raw' ? undefined : res.lim[1]}
        colorbarLabel={info.unit}
        markers={[{ t: 0, label: 'cue' }, { t: data.meta.movement_end_s, label: 'stop' }]}
        truth={mode === 'raw' ? undefined : [{ t0: res.win[0], t1: res.win[1], f0: FREQS[0], f1: FREQS[FREQS.length - 1] }]}
        hlines={[{ f: FREQS[fi] }]}
        height={290}
      />
      <div className="demo-controls">
        <Slider label="Baseline start" value={b0} min={-2} max={-0.3} step={0.1} unit="s" format={(v) => v.toFixed(1)} onChange={(v) => { setB0(v); if (b1 < v + 0.1) setB1(Math.round((v + 0.1) * 10) / 10); }} />
        <Slider label="Baseline end" value={b1} min={-1.9} max={1} step={0.1} unit="s" format={(v) => v.toFixed(1)} onChange={(v) => { setB1(v); if (v < b0 + 0.1) setB0(Math.round((v - 0.1) * 10) / 10); }} />
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Raw power in the baseline window</div>
          <LinePlot x={FREQS} series={[{ y: res.baseSpec, color: 'var(--c-choose)' }]} xLabel="Frequency (Hz)" yLabel="Power (dB re. 1 µV²)" height={210} width={420} dots={[{ x: FREQS[fi], y: res.baseSpec[fi] }]} />
        </div>
        <div>
          <div className="demo-panel-title">Time course at {fmt(FREQS[fi], 2)} Hz</div>
          <LinePlot
            x={t}
            series={[{ y: trace }, ...(ref === null ? [] : [{ y: t.map(() => ref), color: 'var(--text-muted)', dashed: true }])]}
            yDomain={mode === 'raw' ? undefined : res.lim}
            xLabel="Time (s)"
            yLabel={info.unit}
            spans={[{ x0: res.win[0], x1: res.win[1], color: 'var(--text-muted)' }]}
            vlines={[{ x: 0 }]}
            height={210}
            width={420}
          />
        </div>
      </div>
      <Slider label="Frequency for the time course" value={fi} min={0} max={FREQS.length - 1} format={(i) => `${fmt(FREQS[i], 2)} Hz`} onChange={setFi} />
      <div className="demo-readout">
        <span><b>{data.trials.right[chan].length}</b> right-fist trials, 10 participants</span>
        <span>Morlet wavelets, 3 → 10 cycles</span>
      </div>
      <CodeBlock code={baselineCode(mode, res.win, chan)} />
    </div>
  );
}
