/**
 * The estimators on real resting-state EEG (PhysioNet EEG Motor Movement/Imagery dataset, 20
 * participants, eyes open and closed): periodogram, Welch (mean and median) and multitaper on the same
 * stretch of data, with the alpha peak and the computing time of each.
 */
import { useEffect, useMemo, useState } from 'react';
import { welch, type PSD } from '../../../lib/dsp/spectrum';
import { multitaperWithTapers } from '../../../lib/dsp/arProcess';
import { cachedTapers } from '../../../lib/dsp/estimatorMC';
import { type RestCondition } from '../../../lib/data/eegbciRest';
import { useEegbciRest } from '../../../lib/data/useEegbciRest';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { realDataCode, type CSWindow } from './code/compareSpectral';

const DURATIONS = [4, 10, 30, 60];
const BWS = [0.5, 1, 2];
const FMIN = 1;
const FMAX = 70;
const COLORS = { pg: 'var(--border)', wMean: 'var(--accent)', wMedian: 'var(--c-decide)', mt: 'var(--c-pitfall)' };
type Key = keyof typeof COLORS;
const NAMES: Record<Key, string> = { pg: 'Periodogram', wMean: 'Welch, mean', wMedian: 'Welch, median', mt: 'Multitaper' };

interface Est {
  psd: PSD;
  ms: number;
  resHz: number;
  k: number;
}

function crop(freqs: Float64Array, psd: Float64Array): PSD {
  const keep: number[] = [];
  freqs.forEach((f, i) => f >= FMIN && f <= FMAX && keep.push(i));
  return { freqs: Float64Array.from(keep, (i) => freqs[i]), psd: Float64Array.from(keep, (i) => psd[i]) };
}

function alphaPeak(e: PSD) {
  let best = -1;
  let s = 0;
  let c = 0;
  e.freqs.forEach((f, i) => {
    if (f >= 7 && f <= 14 && (best < 0 || e.psd[i] > e.psd[best])) best = i;
    if (f >= 8 && f < 13) (s += e.psd[i]), c++; // COBIDAS MEEG alpha: 8 to < 13 Hz
  });
  return { f: e.freqs[best], db: 10 * Math.log10(s / c) };
}

export default function CSRealData() {
  const [subject, setSubject] = useState(1);
  const [channel, setChannel] = useState('O1');
  const [cond, setCond] = useState<RestCondition>('closed');
  const [durIdx, setDurIdx] = useState(3);
  const [pgWin, setPgWin] = useState<CSWindow>('hann');
  const [bwIdx, setBwIdx] = useState(1);
  const [xLog, setXLog] = useState(false);
  const [show, setShow] = useState<Record<Key, boolean>>({ pg: true, wMean: true, wMedian: false, mt: true });
  const [mt, setMt] = useState<{ key: string; est: Est } | null>(null);

  // Only the chosen electrode's file is fetched; while another loads, the last one stays (dimmed).
  const rest = useEegbciRest([channel]);
  const data = rest.data;
  const error = rest.error;
  const shownCh = rest.channels?.[0] ?? channel;

  const seconds = DURATIONS[durIdx];
  const bandwidth = BWS[bwIdx];
  const sfreq = data?.meta.sfreq ?? 160;

  const x = useMemo(() => (data ? data.data[cond][subject - 1][shownCh].subarray(0, Math.round(seconds * data.meta.sfreq)) : null), [data, cond, subject, shownCh, seconds]);

  const fast = useMemo(() => {
    if (!x) return null;
    const n = x.length;
    const seg = Math.min(n, 2 * sfreq);
    const timed = (f: () => PSD & { nSegments?: number }, resHz: number): Est => {
      const t0 = performance.now();
      const r = f();
      return { psd: crop(r.freqs, r.psd), ms: performance.now() - t0, resHz, k: r.nSegments ?? 1 };
    };
    const enbwFactor = pgWin === 'boxcar' ? 1 : pgWin === 'hann' ? 1.5 : 1.363;
    return {
      pg: timed(() => welch(x, sfreq, { nFft: n, nPerSeg: n, window: pgWin }), (enbwFactor * sfreq) / n),
      wMean: timed(() => welch(x, sfreq, { nFft: seg, nPerSeg: seg, nOverlap: seg / 2, window: 'hann', average: 'mean' }), (1.5 * sfreq) / seg),
      wMedian: timed(() => welch(x, sfreq, { nFft: seg, nPerSeg: seg, nOverlap: seg / 2, window: 'hann', average: 'median' }), (1.5 * sfreq) / seg),
    };
  }, [x, sfreq, pgWin]);

  // Multitaper on long data takes up to a second here: compute it after the other estimates are drawn.
  const mtKey = `${subject}/${shownCh}/${cond}/${seconds}/${bandwidth}`;
  useEffect(() => {
    if (!x) return;
    const id = setTimeout(() => {
      const { set, ms } = cachedTapers(x.length, sfreq, bandwidth);
      const t0 = performance.now();
      const r = multitaperWithTapers(x, sfreq, set, false);
      setMt({ key: mtKey, est: { psd: crop(r.freqs, r.psd), ms: ms + performance.now() - t0, resHz: bandwidth, k: r.nTapers } });
    }, 30);
    return () => clearTimeout(id);
  }, [x, sfreq, bandwidth, mtKey]);

  if (error) return <p className="demo-note">Could not load the demo data: {error}</p>;
  if (!data || !fast) return <p className="demo-note">Loading resting-state EEG…</p>;

  const mtEst = mt && mt.key === mtKey ? mt.est : null;
  const ests: Partial<Record<Key, Est>> = { ...fast, ...(mtEst ? { mt: mtEst } : {}) };
  // Common plotting grid: the periodogram's (finest) bins; coarser estimates are drawn by linear interpolation in dB.
  const grid = Array.from(fast.pg.psd.freqs);
  const onGrid = (e: PSD) => {
    const df = e.freqs[1] - e.freqs[0];
    return grid.map((f) => {
      const pos = (f - e.freqs[0]) / df;
      const j = Math.floor(pos);
      if (j < 0 || j >= e.psd.length - 1) return j === e.psd.length - 1 ? 10 * Math.log10(e.psd[j]) : NaN;
      const a = 10 * Math.log10(e.psd[j]);
      return a + (pos - j) * (10 * Math.log10(e.psd[j + 1]) - a);
    });
  };
  const order: Key[] = ['pg', 'wMedian', 'mt', 'wMean'];
  const wDb = Array.from(fast.wMean.psd.psd, (v) => 10 * Math.log10(v));
  const yDomain: [number, number] = [Math.floor(Math.min(...wDb) / 5) * 5 - 15, Math.ceil(Math.max(...wDb) / 5) * 5 + 5];
  const series = order.filter((k) => show[k] && ests[k]).map((k) => ({ y: onGrid(ests[k]!.psd), color: COLORS[k], label: NAMES[k] }));

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Participant" value={subject} min={1} max={data.meta.subjects.length} step={1} onChange={setSubject} />
        <Segmented<RestCondition>
          label="Condition"
          value={cond}
          onChange={setCond}
          options={[
            { value: 'open', label: 'Eyes open' },
            { value: 'closed', label: 'Eyes closed' },
          ]}
        />
        <Slider label="Data length" value={durIdx} min={0} max={DURATIONS.length - 1} step={1} format={(i) => `${DURATIONS[i]} s`} onChange={setDurIdx} />
      </div>
      <div className="demo-controls">
        <div style={{ gridColumn: 'span 2' }}>
          <Segmented<string> label="Channel" value={channel} onChange={setChannel} options={data.meta.channels.map((c) => ({ value: c, label: c }))} />
        </div>
        <Slider label="Multitaper bandwidth" value={bwIdx} min={0} max={BWS.length - 1} step={1} format={(i) => `${BWS[i]} Hz`} onChange={setBwIdx} />
      </div>
      <div className="demo-controls">
        <Segmented<CSWindow>
          label="Periodogram window"
          value={pgWin}
          onChange={setPgWin}
          options={[
            { value: 'boxcar', label: 'Rectangular' },
            { value: 'hann', label: 'Hann' },
            { value: 'hamming', label: 'Hamming' },
          ]}
        />
      </div>
      <div className="demo-controls">
        <div>
          {(Object.keys(NAMES) as Key[]).map((k) => (
            <Checkbox key={k} label={NAMES[k]} checked={show[k]} onChange={(v) => setShow({ ...show, [k]: v })} />
          ))}
          <Checkbox label="Log frequency" checked={xLog} onChange={setXLog} />
        </div>
      </div>
      <div style={{ opacity: rest.busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={rest.busy}>
        <LinePlot x={grid} height={300} xLog={xLog} yDomain={yDomain} xLabel="Frequency (Hz)" yLabel="dB re 1 µV²/Hz" series={series} />
        <p className="demo-note">
          {(Object.keys(NAMES) as Key[]).map((k) => (
            <span key={k} style={{ color: k === 'pg' ? 'var(--text-muted)' : COLORS[k], marginRight: '1rem', fontWeight: 600 }}>
              — {NAMES[k]}
            </span>
          ))}
          Welch: 2 s Hann segments, 50% overlap.
        </p>
        <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
          <table className="demo-table">
            <thead>
              <tr>
                <th>Estimator</th>
                <th>Averages</th>
                <th>Resolution</th>
                <th>Alpha peak (7–14 Hz)</th>
                <th>Alpha power (8 to &lt;13 Hz)</th>
                <th>Time</th>
              </tr>
            </thead>
            <tbody>
              {(Object.keys(NAMES) as Key[]).map((k) => {
                const e = ests[k];
                if (!e) return (
                  <tr key={k}>
                    <td>{NAMES[k]}</td>
                    <td colSpan={5}>computing…</td>
                  </tr>
                );
                const a = alphaPeak(e.psd);
                return (
                  <tr key={k}>
                    <td>{NAMES[k]}</td>
                    <td>{e.k} {k === 'mt' ? 'tapers' : e.k > 1 ? 'segments' : 'segment'}</td>
                    <td>{fmt(e.resHz, 2)} Hz</td>
                    <td>{a.f.toFixed(2)} Hz</td>
                    <td>{a.db.toFixed(1)} dB</td>
                    <td>{e.ms < 1 ? '< 1' : Math.round(e.ms)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
      <p className="demo-note">
        Resolution: equivalent noise bandwidth (periodogram and Welch) or full bandwidth (multitaper). Alpha power: mean density in dB re 1 µV²/Hz. Time: in this
        browser, including the computation of the tapers.
      </p>
      <CodeBlock code={realDataCode({ subject, channel, cond, seconds, pgWindow: pgWin, mtBandwidth: bandwidth }, sfreq)} />
    </div>
  );
}
