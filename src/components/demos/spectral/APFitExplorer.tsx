/**
 * specparam in the browser on real resting-state EEG (PhysioNet EEG Motor Movement/Imagery dataset,
 * 20 participants, eyes open/closed): Welch spectrum, aperiodic fit, Gaussian peaks and residual, with
 * the main specparam settings. The fit is a port of specparam 2.0 (src/lib/dsp/specparam.ts).
 */
import { useMemo, useState } from 'react';
import { welch } from '../../../lib/dsp/spectrum';
import { specparam, type AperiodicMode } from '../../../lib/dsp/specparam';
import { type RestCondition } from '../../../lib/data/eegbciRest';
import { useEegbciRest } from '../../../lib/data/useEegbciRest';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { explorerCode } from './code/aperiodic';

const WIDTHS: [number, number][] = [
  [0.5, 12],
  [1, 8],
  [2, 8],
  [2, 12],
];
const MAX_PEAKS = [1, 2, 3, 4, 6, 8, Infinity];

export default function APFitExplorer() {
  const [subject, setSubject] = useState(1);
  const [channel, setChannel] = useState('O1');
  const [cond, setCond] = useState<RestCondition>('closed');
  const [fmin, setFmin] = useState(2);
  const [fmax, setFmax] = useState(40);
  const [widthIdx, setWidthIdx] = useState(1);
  const [maxIdx, setMaxIdx] = useState(4);
  const [minH, setMinH] = useState(0.1);
  const [thr, setThr] = useState(2);
  const [mode, setMode] = useState<AperiodicMode>('fixed');
  const [logLog, setLogLog] = useState(false);

  // Only the chosen electrode's file is fetched; while another loads, the last one stays (dimmed).
  const rest = useEegbciRest([channel]);
  const data = rest.data;
  const error = rest.error;
  const shownCh = rest.channels?.[0] ?? channel;

  // Welch spectrum of the chosen recording: 2 s Hann segments, 50% overlap (0.5 Hz bins)
  const psd = useMemo(() => {
    if (!data) return null;
    const sfreq = data.meta.sfreq;
    const n = 2 * sfreq;
    const r = welch(data.data[cond][subject - 1][shownCh], sfreq, { nFft: n, nPerSeg: n, nOverlap: n / 2, window: 'hann', fmin: 0.5, fmax: 79.5 });
    return { freqs: Array.from(r.freqs), log: Array.from(r.psd, (v) => Math.log10(v)) };
  }, [data, cond, subject, shownCh]);

  const widths = WIDTHS[widthIdx];
  const maxN = MAX_PEAKS[maxIdx];
  const fit = useMemo(() => {
    if (!psd) return null;
    const idx = psd.freqs.map((f, i) => (f >= fmin && f <= fmax ? i : -1)).filter((i) => i >= 0);
    const f = idx.map((i) => psd.freqs[i]);
    const p = idx.map((i) => psd.log[i]);
    const t0 = performance.now();
    const r = specparam(f, p, { peakWidthLimits: widths, maxNPeaks: maxN, minPeakHeight: minH, peakThreshold: thr, aperiodicMode: mode });
    return { ...r, ms: performance.now() - t0 };
  }, [psd, fmin, fmax, widths, maxN, minH, thr, mode]);

  const controls = (
    <>
      <div className="demo-controls">
        <Slider label="Participant" value={subject} min={1} max={20} step={1} onChange={setSubject} />
        <Segmented<RestCondition> label="Eyes" value={cond} onChange={setCond} options={[{ value: 'open', label: 'Open' }, { value: 'closed', label: 'Closed' }]} />
      </div>
      <div className="demo-controls">
        <Segmented<string> label="Electrode" value={channel} onChange={setChannel} options={(data?.meta.channels ?? ['F7', 'F3', 'F4', 'F8', 'Cz', 'Pz', 'O1', 'O2']).map((c) => ({ value: c, label: c }))} />
      </div>
      <div className="demo-controls">
        <Slider label="Fit from" value={fmin} min={0.5} max={6} step={0.5} unit="Hz" onChange={(v) => setFmin(Math.min(v, fmax - 10))} />
        <Slider label="Fit up to" value={fmax} min={20} max={75} step={5} unit="Hz" onChange={(v) => setFmax(Math.max(v, fmin + 10))} />
        <Segmented<AperiodicMode> label="Aperiodic mode" value={mode} onChange={setMode} options={[{ value: 'fixed', label: 'Fixed' }, { value: 'knee', label: 'Knee' }]} />
      </div>
      <div className="demo-controls">
        <Slider label="Peak width limits" value={widthIdx} min={0} max={WIDTHS.length - 1} step={1} format={(i) => `${WIDTHS[i][0]}–${WIDTHS[i][1]} Hz`} onChange={setWidthIdx} />
        <Slider label="Max peaks" value={maxIdx} min={0} max={MAX_PEAKS.length - 1} step={1} format={(i) => (MAX_PEAKS[i] === Infinity ? 'no limit' : String(MAX_PEAKS[i]))} onChange={setMaxIdx} />
        <Slider label="Min peak height" value={minH} min={0} max={0.5} step={0.05} format={(v) => v.toFixed(2)} unit="log10" onChange={setMinH} />
        <Slider label="Peak threshold" value={thr} min={1} max={3} step={0.5} format={(v) => v.toFixed(1)} unit="SD" onChange={setThr} />
      </div>
      <div className="demo-controls">
        <Checkbox label="Log-log axes" checked={logLog} onChange={setLogLog} />
      </div>
    </>
  );
  const code = (
    <CodeBlock
      code={explorerCode({ subject, channel, condition: cond, fmin, fmax, widthLo: widths[0], widthHi: widths[1], maxNPeaks: maxN === Infinity ? null : maxN, minPeakHeight: minH, peakThreshold: thr, aperiodicMode: mode })}
      title="MNE-Python + specparam equivalent of the current settings"
      note="The browser fit is a port of specparam 2.0 that matches the package closely on simple spectra; where peaks overlap, the two optimizers can split them differently. Check results with the package."
    />
  );

  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!psd || !fit)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the data…</p>
        {code}
      </div>
    );

  // Align the fit to the full frequency axis (NaN outside the fit range)
  const full = (arr: number[]) => psd.freqs.map((f) => {
    const j = Math.round((f - fit.freqs[0]) / (psd.freqs[1] - psd.freqs[0]));
    return j >= 0 && j < arr.length && Math.abs(fit.freqs[j] - f) < 1e-6 ? arr[j] : NaN;
  });
  const D = 'var(--text-muted)';
  const M = 'var(--c-pitfall)';
  const A = 'var(--accent)';
  const flatModel = fit.model.map((v, i) => v - fit.apFit[i]);
  const resid = fit.power.map((v, i) => v - fit.model[i]);
  const xMin = logLog ? 0.5 : 0;
  const ap = fit.aperiodic;
  return (
    <div>
      {controls}
      <div style={{ opacity: rest.busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={rest.busy}>
        <div className="demo-panel-title">
          {shownCh}, participant {subject}, eyes {cond}: Welch spectrum and specparam model ({fmin}–{fmax} Hz)
        </div>
        <LinePlot
          x={psd.freqs}
          xLog={logLog}
          xDomain={[xMin, 80]}
          height={280}
          xLabel="Frequency (Hz)"
          yLabel="log10 µV²/Hz"
          spans={[{ x0: fmin, x1: fmax, color: 'var(--text-muted)' }]}
          series={[
            { y: psd.log, color: D },
            { y: full(fit.model), color: M },
            { y: full(fit.apFit), color: A, dashed: true },
          ]}
          dots={fit.peaks.map((p) => {
            const j = fit.freqs.reduce((b, f, i) => (Math.abs(f - p.cf) < Math.abs(fit.freqs[b] - p.cf) ? i : b), 0);
            return { x: p.cf, y: fit.model[j], color: M };
          })}
        />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: D }}>data (whole spectrum; shaded: fit range)</span>
          <span style={{ ['--sw' as string]: M }}>full model (dots: peak centres)</span>
          <span style={{ ['--sw' as string]: A }}>aperiodic fit (dashed)</span>
        </div>
        <div className="demo-panel-title">Flattened spectrum (data minus aperiodic fit), fitted peaks and residual</div>
        <LinePlot
          x={fit.freqs}
          xLog={logLog}
          xDomain={[logLog ? fit.freqs[0] : fmin, fmax]}
          height={170}
          xLabel="Frequency (Hz)"
          yLabel="log10"
          series={[
            { y: fit.flat, color: D },
            { y: flatModel, color: M },
            { y: resid, color: A, dashed: true },
          ]}
        />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: D }}>flattened data</span>
          <span style={{ ['--sw' as string]: M }}>Gaussian peaks</span>
          <span style={{ ['--sw' as string]: A }}>residual (data − model, dashed)</span>
        </div>
        <div className="demo-readout">
          <span>
            offset <b>{ap.offset.toFixed(2)}</b>
            {mode === 'knee' && (
              <>
                , knee <b>{fmt(ap.knee, 2)}</b> (bend near <b>{ap.knee > 0 ? fmt(ap.knee ** (1 / ap.exponent), 2) : '0'}</b> Hz)
              </>
            )}
            , exponent <b>{ap.exponent.toFixed(2)}</b>
          </span>
          <span>
            R² <b>{fit.rSquared.toFixed(3)}</b>, mean absolute error <b>{fit.error.toFixed(3)}</b>
          </span>
          <span>
            peaks <b>{fit.peaks.length}</b>
          </span>
        </div>
        {fit.peaks.length > 0 && (
          <table className="demo-table">
            <thead>
              <tr>
                <th>Peak</th>
                <th>Centre (CF, Hz)</th>
                <th>Height above 1/f (PW, log10)</th>
                <th>Bandwidth (BW, Hz)</th>
              </tr>
            </thead>
            <tbody>
              {fit.peaks.map((p, i) => (
                <tr key={i}>
                  <td>{i + 1}</td>
                  <td>{p.cf.toFixed(2)}</td>
                  <td>{p.pw.toFixed(2)}</td>
                  <td>{p.bw.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      {code}
    </div>
  );
}
