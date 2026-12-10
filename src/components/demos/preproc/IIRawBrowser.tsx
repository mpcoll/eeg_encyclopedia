/**
 * Scrolling through a raw recording, as with MNE's raw.plot(): two real ERP CORE P3 excerpts
 * (participant 13, an ordinary recording; participant 31, two channels with strong line noise),
 * 30 scalp channels and the bipolar EOG, with a choice of reference, vertical scale and a
 * display-only high-pass filter (4th-order Butterworth, forward and backward, as raw.plot does).
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreRaw, rereference, eogBipolar, ERPCORE_SCALP, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { butterSos, iirFilter } from '../../../lib/dsp/filterDesign';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import IITraces, { type IITrace } from './iiTraces';
import { rawBrowserCode } from './code/importInspection';

export type IIRecording = 'typical' | 'badchan';
export type IIRef = 'none' | 'p9p10' | 'average';
export type IIHighpass = 'off' | '0.1' | '1';
const WIN = 10;
const SCALES = [20, 50, 100, 200, 500, 1000];

/** Episodes worth jumping to (excerpt time, s), from the detections stored with the data. */
export const II_JUMPS: Record<IIRecording, { label: string; t: number }[]> = {
  typical: [
    { label: 'Blinks, saccade', t: 0 },
    { label: 'Slow drift (Fz)', t: 28 },
    { label: 'Break', t: 78 },
    { label: 'Muscle', t: 113 },
  ],
  badchan: [
    { label: 'Line noise (F3, C4)', t: 20 },
    { label: 'Break', t: 67 },
    { label: 'Task', t: 100 },
  ],
};

/** Re-reference and (optionally) high-pass every channel of an excerpt; EOG as bipolar HEOG, VEOG. */
export function displayData(raw: ErpcoreRaw, ref: IIRef, hp: IIHighpass): { names: string[]; data: Float64Array[] } {
  const ch = raw.meta.channels;
  const reref = ref === 'none' ? raw.data : rereference(raw.data, ch, ref);
  const { heog, veog } = eogBipolar(raw.data, ch); // bipolar EOG does not depend on the reference
  const names = [...ERPCORE_SCALP, 'HEOG', 'VEOG'];
  let data = [...ERPCORE_SCALP.map((c) => reref[ch.indexOf(c)]), heog, veog];
  if (hp !== 'off') {
    const sos = butterSos(4, Number(hp) / (raw.meta.sfreq / 2), 'highpass');
    data = data.map((x) => iirFilter(sos, x, 'zero'));
  }
  return { names, data };
}

export default function IIRawBrowser() {
  const [rec, setRec] = useState<IIRecording>('typical');
  const [raws, setRaws] = useState<Partial<Record<IIRecording, ErpcoreRaw>>>({});
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (raws[rec]) return;
    loadErpcoreRaw(rec).then((r) => setRaws((o) => ({ ...o, [rec]: r })), (e) => setError(String(e?.message ?? e)));
  }, [rec, raws]);
  const [start, setStart] = useState(0);
  const [sIdx, setSIdx] = useState(2);
  const [ref, setRef] = useState<IIRef>('p9p10');
  const [hp, setHp] = useState<IIHighpass>('off');
  const raw = raws[rec];

  const disp = useMemo(() => (raw ? displayData(raw, ref, hp) : null), [raw, ref, hp]);

  const view = useMemo(() => {
    if (!raw || !disp) return null;
    const fs = raw.meta.sfreq;
    const i0 = Math.round(start * fs);
    const i1 = Math.min(i0 + Math.round(WIN * fs), raw.meta.n_times);
    const bad = new Set(raw.meta.authors_interpolated ?? []);
    const traces: IITrace[] = disp.names.map((name, c) => ({
      name,
      y: disp.data[c].subarray(i0, i1),
      color: name === 'HEOG' || name === 'VEOG' ? 'var(--c-math)' : bad.has(name) ? 'var(--c-pitfall)' : undefined,
      bold: bad.has(name),
    }));
    // largest peak-to-peak scalp channel in the window
    let worst = { name: '', ptp: 0 };
    disp.names.forEach((name, c) => {
      if (c >= ERPCORE_SCALP.length) return;
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = i0; i < i1; i++) {
        lo = Math.min(lo, disp.data[c][i]);
        hi = Math.max(hi, disp.data[c][i]);
      }
      if (hi - lo > worst.ptp) worst = { name, ptp: hi - lo };
    });
    const t1 = start + WIN;
    const inWin = (t: number) => t >= start && t < t1;
    const ev = raw.meta.events.filter((e) => inWin(e.time_s));
    const nb = raw.meta.notable;
    const notes: string[] = [];
    if (nb) {
      const blinks = nb.blinks_s.filter(inWin).length;
      if (blinks) notes.push(`${blinks} blink${blinks > 1 ? 's' : ''}`);
      nb.horizontal_saccades.filter((s) => inWin(s.time_s)).forEach((s) => notes.push(`saccade at ${s.time_s.toFixed(1)} s`));
      nb.muscle_windows.filter((w) => w.start_s < t1 && w.end_s > start).forEach((w) => notes.push(`muscle at ${w.start_s}–${w.end_s} s`));
      nb.breaks.filter((b) => b.start_s < t1 && b.end_s > start).forEach((b) => notes.push(`break ${b.start_s.toFixed(1)}–${b.end_s.toFixed(1)} s`));
    }
    return {
      traces,
      fs,
      markers: ev
        .filter((e) => e.type === 'rare' || e.type === 'frequent')
        .map((e) => ({ t: e.time_s, color: e.type === 'rare' ? 'var(--c-pitfall)' : 'var(--text-muted)' })),
      spans: (nb?.breaks ?? []).map((b) => ({ t0: b.start_s, t1: b.end_s, color: 'var(--c-decide)' })),
      nRare: ev.filter((e) => e.type === 'rare').length,
      nFreq: ev.filter((e) => e.type === 'frequent').length,
      worst,
      notes,
    };
  }, [raw, disp, start]);

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Recording"
        options={[
          { value: 'typical', label: 'Participant 13' },
          { value: 'badchan', label: 'Participant 31' },
        ]}
        value={rec}
        onChange={(v) => {
          setRec(v);
          setStart(II_JUMPS[v][0].t);
        }}
      />
      <Slider label="Start" value={start} min={0} max={140} step={1} format={(v) => `${v} s`} onChange={setStart} />
      <Slider label="Scale" value={sIdx} min={0} max={SCALES.length - 1} step={1} format={(i) => `${SCALES[i]} µV`} onChange={setSIdx} />
      <Segmented
        label="Reference"
        options={[
          { value: 'none', label: 'As recorded' },
          { value: 'p9p10', label: 'P9/P10' },
          { value: 'average', label: 'Average' },
        ]}
        value={ref}
        onChange={setRef}
      />
      <Segmented
        label="Display high-pass"
        options={[
          { value: 'off', label: 'Off' },
          { value: '0.1', label: '0.1 Hz' },
          { value: '1', label: '1 Hz' },
        ]}
        value={hp}
        onChange={setHp}
      />
    </div>
  );
  const jumps = (
    <div className="demo-controls">
      <Segmented
        label="Jump to"
        options={II_JUMPS[rec].map((j) => ({ value: String(j.t), label: j.label }))}
        value={String(start)}
        onChange={(v) => setStart(Number(v))}
      />
    </div>
  );
  const code = <CodeBlock code={rawBrowserCode({ recording: rec, start, scale: SCALES[sIdx], ref, hp })} note="Downloads the participant’s raw ERP CORE recording from OSF (about 50 MB) and cuts the demo’s excerpt from it." />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!view)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the ERP CORE recording…</p>
      </div>
    );
  return (
    <div>
      {controls}
      {jumps}
      <IITraces traces={view.traces} t0={start} sfreq={view.fs} spacing={SCALES[sIdx]} markers={view.markers} spans={view.spans} />
      <div className="demo-readout">
        <span>
          {start}–{start + WIN} s: <b>{view.nRare}</b> rare and <b>{view.nFreq}</b> frequent stimuli
        </span>
        <span>
          largest scalp channel: <b>{view.worst.name}</b>, <b>{view.worst.ptp.toFixed(0)} µV</b> peak to peak
        </span>
        <span>detected here: {view.notes.length ? view.notes.join('; ') : 'nothing'}</span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE P3 task (BioSemi, 1024 Hz, stored at 256 Hz). Participant 13 is an ordinary recording; for participant 31 the authors interpolated F3
        and C4 (in red). Each channel’s mean over the window is removed and traces are clipped at 1.5 rows, as in MNE. Vertical lines: rare (red) and frequent
        (grey) stimuli; shaded: breaks between blocks. The high-pass filter only changes the display, not the data.
      </p>
      {code}
    </div>
  );
}
