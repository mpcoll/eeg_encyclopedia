/**
 * Real data: a gallery of labelled artifacts from raw ERP CORE recordings (P3 task, BioSemi, 256 Hz).
 * For each snippet: the traces (with the bipolar EOG), a scalp map at a chosen time or of band
 * power, the power spectrum of one channel, and notes on what to look for.
 */
import { useEffect, useMemo, useState } from 'react';
import { eogBipolar, loadErpcoreArtifacts, rereference, type ErpcoreArtifacts } from '../../../lib/data/erpcoreRaw';
import { bandpass, highpass } from '../../../lib/dsp/badChannels';
import { welch } from '../../../lib/dsp/spectrum';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { Checkbox, LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { splineMatrix, interpolate } from '../erp/ecTopo';
import StackedTraces from './bcStackedTraces';
import { agGalleryCode } from './code/artifactGallery';

type MapMode = 'cursor' | 'hf' | 'line';
/** Channel whose spectrum is shown first, and the default scalp map, per snippet. */
const DEFAULTS: Record<string, { ch: string; map: MapMode }> = {
  blink: { ch: 'FP1', map: 'cursor' },
  hsaccade: { ch: 'HEOG', map: 'cursor' },
  muscle: { ch: 'F8', map: 'hf' },
  line_noise: { ch: 'C4', map: 'line' },
  drift: { ch: 'Fz', map: 'cursor' },
  pop: { ch: 'P3', map: 'cursor' },
  movement: { ch: 'FP1', map: 'cursor' },
  electrode_failure: { ch: 'PO3', map: 'cursor' },
};
const SHORT: Record<string, string> = {
  blink: 'Blinks',
  hsaccade: 'Saccades',
  muscle: 'Muscle',
  line_noise: 'Line noise',
  drift: 'Drift',
  pop: 'Pop',
  movement: 'Movement',
  electrode_failure: 'Electrode failure',
};
const mneName = (n: string) => n.replace('FP', 'Fp');

/** µV with sign, switching to mV for large values (a failing electrode swings by hundreds of mV). */
function fmtUv(v: number): string {
  const sign = v >= 0 ? '+' : '−';
  const a = Math.abs(v);
  return a >= 1000 ? `${sign}${(a / 1000).toFixed(0)} mV` : `${sign}${a.toFixed(0)} µV`;
}

function rms(x: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / x.length);
}

export default function AGGallery() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [art, setArt] = useState<ErpcoreArtifacts | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [id, setId] = useState('blink');
  const [ref, setRef] = useState<'p9p10' | 'average'>('p9p10');
  const [hp, setHp] = useState(true);
  const [map, setMap] = useState<MapMode>('cursor');
  const [cursor, setCursor] = useState<number | null>(null);
  const [chSel, setChSel] = useState<string | null>(null);
  useEffect(() => {
    if (ready) loadErpcoreArtifacts().then(setArt, (e) => setError(String(e?.message ?? e)));
  }, [ready]);

  const W = useMemo(() => (art ? splineMatrix(art.meta.u as Vec3[], gridPoints()) : null), [art]);
  const snip = art?.snippets.find((s) => s.meta.id === id) ?? null;
  const proc = useMemo(() => {
    if (!art || !snip) return null;
    const fs = art.meta.sfreq;
    const chans = art.meta.channels;
    const scalpRef = rereference(snip.data, chans, ref);
    const { heog, veog } = eogBipolar(snip.data, chans);
    const f = (x: Float64Array) => (hp ? highpass(x, fs, 0, 0.1) : x);
    const byName = new Map<string, Float64Array>();
    chans.slice(0, 30).forEach((c, i) => byName.set(c, f(scalpRef[i])));
    byName.set('HEOG', f(heog));
    byName.set('VEOG', f(veog));
    return { fs, byName, scalp: chans.slice(0, 30).map((c) => byName.get(c)!) };
  }, [art, snip, ref, hp]);

  const selectSnippet = (v: string) => {
    setId(v);
    setMap(DEFAULTS[v]?.map ?? 'cursor');
    setCursor(null);
    setChSel(null);
  };

  const picker = (
    <div>
      <div className="demo-sub">Artifact</div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.3rem' }} role="group" aria-label="Artifact">
        {Object.keys(SHORT).map((k) => (
          <button
            key={k}
            type="button"
            className="demo-button"
            aria-pressed={k === id}
            onClick={() => selectSnippet(k)}
            style={k === id ? { borderColor: 'var(--accent)', color: 'var(--accent)', fontWeight: 600 } : undefined}
          >
            {SHORT[k]}
          </button>
        ))}
      </div>
      <div className="demo-controls">
        <Segmented
          label="Reference"
          options={[
            { value: 'p9p10', label: 'P9/P10' },
            { value: 'average', label: 'Average' },
          ]}
          value={ref}
          onChange={setRef}
        />
        <Segmented
          label="Scalp map"
          options={[
            { value: 'cursor', label: 'At the cursor' },
            { value: 'hf', label: '30–100 Hz power' },
            { value: 'line', label: '60 Hz power' },
          ]}
          value={map}
          onChange={setMap}
        />
      </div>
      <Checkbox label="0.1 Hz high-pass (display only)" checked={hp} onChange={setHp} />
    </div>
  );
  const code = <CodeBlock code={agGalleryCode({ id, ref, hp })} note="Downloads the participant's raw recording from OSF (about 67 MB)." />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!art || !snip || !proc || !W)
    return (
      <div>
        {picker}
        <p className="demo-readout">Loading the artifact gallery…</p>
        {code}
      </div>
    );

  const { fs, byName, scalp } = proc;
  const m = snip.meta;
  const show = m.show_channels;
  const def = DEFAULTS[id] ?? { ch: show[0], map: 'cursor' };
  const ch = chSel && show.includes(chSel) ? chSel : show.includes(def.ch) ? def.ch : show[0];
  const n = snip.times.length;
  const x0 = byName.get(def.ch) ?? byName.get(show[0])!;
  // Default cursor: largest deflection (largest one-sample jump for the pop) of the default channel,
  // ignoring 0.3 s at each end, where the display filter has edge effects.
  const m0 = Math.round(0.3 * fs);
  const score = (i: number) => (id === 'pop' ? Math.abs(x0[i] - x0[i - 1]) : Math.abs(x0[i]));
  let peak = m0;
  for (let i = m0 + 1; i < n - m0; i++) if (score(i) > score(peak)) peak = i;
  const tCur = cursor ?? snip.times[peak];
  const iCur = Math.min(n - 1, Math.max(0, Math.round(tCur * fs)));

  // Scalp map values at the 30 electrodes.
  let vals: number[];
  let unit: string;
  let mapTitle: string;
  if (map === 'cursor') {
    vals = scalp.map((x) => x[iCur]);
    unit = 'µV';
    mapTitle = `At ${(m.window_in_recording_s[0] + tCur).toFixed(2)} s`;
  } else {
    const band = map === 'hf' ? [29, 30, 100, 105] : [57, 58, 62, 63];
    const r = scalp.map((x) => rms(bandpass(x, fs, band[0], band[1], band[2], band[3])));
    const sorted = [...r].sort((a, b) => a - b);
    const med = (sorted[14] + sorted[15]) / 2;
    vals = r.map((v) => 20 * Math.log10(v / med));
    unit = 'dB';
    mapTitle = map === 'hf' ? '30–100 Hz RMS re median channel' : '57–63 Hz RMS re median channel';
  }
  const vmax = Math.max(...vals.map(Math.abs)) || 1;
  const peakEl = vals.reduce((bi, v, i) => (Math.abs(v) > Math.abs(vals[bi]) ? i : bi), 0);
  // A failing electrode swings by hundreds of mV: map it in mV so the colour bar reads ±100, not ±100000.
  const toMv = unit === 'µV' && vmax >= 1000;
  const mapValues = interpolate(W, toMv ? vals.map((v) => v / 1000) : vals);

  // Trace spacing: a bit more than the typical channel's 2nd–98th percentile range.
  const ranges = show
    .map((c) => {
      const s = Float64Array.from(byName.get(c)!).sort();
      return s[Math.floor(0.98 * (n - 1))] - s[Math.floor(0.02 * (n - 1))];
    })
    .sort((a, b) => a - b);
  const spacing = Math.max(30, Math.ceil((0.8 * ranges[ranges.length >> 1]) / 10) * 10);

  const nfft = Math.min(2 * fs, 2 ** Math.floor(Math.log2(n)));
  const p = welch(byName.get(ch)!, fs, { nFft: nfft, nPerSeg: nfft, nOverlap: nfft / 2, window: 'hann' });
  const keep = Array.from(p.freqs).map((_, i) => i).filter((i) => p.freqs[i] >= 0.5 && p.freqs[i] <= 100);
  const chIdx = show.indexOf(ch);
  const interp = (m.authors_interpolated ?? []).map(mneName);

  return (
    <div>
      {picker}
      <StackedTraces
        times={snip.times}
        traces={show.map((c) => ({ name: mneName(c), y: byName.get(c)!, highlight: c === ch, color: c === 'HEOG' || c === 'VEOG' ? 'var(--c-decide)' : c === ch ? 'var(--accent)' : undefined }))}
        spacing={spacing}
        rowHeight={show.length > 10 ? 22 : 30}
        xLabel="Time in the snippet (s)"
        title={`${m.label}: participant ${m.subject}, ${m.window_in_recording_s[0]}–${m.window_in_recording_s[1]} s of the recording`}
        vlines={map === 'cursor' ? [{ x: tCur, color: 'var(--c-pitfall)' }] : undefined}
        step={n > 4000 ? 2 : 1}
      />
      {map === 'cursor' && (
        <Slider label="Cursor (s)" value={Math.round(tCur * 100) / 100} min={0} max={Math.floor((n - 1) / fs * 100) / 100} step={0.01} format={(v) => `${v.toFixed(2)} s`} onChange={setCursor} />
      )}
      <div className="demo-pair">
        <HeadMap
          values={mapValues}
          vmax={toMv ? vmax / 1000 : vmax}
          unit={toMv ? 'mV' : unit}
          title={mapTitle}
          electrodes={art.meta.channels.slice(0, 30).map((c, i) => ({ name: mneName(c), u: art.meta.u[i] as Vec3, highlight: c === ch }))}
        />
        <div>
          <Slider label="Spectrum of" value={chIdx} min={0} max={show.length - 1} format={(i) => mneName(show[i])} onChange={(i) => setChSel(show[i])} />
          <LinePlot
            x={keep.map((i) => p.freqs[i])}
            width={400}
            height={230}
            xDomain={[0, 100]}
            xLabel="Frequency (Hz)"
            yLabel="dB re 1 µV²/Hz"
            series={[{ y: keep.map((i) => 10 * Math.log10(p.psd[i])), color: 'var(--accent)' }]}
          />
        </div>
      </div>
      <p className="demo-readout"><span>
        {map === 'cursor' ? (
          <>
            At the cursor, {mneName(ch)} reads <b>{fmtUv(byName.get(ch)![iCur])}</b>; the largest scalp value is at{' '}
            <b>{mneName(art.meta.channels[peakEl])}</b> ({fmtUv(vals[peakEl])}).
          </>
        ) : (
          <>
            Largest {map === 'hf' ? '30–100 Hz' : '57–63 Hz'} RMS: <b>{mneName(art.meta.channels[peakEl])}</b>, {vals[peakEl].toFixed(1)} dB above the median channel.
          </>
        )}
      </span></p>
      <p className="demo-readout"><span>
        <b>What to look for:</b> {m.why}
        {interp.length > 0 && !/interpolated/.test(m.why) && <> The ERP CORE authors interpolated {interp.join(' and ')} for this participant.</>}
      </span></p>
      <p className="demo-note">
        Real recordings, labelled by eye. The EOG traces are bipolar: HEOG = left − right outer canthus, VEOG = below the right eye − Fp2. Not in
        this gallery, because no clear example was found in the 11 recordings scanned: a heartbeat artifact, vertical saccades and drifts known to
        come from sweat. The simulated mixer below includes a heartbeat and a sweat-like drift.
      </p>
      {code}
    </div>
  );
}
