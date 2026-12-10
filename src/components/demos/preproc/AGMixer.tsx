/**
 * Simulated: switch artifacts on and off in a 10 s recording and see where each one shows up, in the
 * traces and in the power spectrum of one channel (preprocessing/artifact-gallery).
 */
import { useEffect, useMemo, useState } from 'react';
import { welch } from '../../../lib/dsp/spectrum';
import { Checkbox, LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import StackedTraces from './bcStackedTraces';
import { AG_CHANNELS, AG_SFREQ, ARTIFACTS, type ArtifactId, mix, simulateArtifacts } from './agSim';
import { agMixerCode } from './code/artifactGallery';

const BANDS: { name: string; lo: number; hi: number; hiIncl: boolean }[] = [
  { name: 'delta', lo: 0.1, hi: 4, hiIncl: false },
  { name: 'theta', lo: 4, hi: 8, hiIncl: false },
  { name: 'alpha', lo: 8, hi: 13, hiIncl: false },
  { name: 'beta', lo: 13, hi: 30, hiIncl: true },
  { name: 'gamma', lo: 30, hi: 80, hiIncl: true },
];
const FMAX = 100;

function psd(x: ArrayLike<number>) {
  const n = 2 * AG_SFREQ;
  return welch(x, AG_SFREQ, { nFft: n, nPerSeg: n, nOverlap: n / 2, window: 'hann' });
}

/** Mean PSD in a band (lower edge included; upper edge included only for beta and gamma, as COBIDAS). */
function bandPower(freqs: ArrayLike<number>, p: ArrayLike<number>, b: (typeof BANDS)[number]) {
  let s = 0;
  let k = 0;
  for (let i = 0; i < freqs.length; i++) {
    const f = freqs[i];
    if (f >= b.lo && (b.hiIncl ? f <= b.hi : f < b.hi)) {
      s += p[i];
      k++;
    }
  }
  return s / k;
}

export default function AGMixer() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [on, setOn] = useState<Set<ArtifactId>>(new Set(['blink', 'muscle', 'line']));
  const [line, setLine] = useState<'50' | '60'>('60');
  const [ch, setCh] = useState(5); // T7
  const sim = useMemo(() => (ready ? simulateArtifacts(Number(line) as 50 | 60) : null), [ready, line]);
  const data = useMemo(() => (sim ? mix(sim, on) : null), [sim, on]);
  const spectra = useMemo(() => {
    if (!sim || !data) return null;
    const clean = psd(sim.background[ch]);
    const dirty = psd(data[ch]);
    return { freqs: clean.freqs, clean: clean.psd, dirty: dirty.psd };
  }, [sim, data, ch]);

  const toggle = (id: ArtifactId, v: boolean) =>
    setOn((s) => {
      const n = new Set(s);
      if (v) n.add(id);
      else n.delete(id);
      return n;
    });

  const controls = (
    <div>
      <div className="demo-sub">Artifacts</div>
      <div>
        {ARTIFACTS.map((a) => (
          <Checkbox key={a.id} label={a.label} checked={on.has(a.id)} onChange={(v) => toggle(a.id, v)} />
        ))}
      </div>
      <div className="demo-controls">
        <Slider label="Channel for the spectrum" value={ch} min={0} max={AG_CHANNELS.length - 1} format={(i) => AG_CHANNELS[i]} onChange={setCh} />
        <Segmented
          label="Mains frequency"
          options={[
            { value: '50', label: '50 Hz' },
            { value: '60', label: '60 Hz' },
          ]}
          value={line}
          onChange={setLine}
        />
      </div>
    </div>
  );
  const code = <CodeBlock code={agMixerCode({ on: ARTIFACTS.map((a) => a.id).filter((id) => on.has(id)), line: Number(line), channel: AG_CHANNELS[ch] })} />;
  if (!sim || !data || !spectra)
    return (
      <div>
        {controls}
        <p className="demo-readout">Simulating…</p>
        {code}
      </div>
    );

  const { freqs, clean, dirty } = spectra;
  const keep = Array.from(freqs, (_, i) => i).filter((i) => freqs[i] >= 0.5 && freqs[i] <= FMAX);
  const fx = keep.map((i) => freqs[i]);
  const db = (p: ArrayLike<number>) => keep.map((i) => 10 * Math.log10(p[i]));
  const changes = BANDS.map((b) => ({ name: b.name, d: 10 * Math.log10(bandPower(freqs, dirty, b) / bandPower(freqs, clean, b)) }));

  return (
    <div>
      {controls}
      <StackedTraces
        times={sim.times}
        traces={AG_CHANNELS.map((name, c) => ({ name, y: data[c], highlight: c === ch, color: c === ch ? 'var(--accent)' : undefined }))}
        spacing={90}
        rowHeight={30}
        xLabel="Time (s)"
        title="Simulated recording (common reference at the mastoids)"
      />
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>Power spectrum at {AG_CHANNELS[ch]}</div>
      <LinePlot
        x={fx}
        height={230}
        xDomain={[0, FMAX]}
        yDomain={[-30, 40]}
        xLabel="Frequency (Hz)"
        yLabel="dB re 1 µV²/Hz"
        series={[
          { y: db(clean), color: 'var(--text-muted)', dashed: true },
          { y: db(dirty), color: 'var(--accent)' },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>background EEG only (dashed)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>with the selected artifacts</span>
      </div>
      <p className="demo-readout"><span>
        Change in band power at {AG_CHANNELS[ch]}:{' '}
        {changes.map((c, i) => (
          <span key={c.name}>
            {c.name} <b>{c.d >= 0 ? "+" : ""}{c.d.toFixed(1)} dB</b>
            {i < changes.length - 1 ? ' · ' : ''}
          </span>
        ))}
      </span></p>
      {code}
    </div>
  );
}
