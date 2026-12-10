/** 3 s of a raw BioSemi recording written to EDF (16-bit) or BDF (24-bit) as MNE does, and read back. */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg } from './designPlots';
import { loadEdfSegment, type EdfSegment } from '../../../lib/data/fbData';
import { errorStats, exportRoundTrip, type EdfFormat, type PhysicalRange } from '../../../lib/dsp/edfQuant';
import { exportCode, type RangeMode } from './code/formatsBids';

const CHANNELS = ['FP1', 'Cz', 'Oz', 'HEOG_left'] as const;
type Ch = (typeof CHANNELS)[number];
const ZOOM_START = 1.1; // s into the segment
const ZOOM_LEN = 0.06;

const fmtUv = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : Math.abs(v) >= 0.01 ? v.toFixed(3) : v.toExponential(1));

export default function FBQuantize() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [seg, setSeg] = useState<EdfSegment | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (ready) loadEdfSegment().then(setSeg, (e) => setError(String(e?.message ?? e)));
  }, [ready]);

  const [removeDc, setRemoveDc] = useState(false);
  const [fmt, setFmt] = useState<EdfFormat>('EDF');
  const [range, setRange] = useState<RangeMode>('auto');
  const [fixed, setFixed] = useState(3200);
  const [ch, setCh] = useState<Ch>('FP1');

  const data = useMemo(() => {
    if (!seg) return null;
    if (!removeDc) return seg.data;
    return seg.data.map((x) => {
      let m = 0;
      for (let i = 0; i < x.length; i++) m += x[i];
      m /= x.length;
      return Float64Array.from(x, (v) => v - m);
    });
  }, [seg, removeDc]);

  const res = useMemo(() => {
    if (!seg || !data) return null;
    const pr: PhysicalRange = range === 'fixed' ? [-fixed, fixed] : range;
    const q = exportRoundTrip(data, seg.channel_types, pr, fmt);
    const stats = q.map((qq, i) => errorStats(data[i], qq.decoded));
    return { q, stats };
  }, [seg, data, fmt, range, fixed]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg<'rec' | 'dc'>
        label="Data"
        options={[
          { value: 'rec', label: 'As recorded (DC offsets of up to 23 mV)' },
          { value: 'dc', label: 'Offsets removed first' },
        ]}
        value={removeDc ? 'dc' : 'rec'}
        onChange={(v) => setRemoveDc(v === 'dc')}
      />
      <WrapSeg<EdfFormat>
        label="Format"
        options={[
          { value: 'EDF', label: 'EDF (16-bit)' },
          { value: 'BDF', label: 'BDF (24-bit)' },
        ]}
        value={fmt}
        onChange={setFmt}
      />
      <WrapSeg<RangeMode>
        label="physical_range"
        options={[
          { value: 'auto', label: "'auto' (per channel type, default)" },
          { value: 'channelwise', label: "'channelwise'" },
          { value: 'fixed', label: 'fixed ± value' },
        ]}
        value={range}
        onChange={setRange}
      />
      {range === 'fixed' && <Slider label="Fixed range ±" value={fixed} min={200} max={30000} step={100} unit=" µV" onChange={setFixed} />}
      <WrapSeg<Ch> label="Channel shown" options={CHANNELS.map((c) => ({ value: c, label: c }))} value={ch} onChange={setCh} />
    </div>
  );

  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!seg || !data || !res) return <div>{controls}<p className="demo-readout">Loading 3 s of a raw recording…</p></div>;

  const i = seg.channels.indexOf(ch);
  const x = data[i];
  const qq = res.q[i];
  const st = res.stats[i];
  const n = seg.n_times;
  let mean = 0;
  for (let k = 0; k < n; k++) mean += x[k];
  mean /= n;
  const t = Array.from({ length: n }, (_, k) => k / seg.sfreq);
  const orig = Array.from(x, (v) => v - mean);
  const dec = Array.from(qq.decoded, (v) => v - mean);
  const k0 = Math.round(ZOOM_START * seg.sfreq);
  const k1 = k0 + Math.round(ZOOM_LEN * seg.sfreq);
  const tz = t.slice(k0, k1).map((v) => v * 1000);
  const oz = orig.slice(k0, k1);
  const dz = dec.slice(k0, k1);
  const lo = Math.min(...oz, ...dz);
  const hi = Math.max(...oz, ...dz);
  const pad = Math.max(0.4, 0.15 * (hi - lo));
  const totalClipped = res.q.reduce((a, b) => a + b.nClipped, 0);
  let worst = 0;
  res.stats.forEach((s, j) => {
    if (s.maxAbs > res.stats[worst].maxAbs) worst = j;
  });
  const clippedChannels = res.q.filter((b) => b.nClipped > 0).length;

  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        {ch}, 3 s (channel mean subtracted for display): original and read back from the {fmt} file
      </div>
      <LinePlot
        x={t}
        series={[
          { y: orig, label: 'original', color: 'var(--text-muted)' },
          { y: dec, label: `read back from ${fmt}`, color: 'var(--accent)', dashed: true },
        ]}
        xLabel="Time (s)"
        yLabel="µV"
        height={220}
        spans={[{ x0: ZOOM_START, x1: ZOOM_START + ZOOM_LEN, label: 'zoom', color: 'var(--c-decide)' }]}
      />
      <div className="demo-panel-title">Zoom: 60 ms, every sample</div>
      <LinePlot
        x={tz}
        series={[
          { y: oz, label: 'original (31.25 nV steps)', color: 'var(--text-muted)' },
          { y: dz, label: `read back from ${fmt}`, color: 'var(--accent)' },
        ]}
        dots={tz.map((tt, k) => ({ x: tt, y: dz[k], color: 'var(--accent)' }))}
        xLabel="Time (ms)"
        yLabel="µV"
        height={200}
        yDomain={[lo - pad, hi + pad]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>original (BioSemi, 31.25 nV per step)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>read back from the {fmt} file</span>
      </div>
      <p className="demo-readout">
        <span>
          {ch}: physical range written <b>{qq.pmin} to {qq.pmax} µV</b>, step <b>{fmtUv(qq.step)} µV</b>
        </span>
        <span>
          error: RMS <b>{fmtUv(st.rms)} µV</b>, max <b>{fmtUv(st.maxAbs)} µV</b>
          {qq.nClipped > 0 && (
            <>
              , <b>{((100 * qq.nClipped) / n).toFixed(0)}% of samples clipped</b>
            </>
          )}
        </span>
        <span>
          all 33 channels: worst max error {fmtUv(res.stats[worst].maxAbs)} µV ({seg.channels[worst]})
          {totalClipped > 0 ? `; ${clippedChannels} channel${clippedChannels > 1 ? 's' : ''} clipped` : '; nothing clipped'}
        </span>
      </p>
      <p className="demo-note">
        Real data: ERP CORE participant 13, P3 task, {seg.window_in_recording_s[0]}–{seg.window_in_recording_s[1]} s (two blinks), BioSemi
        ActiveTwo at 1024 Hz, recorded single-ended without a high-pass filter, so every channel sits on its own DC offset (−23.3 to +15.5 mV here).
        The file is written as MNE-Python 1.13’s export_raw writes it (digital range ±32767 for EDF and ±8388607 for BDF, physical range rounded
        outward to the 8 characters of the header field, rounding to the nearest integer) and read back as read_raw_edf/read_raw_bdf read it; the
        numbers match MNE’s to 10⁻⁶ µV (tested). A fixed range clips the data to it, as MNE does (with a warning).
      </p>
      <CodeBlock title="Export with MNE and read it back" code={exportCode({ removeDc, fmt, range, fixed, channel: ch })} />
    </div>
  );
}
