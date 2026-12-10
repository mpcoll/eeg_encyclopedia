/**
 * The power spectrum of every channel as a first quality check: Welch spectra of the 30 scalp
 * channels of a real ERP CORE excerpt, with the channels whose power in a band exceeds the median
 * channel's by more than 10 dB flagged, and a scalp map of the selected band.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreRaw, rereference, ERPCORE_SCALP, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { Checkbox, LinePlot, Segmented, Slider } from '../ui';
import HeadMap from '../foundations/HeadMap';
import CodeBlock from '../CodeBlock';
import { II_BANDS, II_FLAG_DB, bandTable, channelSpectra, interpolate, maskedSpline, type IIBand } from './iiShared';
import { channelSpectraCode } from './code/importInspection';
import type { IIRecording } from './IIRawBrowser';

export default function IIChannelSpectra() {
  const [rec, setRec] = useState<IIRecording>('badchan');
  const [ref, setRef] = useState<'p9p10' | 'average'>('p9p10');
  const [band, setBand] = useState<IIBand>('line');
  const [hi, setHi] = useState(0);
  const [logF, setLogF] = useState(false);
  const [raws, setRaws] = useState<Partial<Record<IIRecording, ErpcoreRaw>>>({});
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (raws[rec]) return;
    loadErpcoreRaw(rec).then((r) => setRaws((o) => ({ ...o, [rec]: r })), (e) => setError(String(e?.message ?? e)));
  }, [rec, raws]);
  const raw = raws[rec];

  const W = useMemo(() => (raw?.meta.u ? maskedSpline(raw.meta.u as Vec3[]) : null), [raw]);

  const result = useMemo(() => {
    if (!raw) return null;
    const ch = raw.meta.channels;
    const reref = rereference(raw.data, ch, ref);
    const data = ERPCORE_SCALP.map((c) => reref[ch.indexOf(c)]);
    const { freqs, psd } = channelSpectra(data, raw.meta.sfreq);
    const table = bandTable(freqs, psd);
    const flagged = new Set<number>();
    for (const b of II_BANDS) table[b.id].rel.forEach((r, i) => r > II_FLAG_DB && flagged.add(i));
    return { freqs, db: psd.map((p) => Array.from(p, (v) => 10 * Math.log10(v))), table, flagged };
  }, [raw, ref]);

  // start on the channel that stands out most in the selected band
  useEffect(() => {
    if (!result) return;
    const rel = result.table[band].rel;
    setHi(rel.indexOf(Math.max(...rel)));
  }, [result, band]);

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Recording"
        options={[
          { value: 'typical', label: 'Participant 13' },
          { value: 'badchan', label: 'Participant 31' },
        ]}
        value={rec}
        onChange={setRec}
      />
      <Segmented
        label="Reference"
        options={[
          { value: 'p9p10', label: 'P9/P10' },
          { value: 'average', label: 'Average' },
        ]}
        value={ref}
        onChange={setRef}
      />
      <Segmented label="Band" options={II_BANDS.map((b) => ({ value: b.id, label: b.short }))} value={band} onChange={setBand} />
      <Slider label="Highlight" value={hi} min={0} max={ERPCORE_SCALP.length - 1} step={1} format={(i) => ERPCORE_SCALP[i]} onChange={setHi} />
      <Checkbox label="Logarithmic frequency axis" checked={logF} onChange={setLogF} />
    </div>
  );
  const code = <CodeBlock code={channelSpectraCode({ recording: rec, ref })} note="Downloads the participant’s raw ERP CORE recording from OSF (about 50 MB) and cuts the demo’s excerpt from it." />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!raw || !result || !W)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the ERP CORE recording…</p>
      </div>
    );
  const b = II_BANDS.find((x) => x.id === band)!;
  const rel = result.table[band].rel;
  const vmax = Math.max(II_FLAG_DB, ...rel.map(Math.abs));
  const order = rel.map((r, i) => ({ r, i })).sort((p, q) => q.r - p.r);
  const series = result.db.map((y, i) => ({
    y,
    color: i === hi ? 'var(--accent)' : result.flagged.has(i) ? 'var(--c-pitfall)' : 'var(--text-muted)',
  }));
  // draw the highlighted channel last
  const ordered = [...series.filter((_, i) => i !== hi), series[hi]];
  const sign = (v: number) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(1);
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <LinePlot
          width={420}
          x={result.freqs}
          xDomain={logF ? [0.25, 128] : [0, 128]}
          xLog={logF}
          yDomain={[-35, 35]}
          height={280}
          xLabel="Frequency (Hz)"
          yLabel="dB re 1 µV²/Hz"
          title={`Participant ${raw.meta.subject}: 30 scalp channels`}
          series={ordered}
          spans={[{ x0: b.lo, x1: b.hi, color: 'var(--c-decide)' }]}
        />
        <HeadMap
          values={interpolate(W, rel)}
          vmax={vmax}
          unit="dB"
          title={`${b.label}: dB vs the median channel`}
          electrodes={ERPCORE_SCALP.map((name, i) => ({ u: raw.meta.u![i] as Vec3, name, highlight: i === hi || rel[i] > II_FLAG_DB }))}
        />
      </div>
      <div className="demo-readout">
        <span>
          {b.label}, highest: {order.slice(0, 3).map((o, k) => (
            <span key={o.i}>
              {k ? ', ' : ''}
              <b>{ERPCORE_SCALP[o.i]}</b> {sign(o.r)} dB
            </span>
          ))}
        </span>
        <span>
          flagged in any band (more than {II_FLAG_DB} dB above the median channel):{' '}
          <b>{result.flagged.size ? [...result.flagged].map((i) => ERPCORE_SCALP[i]).join(', ') : 'none'}</b>
        </span>
        <span>
          highlighted, {ERPCORE_SCALP[hi]}: {II_BANDS.map((x, k) => `${k ? ', ' : ''}${x.label.split(',')[0].toLowerCase()} ${sign(result.table[x.id].rel[hi])} dB`).join('')}
        </span>
        <span>authors interpolated: {raw.meta.authors_interpolated?.length ? raw.meta.authors_interpolated.join(', ') : 'none'}</span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE P3 task, 150 s of each recording at 256 Hz. Welch spectra with 4 s segments. Grey: channels within {II_FLAG_DB} dB of the median channel in
        every band; red: flagged channels; blue: the highlighted channel. The map shows each channel’s power in the selected band relative to the median channel.
      </p>
      {code}
    </div>
  );
}
