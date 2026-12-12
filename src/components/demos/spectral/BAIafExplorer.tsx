/**
 * Individual alpha frequency on real resting-state EEG (20 participants, eyes open and closed):
 * peak alpha frequency vs centre of gravity, with the Welch window, search range, smoothing, channel
 * and removal of the aperiodic background as controls.
 */
import { useMemo, useState } from 'react';
import { welch } from '../../../lib/dsp/spectrum';
import { type RestCondition } from '../../../lib/data/eegbciRest';
import { useEegbciRest } from '../../../lib/data/useEegbciRest';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { estimateIaf, fitAperiodic, median, savgol, type IafEstimate } from './baDsp';
import { channelPicks, fitExclusion, iafExplorerCode, sgParams, type BAChannel } from './code/bandsAlpha';

const SEGMENTS = [2, 4, 8];
const PAF_C = 'var(--accent)';
const COG_C = 'var(--c-pitfall)';
const NOPEAK_C = 'var(--text-muted)';

export default function BAIafExplorer() {
  const [cond, setCond] = useState<RestCondition>('closed');
  const [channel, setChannel] = useState<BAChannel>('O1O2');
  const [segIdx, setSegIdx] = useState(1);
  const [lo, setLo] = useState(7);
  const [hi, setHi] = useState(13);
  const [smooth, setSmooth] = useState(false);
  const [detrend, setDetrend] = useState(false);
  const [subject, setSubject] = useState(1);

  // Only the files of the chosen electrodes are fetched; while others load, the last ones stay (dimmed).
  const rest = useEegbciRest(channelPicks(channel));
  const data = rest.data;
  const error = rest.error;
  const shownCh: BAChannel = rest.channels ? (rest.channels.length === 2 ? 'O1O2' : (rest.channels[0] as BAChannel)) : channel;

  const segSec = SEGMENTS[segIdx];
  const range: [number, number] = [lo, Math.max(hi, lo + 1)];

  const res = useMemo(() => {
    if (!data) return null;
    const sfreq = data.meta.sfreq;
    const n = Math.round(segSec * sfreq);
    const sg = sgParams(segSec);
    const picks = channelPicks(shownCh);
    const per = data.meta.subjects.map((_, s) => {
      let freqs: Float64Array | null = null;
      let p: Float64Array | null = null;
      for (const ch of picks) {
        const r = welch(data.data[cond][s][ch], sfreq, { nFft: n, nPerSeg: n, nOverlap: n / 2, window: 'hann', fmin: 1, fmax: 40 });
        freqs = r.freqs;
        if (!p) p = new Float64Array(r.psd.length);
        for (let k = 0; k < p.length; k++) p[k] += r.psd[k] / picks.length;
      }
      const raw = p!;
      let used = smooth ? savgol(raw, sg.frame, sg.order) : raw;
      let fitLine: Float64Array | null = null;
      if (detrend) {
        const fit = fitAperiodic(freqs!, used, [2, 40], fitExclusion(range));
        fitLine = fit.line;
        used = Float64Array.from(used, (v, k) => v - fit.line[k]);
      }
      const est: IafEstimate = estimateIaf(freqs!, used, range);
      return { freqs: freqs!, raw, smoothed: smooth ? savgol(raw, sg.frame, sg.order) : null, fitLine, est };
    });
    const withPeak = per.filter((r) => r.est.hasPeak);
    const pafs = withPeak.map((r) => r.est.paf);
    const cogs = per.map((r) => r.est.cog).filter(Number.isFinite);
    const diffs = withPeak.map((r) => Math.abs(r.est.paf - r.est.cog)).filter(Number.isFinite);
    return {
      per,
      binHz: sfreq / n,
      sg,
      nPeak: withPeak.length,
      nCog: cogs.length,
      pafMed: median(pafs),
      pafMin: Math.min(...pafs),
      pafMax: Math.max(...pafs),
      cogMed: median(cogs),
      cogMin: Math.min(...cogs),
      cogMax: Math.max(...cogs),
      diffMed: median(diffs),
    };
  }, [data, cond, shownCh, segSec, lo, hi, smooth, detrend]);

  const code = <CodeBlock code={iafExplorerCode({ cond, channel, segSec, range, smooth, detrend })} />;

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<RestCondition>
          label="Recording"
          value={cond}
          onChange={setCond}
          options={[
            { value: 'closed', label: 'Eyes closed' },
            { value: 'open', label: 'Eyes open' },
          ]}
        />
        <Segmented<BAChannel>
          label="Channel"
          value={channel}
          onChange={setChannel}
          options={[
            { value: 'O1O2', label: 'Mean of O1, O2' },
            { value: 'O1', label: 'O1' },
            { value: 'O2', label: 'O2' },
            { value: 'Pz', label: 'Pz' },
          ]}
        />
        <Segmented<string>
          label="Welch window"
          value={String(segIdx)}
          onChange={(v) => setSegIdx(Number(v))}
          options={SEGMENTS.map((s, i) => ({ value: String(i), label: `${s} s` }))}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Search from" value={lo} min={5} max={9} step={0.5} unit="Hz" onChange={(v) => setLo(Math.min(v, hi - 1))} />
        <Slider label="Search to" value={hi} min={11} max={15} step={0.5} unit="Hz" onChange={(v) => setHi(Math.max(v, lo + 1))} />
      </div>
      <div className="demo-controls">
        <Checkbox label="Savitzky–Golay smoothing" checked={smooth} onChange={setSmooth} />
        <Checkbox label="Remove the 1/f background first" checked={detrend} onChange={setDetrend} />
        <Slider label="Participant" value={subject} min={1} max={20} step={1} onChange={setSubject} />
      </div>
    </>
  );

  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the data…</p>
        {code}
      </div>
    );

  const r = res.per[subject - 1];
  const db = (v: ArrayLike<number>) => Array.from(v, (p) => 10 * Math.log10(p));
  const series: { y: number[]; color?: string; dashed?: boolean }[] = [{ y: db(r.raw), color: smooth ? 'var(--text-muted)' : 'var(--text)' }];
  if (r.smoothed) series.push({ y: db(r.smoothed), color: 'var(--text)' });
  if (r.fitLine) series.push({ y: db(r.fitLine), color: 'var(--c-decide)', dashed: true });
  const freqs = Array.from(r.freqs);
  const yAll = series.flatMap((s) => s.y.filter((_, k) => freqs[k] <= 30));
  const yDomain: [number, number] = [Math.floor(Math.min(...yAll) / 5) * 5, Math.ceil(Math.max(...yAll) / 5) * 5];
  const subjects = res.per.map((_, i) => i + 1);
  const label = shownCh === 'O1O2' ? 'mean of O1 and O2' : shownCh;

  return (
    <div>
      {controls}
      <div style={{ opacity: rest.busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={rest.busy}>
        <div className="demo-panel-title">
          Participant {subject}, {cond === 'closed' ? 'eyes closed' : 'eyes open'}, {label}
        </div>
        <LinePlot
          x={freqs}
          xDomain={[1, 30]}
          yDomain={yDomain}
          height={260}
          xLabel="Frequency (Hz)"
          yLabel="dB re 1 µV²/Hz"
          spans={[{ x0: range[0], x1: range[1], color: 'var(--text-muted)' }]}
          vlines={[
            { x: r.est.paf, color: r.est.hasPeak ? PAF_C : NOPEAK_C },
            { x: r.est.cog, color: COG_C },
          ].filter((v) => Number.isFinite(v.x))}
          series={series}
        />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: smooth ? 'var(--text-muted)' : 'var(--text)' }}>Welch spectrum</span>
          {smooth && <span style={{ ['--sw' as string]: 'var(--text)' }}>smoothed</span>}
          {detrend && <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>1/f fit (subtracted before estimating)</span>}
          <span style={{ ['--sw' as string]: r.est.hasPeak ? PAF_C : NOPEAK_C }}>{r.est.hasPeak ? 'PAF' : 'maximum on the edge (no peak)'}</span>
          <span style={{ ['--sw' as string]: COG_C }}>CoG</span>
          <span style={{ ['--sw' as string]: 'color-mix(in srgb, var(--text-muted) 30%, transparent)' }}>search range</span>
        </div>
        <div className="demo-readout">
          <span>
            PAF <b>{r.est.hasPeak ? `${fmt(r.est.paf, 3)} Hz` : 'none'}</b>
            {!r.est.hasPeak && ` (the maximum sits on the ${fmt(r.est.paf, 3)} Hz edge)`}
          </span>
          <span>CoG <b>{Number.isFinite(r.est.cog) ? `${fmt(r.est.cog, 3)} Hz` : 'undefined (no power above the 1/f fit)'}</b></span>
          <span>bins every <b>{fmt(res.binHz, 2)}</b> Hz</span>
          {smooth && (
            <span>
              smoothing frame <b>{res.sg.frame}</b> bins, order <b>{res.sg.order}</b>
            </span>
          )}
        </div>
        <div className="demo-panel-title">All 20 participants</div>
        <LinePlot
          x={subjects}
          xDomain={[0.5, 20.5]}
          yDomain={[range[0] - 0.5, range[1] + 0.5]}
          height={220}
          xLabel="Participant"
          yLabel="Frequency (Hz)"
          series={[]}
          vlines={[{ x: subject, color: 'var(--text-muted)' }]}
          dots={[
            ...res.per.map((p, i) => ({ x: i + 1 - 0.15, y: p.est.cog, color: COG_C })),
            ...res.per.map((p, i) => ({ x: i + 1 + 0.15, y: p.est.paf, color: p.est.hasPeak ? PAF_C : NOPEAK_C })),
          ].filter((d) => Number.isFinite(d.y))}
        />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: PAF_C }}>PAF</span>
          <span style={{ ['--sw' as string]: NOPEAK_C }}>no peak in the range (maximum on its edge)</span>
          <span style={{ ['--sw' as string]: COG_C }}>CoG</span>
        </div>
        <div className="demo-readout">
          <span>
            PAF found for <b>{res.nPeak}</b> of 20
            {res.nPeak > 0 && (
              <>
                : median <b>{fmt(res.pafMed, 3)}</b> Hz, range {fmt(res.pafMin, 3)}–{fmt(res.pafMax, 3)}
              </>
            )}
          </span>
          <span>
            CoG {res.nCog < 20 && <>defined for <b>{res.nCog}</b> of 20: </>}median <b>{fmt(res.cogMed, 3)}</b> Hz, range {fmt(res.cogMin, 3)}–{fmt(res.cogMax, 3)}
          </span>
          {res.nPeak > 0 && (
            <span>
              median |PAF − CoG| <b>{fmt(res.diffMed, 2)}</b> Hz
            </span>
          )}
        </div>
      </div>
      {code}
    </div>
  );
}
