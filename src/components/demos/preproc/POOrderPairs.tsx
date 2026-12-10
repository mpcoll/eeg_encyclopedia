/**
 * Swap two steps (preprocessing/pipeline-order), on real ERP CORE raw data:
 *  - high-pass before or after epoching (the filter needs data outside a short epoch);
 *  - average reference before or after removing bad channels (a bad channel leaks into all);
 *  - low-pass each epoch then average, or average then low-pass (linear steps commute).
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreArtifacts, loadErpcoreRaw, rereference, type ErpcoreRaw, type ErpcoreArtifactSnippet } from '../../../lib/data/erpcoreRaw';
import { mneFilter } from '../../../lib/dsp/pipelineFilter';
import { averageOf, baselineCorrect, cutEpochs, windowMean } from '../../../lib/dsp/epochBaseline';
import { orderPairsCode } from './code/pipelineOrder';

const num = (v: number, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
type Swap = 'filter' | 'reference' | 'linear';
type BadSource = 'line' | 'failure';
const SHIFT = 7; // samples: the authors' 26 ms monitor delay at 256 Hz
const FS = 256;

export function stimEpochs(raw: ErpcoreRaw, x: ArrayLike<number>, perEpoch?: (e: Float64Array) => Float64Array) {
  const stim = raw.meta.events.filter((e) => e.type === 'rare' || e.type === 'frequent');
  const cut = cutEpochs(x, FS, stim.map((e) => e.sample + SHIFT), -0.2, 0.8);
  const eps = cut.epochs.map((e) => baselineCorrect(perEpoch ? perEpoch(e) : e, cut.times, -0.2, 0));
  const rare = averageOf(eps.filter((_, j) => stim[cut.kept[j]].type === 'rare'));
  const freq = averageOf(eps.filter((_, j) => stim[cut.kept[j]].type === 'frequent'));
  return { times: cut.times, rare, freq, diff: rare.map((v, i) => v - freq[i]) };
}

export function bandRms(x: ArrayLike<number>, lo: number, hi: number): number {
  const y = mneFilter(x, FS, lo, hi);
  let s = 0;
  for (const v of y) s += v * v;
  return Math.sqrt(s / y.length);
}

export function sd(x: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < x.length; i++) m += x[i] / x.length;
  let s = 0;
  for (let i = 0; i < x.length; i++) s += (x[i] - m) ** 2;
  return Math.sqrt(s / (x.length - 1));
}

const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

/** Average reference with and without the bad channels, plus the recorded P9/P10 reference. */
export function referenceOrders(data: Float64Array[], channels: string[], bad: string[]) {
  const scalp = channels.slice(0, 30);
  const good = scalp.filter((c) => !bad.includes(c));
  return {
    good,
    p9p10: rereference(data, channels, 'p9p10'),
    withBad: rereference(data, channels, 'average', scalp),
    withoutBad: rereference(data, channels, 'average', good),
  };
}

export default function POOrderPairs() {
  const [swap, setSwap] = useState<Swap>('filter');
  const [hp, setHp] = useState<'0.1' | '1'>('0.1');
  const [src, setSrc] = useState<BadSource>('line');
  const [typical, setTypical] = useState<ErpcoreRaw | null>(null);
  const [badchan, setBadchan] = useState<ErpcoreRaw | null>(null);
  const [failure, setFailure] = useState<{ snip: ErpcoreArtifactSnippet; channels: string[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if ((swap === 'filter' || swap === 'linear') && !typical) loadErpcoreRaw('typical').then(setTypical, (e) => setError(String(e)));
    if (swap === 'reference' && src === 'line' && !badchan) loadErpcoreRaw('badchan').then(setBadchan, (e) => setError(String(e)));
    if (swap === 'reference' && src === 'failure' && !failure)
      loadErpcoreArtifacts().then(
        (a) => {
          const snip = a.snippets.find((s) => s.meta.id === 'electrode_failure');
          if (snip) setFailure({ snip, channels: a.meta.channels });
          else setError('electrode-failure snippet not found');
        },
        (e) => setError(String(e)),
      );
  }, [swap, src, typical, badchan, failure]);

  const pz = useMemo(() => (typical ? rereference(typical.data, typical.meta.channels, 'p9p10')[typical.meta.channels.indexOf('Pz')] : null), [typical]);

  const filterRes = useMemo(() => {
    if (swap !== 'filter' || !typical || !pz) return null;
    const l = Number(hp);
    const before = stimEpochs(typical, mneFilter(pz, FS, l, 30));
    const after = stimEpochs(typical, pz, (e) => mneFilter(e, FS, l, 30, 'edge')); // Epochs.filter pads with 'edge'
    const p3 = (r: typeof before) => windowMean(r.diff, r.times, 0.3, 0.6);
    let maxD = 0;
    before.diff.forEach((v, i) => (maxD = Math.max(maxD, Math.abs(v - after.diff[i]))));
    return { before, after, p3b: p3(before), p3a: p3(after), maxD };
  }, [swap, typical, pz, hp]);

  const linearRes = useMemo(() => {
    if (swap !== 'linear' || !typical || !pz) return null;
    const a = stimEpochs(typical, pz, (e) => mneFilter(e, FS, null, 30, 'edge')); // low-pass each epoch, then average
    const raw = stimEpochs(typical, pz); // average first ...
    const b = baselineCorrect(mneFilter(raw.diff, FS, null, 30, 'edge'), raw.times, -0.2, 0); // ... then low-pass
    let maxD = 0;
    a.diff.forEach((v, i) => (maxD = Math.max(maxD, Math.abs(v - b[i]))));
    return { times: a.times, a: a.diff, b, maxD, p3: windowMean(a.diff, a.times, 0.3, 0.6) };
  }, [swap, typical, pz]);

  const refRes = useMemo(() => {
    if (swap !== 'reference') return null;
    if (src === 'line') {
      if (!badchan) return null;
      const ch = badchan.meta.channels;
      const r = referenceOrders(badchan.data, ch, ['F3', 'C4']);
      const show = 'Cz';
      const i0 = 100 * FS;
      const seg = (x: Float64Array) => Array.from(x.subarray(i0, i0 + FS / 2));
      const rms = (d: Float64Array[]) => ({
        at: bandRms(d[ch.indexOf(show)], 55, 65),
        med: median(r.good.map((c) => bandRms(d[ch.indexOf(c)], 55, 65))),
      });
      return {
        kind: 'line' as const,
        show,
        t: seg(badchan.times),
        traces: { p9p10: seg(r.p9p10[ch.indexOf(show)]), withBad: seg(r.withBad[ch.indexOf(show)]), withoutBad: seg(r.withoutBad[ch.indexOf(show)]) },
        stats: { p9p10: rms(r.p9p10), withBad: rms(r.withBad), withoutBad: rms(r.withoutBad) },
        n: r.good.length,
      };
    }
    return null;
  }, [swap, src, badchan]);

  const failRes = useMemo(() => {
    if (swap !== 'reference' || src !== 'failure' || !failure) return null;
    const chans = failure.channels;
    const r = referenceOrders(failure.snip.data, chans, ['PO3']);
    const show = 'Oz';
    const step = 4;
    const dec = (x: Float64Array) => Array.from(x).filter((_, i) => i % step === 0);
    const sds = (d: Float64Array[]) => ({ at: sd(d[chans.indexOf(show)]), med: median(r.good.map((c) => sd(d[chans.indexOf(c)]))) });
    return {
      show,
      t: dec(failure.snip.times),
      po3: dec(r.p9p10[chans.indexOf('PO3')]),
      traces: { p9p10: dec(r.p9p10[chans.indexOf(show)]), withBad: dec(r.withBad[chans.indexOf(show)]), withoutBad: dec(r.withoutBad[chans.indexOf(show)]) },
      stats: { p9p10: sds(r.p9p10), withBad: sds(r.withBad), withoutBad: sds(r.withoutBad) },
      n: r.good.length,
    };
  }, [swap, src, failure]);

  const controls = (
    <div className="demo-controls">
      <Segmented<Swap>
        label="Swap"
        options={[
          { value: 'filter', label: 'high-pass ↔ epoching' },
          { value: 'reference', label: 'bad channels ↔ average reference' },
          { value: 'linear', label: 'low-pass ↔ averaging' },
        ]}
        value={swap}
        onChange={setSwap}
      />
      {swap === 'filter' && (
        <Segmented
          label="High-pass"
          options={[
            { value: '0.1', label: '0.1 Hz' },
            { value: '1', label: '1 Hz' },
          ]}
          value={hp}
          onChange={setHp}
        />
      )}
      {swap === 'reference' && (
        <Segmented<BadSource>
          label="Bad channel"
          options={[
            { value: 'line', label: 'line noise on F3 and C4' },
            { value: 'failure', label: 'PO3 losing contact' },
          ]}
          value={src}
          onChange={setSrc}
        />
      )}
    </div>
  );
  const code = (
    <CodeBlock
      code={orderPairsCode({ swap, hp: Number(hp), src })}
      title="MNE-Python: the same two orders"
      note="Downloads the participant's raw recording (about 67 MB) from OSF and rebuilds the demo's excerpt; the printed values match the readouts."
    />
  );
  const loading = (
    <div>
      {controls}
      <p className="demo-readout">Loading raw ERP CORE data…</p>
      {code}
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;

  if (swap === 'filter') {
    if (!filterRes) return loading;
    const t = Array.from(filterRes.before.times, (v) => v * 1000);
    return (
      <div>
        {controls}
        <LinePlot
          x={t}
          height={250}
          yDomain={[-6, 8]}
          xLabel="Time from the stimulus (ms)"
          yLabel="µV"
          vlines={[{ x: 0 }]}
          spans={[{ x0: 300, x1: 600, label: '300–600', color: 'var(--c-decide)' }]}
          series={[
            { y: Array.from(filterRes.before.diff), color: 'var(--accent)' },
            { y: Array.from(filterRes.after.diff), color: 'var(--c-pitfall)' },
          ]}
        />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: 'var(--accent)' }}>filter the continuous data, then epoch</span>
          <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>epoch, then filter each 1 s epoch</span>
        </div>
        <div className="demo-readout">
          <span>
            rare − frequent at Pz, 300–600 ms: <b>{num(filterRes.p3b)} µV</b> filtering first, <b>{num(filterRes.p3a)} µV</b> epoching first
          </span>
          <span>
            largest difference between the two waves: <b>{num(filterRes.maxD)} µV</b>
          </span>
        </div>
        <p className="demo-note">
          Real data: ERP CORE participant 13, 150 s, Pz, P9/P10 reference, {hp}–30 Hz band-pass (MNE’s default FIR), epochs −200 to 800 ms with a −200 to 0
          ms baseline. The {hp} Hz high-pass kernel is {hp === '0.1' ? '8449' : '845'} samples long, longer than the 257-sample epoch, so filtering an epoch
          relies on padding instead of real data.
        </p>
        {code}
      </div>
    );
  }

  if (swap === 'linear') {
    if (!linearRes) return loading;
    const t = Array.from(linearRes.times, (v) => v * 1000);
    return (
      <div>
        {controls}
        <LinePlot
          x={t}
          height={250}
          yDomain={[-6, 8]}
          xLabel="Time from the stimulus (ms)"
          yLabel="µV"
          vlines={[{ x: 0 }]}
          series={[
            { y: Array.from(linearRes.a), color: 'var(--accent)' },
            { y: Array.from(linearRes.b), color: 'var(--c-pitfall)', dashed: true },
          ]}
        />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: 'var(--accent)' }}>low-pass each epoch, then average</span>
          <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>average, then low-pass (dashed)</span>
        </div>
        <div className="demo-readout">
          <span>
            largest difference between the two orders: <b>{linearRes.maxD.toExponential(1)} µV</b> (rounding error)
          </span>
          <span>
            rare − frequent at Pz, 300–600 ms: <b>{num(linearRes.p3)} µV</b> either way
          </span>
        </div>
        <p className="demo-note">
          Real data: ERP CORE participant 13, Pz, P9/P10 reference, unfiltered epochs −200 to 800 ms, 30 Hz low-pass (MNE’s default FIR), −200 to 0 ms
          baseline. Filtering, averaging and baseline subtraction are all linear and act on the same samples here, so their order does not matter.
        </p>
        {code}
      </div>
    );
  }

  const R = src === 'line' ? refRes : failRes;
  if (!R) return loading;
  const unit = src === 'line' ? '55–65 Hz RMS' : 'SD';
  const t = src === 'line' ? R.t.map((v) => (v - R.t[0]) * 1000) : R.t;
  const st = R.stats;
  return (
    <div>
      {controls}
      {src === 'failure' && failRes && (
        <LinePlot
          x={t}
          height={160}
          xLabel="Time in the snippet (s)"
          yLabel="mV"
          title="PO3 (P9/P10 reference)"
          series={[{ y: failRes.po3.map((v) => v / 1000), color: 'var(--c-pitfall)' }]}
        />
      )}
      <LinePlot
        x={t}
        height={230}
        xLabel={src === 'line' ? 'Time (ms), 0.5 s from 100 s into the excerpt' : 'Time in the snippet (s)'}
        yLabel="µV"
        title={`${R.show}, three references`}
        series={[
          { y: R.traces.withBad, color: 'var(--c-pitfall)' },
          { y: R.traces.withoutBad, color: 'var(--accent)' },
          { y: R.traces.p9p10, color: 'var(--text-muted)', dashed: true },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>average reference including the bad channel{src === 'line' ? 's' : ''}</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>bad channel{src === 'line' ? 's' : ''} removed first, then average of the other {R.n}</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>P9/P10 reference (dashed)</span>
      </div>
      <div className="demo-readout">
        <span>
          {unit} at {R.show}: <b>{num(st.withBad.at)} µV</b> bad channel{src === 'line' ? 's' : ''} in the average, <b>{num(st.withoutBad.at)} µV</b> removed first
          ({num(st.p9p10.at)} µV with P9/P10)
        </span>
        <span>
          median over the {R.n} good channels: <b>{num(st.withBad.med)} µV</b> vs <b>{num(st.withoutBad.med)} µV</b> ({num(st.p9p10.med)} µV with P9/P10)
        </span>
      </div>
      <p className="demo-note">
        {src === 'line'
          ? 'Real data: ERP CORE participant 31, 150 s, unfiltered. F3 and C4 carry 11–15 µV RMS of 60 Hz line noise (the authors interpolated both). An average reference subtracts 1/30 of each bad channel from every channel.'
          : 'Real data: ERP CORE participant 35, a 30 s break during which PO3 loses contact (the authors interpolated it). Unfiltered. An average reference that includes PO3 subtracts 1/30 of its swings, which reach tens of millivolts, from every other channel.'}
      </p>
      {code}
    </div>
  );
}
