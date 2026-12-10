/**
 * Real data (ERP CORE, participant 13, P3 oddball task): what MNE's default FIR high-pass and
 * low-pass filters do to a continuous recording (a slow drift at Fz) and to the P3 at Pz.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, fmt, seriesColors } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreRaw, rereference, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { firFilter } from '../../../lib/dsp/filterDesign';
import { build, thin, type FilterSpec } from './flShared';
import { filterCall } from './code/filtering';
import { erpcoreRawLoader, ERPCORE_RAW_EXCERPTS } from './code/erpcoreRaw';

const HP: (number | null)[] = [null, 0.1, 0.3, 0.5, 1, 2];
const LP: (number | null)[] = [null, 30];
const VIEW: [number, number] = [20, 50];
const E0 = -0.2;
const E1 = 0.8;
const SHIFT = 0.026; // the monitor showed each stimulus 26 ms after its code (Kappenman et al., 2021)

interface Measures {
  fzRange: number;
  rare: number[];
  freq: number[];
  rareMean: number;
  diffMean: number;
  peak: number;
  peakAt: number;
}

function measures(raw: ErpcoreRaw, fz: Float64Array, pz: Float64Array): Measures {
  const sf = raw.meta.sfreq;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = Math.round(VIEW[0] * sf); i <= Math.round(VIEW[1] * sf); i++) {
    lo = Math.min(lo, fz[i]);
    hi = Math.max(hi, fz[i]);
  }
  const a = Math.round(E0 * sf);
  const b = Math.round(E1 * sf);
  const n = b - a + 1;
  const avg = (kind: 'rare' | 'frequent') => {
    const acc = new Float64Array(n);
    let k = 0;
    for (const e of raw.meta.events) {
      if (e.type !== kind) continue;
      const s = e.sample + Math.round(SHIFT * sf);
      if (s + a < 0 || s + b >= pz.length) continue;
      let base = 0;
      for (let i = 0; i <= -a; i++) base += pz[s + a + i];
      base /= -a + 1;
      for (let i = 0; i < n; i++) acc[i] += pz[s + a + i] - base;
      k++;
    }
    return Array.from(acc, (v) => v / k);
  };
  const rare = avg('rare');
  const freq = avg('frequent');
  let rm = 0;
  let dm = 0;
  let c = 0;
  let peak = -Infinity;
  let peakAt = NaN;
  for (let i = 0; i < n; i++) {
    const ms = ((a + i) / sf) * 1000;
    if (ms >= 300 && ms <= 600) {
      rm += rare[i];
      dm += rare[i] - freq[i];
      c++;
    }
    if (ms >= 250 && ms <= 700 && rare[i] > peak) {
      peak = rare[i];
      peakAt = ms;
    }
  }
  return { fzRange: hi - lo, rare, freq, rareMean: rm / c, diffMean: dm / c, peak, peakAt };
}

function code(spec: FilterSpec): string {
  const { subject, tmin, tmax } = ERPCORE_RAW_EXCERPTS.typical;
  return `${erpcoreRawLoader([subject])}


raw = erpcore_excerpt(${subject}, ${tmin}, ${tmax})  # the demo's 150 s at 256 Hz, as recorded
raw.set_eeg_reference(["P9", "P10"])  # the authors' reference for the P3
sfreq = raw.info["sfreq"]

# rare (1) and frequent (2) stimuli; the monitor showed each stimulus 26 ms after its code
ann = raw.annotations
code = np.array([int(d) if d.isdigit() else 0 for d in ann.description])
sample = raw.first_samp + np.round((ann.onset - raw.first_time) * sfreq).astype(int)
is_stim = (code >= 11) & (code <= 55)
stim = np.column_stack([sample[is_stim] + round(${SHIFT} * sfreq), np.zeros(is_stim.sum(), int),
                        np.where(code[is_stim] % 11 == 0, 1, 2)])


def report(raw, label):
    fz = raw.copy().pick(["Fz"]).crop(${VIEW[0]}, ${VIEW[1]}).get_data()[0] * 1e6
    epochs = mne.Epochs(raw, stim, dict(rare=1, frequent=2), tmin=${E0}, tmax=${E1}, picks=["Pz"],
                        baseline=(None, 0), preload=True, reject_by_annotation=False, verbose="error")
    rare = epochs["rare"].average()
    diff = mne.combine_evoked([rare, epochs["frequent"].average()], weights=[1, -1])
    seg = rare.copy().crop(0.25, 0.7)
    print(f"{label}: Fz range ${VIEW[0]}-${VIEW[1]} s {np.ptp(fz):.0f} µV; Pz rare 300-600 ms "
          f"{rare.copy().crop(0.3, 0.6).data.mean() * 1e6:.1f} µV, peak {seg.data.max() * 1e6:.1f} µV "
          f"at {seg.times[seg.data[0].argmax()] * 1000:.0f} ms; rare - frequent "
          f"{diff.copy().crop(0.3, 0.6).data.mean() * 1e6:.1f} µV")


report(raw, "unfiltered")
raw_f = raw.copy()
${filterCall(spec, 'raw_f')}
report(raw_f, "filtered")
`;
}

export default function FLRealData() {
  const [raw, setRaw] = useState<ErpcoreRaw | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreRaw('typical').then(setRaw, (e) => setError(String(e)));
  }, []);
  const [hpKey, setHpKey] = useState('1');
  const [lpKey, setLpKey] = useState('0');
  const hpIdx = Number(hpKey);
  const lpIdx = Number(lpKey);
  const spec: FilterSpec = { lFreq: HP[hpIdx], hFreq: LP[lpIdx], design: 'fir', phase: 'zero' };

  const base = useMemo(() => {
    if (!raw) return null;
    const ref = rereference(raw.data, raw.meta.channels, 'p9p10');
    const fz = ref[raw.meta.channels.indexOf('Fz')];
    const pz = ref[raw.meta.channels.indexOf('Pz')];
    return { fz, pz, m: measures(raw, fz, pz) };
  }, [raw]);

  const res = useMemo(() => {
    if (!raw || !base) return null;
    if (spec.lFreq == null && spec.hFreq == null) return { fz: base.fz, m: base.m };
    const b = build(spec, raw.meta.sfreq);
    const fz = firFilter(b.h!, base.fz, 'zero');
    const pz = firFilter(b.h!, base.pz, 'zero');
    return { fz, m: measures(raw, fz, pz) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [raw, base, spec.lFreq, spec.hFreq]);

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="High-pass"
        value={hpKey}
        onChange={setHpKey}
        options={HP.map((v, i) => ({ value: String(i), label: v == null ? 'none' : `${v} Hz` }))}
      />
      <Segmented
        label="Low-pass"
        value={lpKey}
        onChange={setLpKey}
        options={LP.map((v, i) => ({ value: String(i), label: v == null ? 'none' : `${v} Hz` }))}
      />
    </div>
  );
  const codeBlock = <CodeBlock code={code(spec)} note="Downloads participant 13’s raw recording (about 67 MB) from OSF. Mean amplitudes match the demo; a few events fall exactly between two 256 Hz samples and are rounded the other way, so peaks can differ by one sample." />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!raw || !base || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the ERP CORE recording…</p>
        {codeBlock}
      </div>
    );

  const sf = raw.meta.sfreq;
  const i0 = Math.round(VIEW[0] * sf);
  const i1 = Math.round(VIEW[1] * sf);
  const idx = thin(Array.from({ length: i1 - i0 + 1 }, (_, k) => i0 + k), 2000);
  const tv = idx.map((i) => i / sf);
  const ems = base.m.rare.map((_, i) => ((Math.round(E0 * sf) + i) / sf) * 1000);
  const m = res.m;
  const pct = (v: number, ref: number) => `${fmt((100 * v) / ref, 2)}%`;
  return (
    <div>
      {controls}
      <div className="demo-panel-title">Continuous recording at Fz, {VIEW[0]}–{VIEW[1]} s of the excerpt</div>
      <LinePlot
        x={tv}
        height={200}
        xLabel="Time in the excerpt (s)"
        yLabel="µV"
        series={[
          { y: idx.map((i) => base.fz[i]), color: 'var(--text-muted)' },
          { y: idx.map((i) => res.fz[i]), color: seriesColors[1] },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>unfiltered</span>
        <span style={{ ['--sw' as string]: seriesColors[1] }}>{hpIdx || lpIdx ? 'filtered' : 'no filter selected'}</span>
      </div>
      <div className="demo-panel-title">Average at Pz (17 rare, 64 frequent trials)</div>
      <LinePlot
        x={ems}
        height={230}
        yDomain={[-8, 18]}
        xLabel="Time (ms)"
        yLabel="µV"
        vlines={[{ x: 0 }]}
        series={[
          { y: base.m.rare, color: 'var(--text-muted)', dashed: true },
          { y: m.rare, color: seriesColors[1] },
          { y: m.freq, color: seriesColors[2] },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>rare, unfiltered</span>
        <span style={{ ['--sw' as string]: seriesColors[1] }}>rare, filtered</span>
        <span style={{ ['--sw' as string]: seriesColors[2] }}>frequent, filtered</span>
      </div>
      <div className="demo-readout">
        <span>
          Fz range over the 30 s: <b>{fmt(m.fzRange, 2)}</b> µV (unfiltered {fmt(base.m.fzRange, 2)} µV)
        </span>
        <span>
          rare P3 at Pz, 300–600 ms: <b>{fmt(m.rareMean, 2)}</b> µV (<b>{pct(m.rareMean, base.m.rareMean)}</b> of unfiltered), peak <b>{fmt(m.peak, 2)}</b> µV at {Math.round(m.peakAt)} ms
        </span>
        <span>
          rare − frequent, 300–600 ms: <b>{fmt(m.diffMean, 2)}</b> µV (unfiltered {fmt(base.m.diffMean, 2)} µV)
        </span>
      </div>
      <p className="demo-note">
        Participant 13, 150 s of the oddball task, reference P9/P10. MNE’s default zero-phase FIR filters are applied to the whole excerpt, then
        epochs from −200 to 800 ms (stimulus codes shifted by 26 ms for the monitor delay) are baseline-corrected over −200–0 ms; no trials rejected.
      </p>
      {codeBlock}
    </div>
  );
}
