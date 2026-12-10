/**
 * Real raw ERP CORE recording (participant 31, 150 s) with two bad channels, F3 and C4, full of 60 Hz
 * line noise. Choose what to do with them (keep, drop, interpolate) and the reference: the map shows the
 * 57–63 Hz RMS of every channel; an average reference computed with the bad channels spreads their noise
 * to every channel. The readout also gives the rank of the data, which every reference lowers by one and
 * every interpolated channel lowers by one more.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreRaw, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { interpolate, splineMatrix } from '../erp/ecTopo';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { rawBadCode } from './code/referencing';
import { BAD, precomputeRaw, quadDiag, rawMatrix, rawRank, RAW_REF_LABEL, type BadMode, type RawPre, type RawRef } from './rfRaw';

const GRID = gridPoints();
const REFS: RawRef[] = ['none', 'p9p10', 'average', 'cz', 'csd'];
const TRACE: [number, number] = [42, 43];
const TRACE_CH = ['F3', 'Fz', 'C4', 'Pz', 'Oz'];

function median(xs: number[]) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length;
  return m % 2 ? s[(m - 1) / 2] : (s[m / 2 - 1] + s[m / 2]) / 2;
}

export default function RFBadChannel() {
  const [raw, setRaw] = useState<ErpcoreRaw | null>(null);
  const [error, setError] = useState('');
  const [pre, setPre] = useState<RawPre | null>(null);
  const [ref, setRef] = useState<RawRef>('average');
  const [bad, setBad] = useState<BadMode>('keep');
  useEffect(() => {
    loadErpcoreRaw('badchan').then(setRaw, (e) => setError(String(e?.message ?? e)));
  }, []);
  useEffect(() => {
    if (!raw) return;
    // let the loading message paint before the ~1 s of spectral work
    const id = setTimeout(() => setPre(precomputeRaw(raw)), 30);
    return () => clearTimeout(id);
  }, [raw]);

  const view = useMemo(() => {
    if (!raw || !pre) return null;
    const M = rawMatrix(pre, ref, bad);
    const rms = Array.from(quadDiag(M, pre.S), (v) => Math.sqrt(Math.max(0, v)));
    const present = pre.names.map((_, i) => i).filter((i) => bad !== 'drop' || !BAD.includes(pre.names[i]));
    const others = present.filter((i) => !BAD.includes(pre.names[i]) && !(ref === 'cz' && pre.names[i] === 'Cz'));
    const W = splineMatrix(
      present.map((i) => pre.u[i]),
      GRID.map((g) => (g && g[2] >= Math.cos((125 * Math.PI) / 180) ? g : null)),
    );
    // map in dB re 1 µV (re 0.1 µV/cm² for the CSD), on a fixed ±12 dB scale
    const ref0 = ref === 'csd' ? 0.1 : 1;
    const map = interpolate(W, present.map((i) => 20 * Math.log10(Math.max(rms[i], 1e-6) / ref0)));
    const vmax = 12;
    // traces: 1 s of a few channels, each with its mean removed
    const sf = raw.meta.sfreq;
    const i0 = Math.round(TRACE[0] * sf);
    const i1 = Math.round(TRACE[1] * sf);
    const X = pre.names.map((c) => raw.data[raw.meta.channels.indexOf(c)]);
    const traces = TRACE_CH.filter((c) => present.includes(pre.names.indexOf(c))).map((c) => {
      const row = M[pre.names.indexOf(c)];
      const y = new Float64Array(i1 - i0);
      for (let j = 0; j < row.length; j++) if (row[j] !== 0) for (let t = i0; t < i1; t++) y[t - i0] += row[j] * X[j][t];
      const mu = y.reduce((a, b) => a + b, 0) / y.length;
      return { c, y: Array.from(y, (v) => v - mu) };
    });
    let pp = 0;
    for (const tr of traces) if (!BAD.includes(tr.c)) pp = Math.max(pp, Math.max(...tr.y) - Math.min(...tr.y));
    const step = pp * 1.1 || 1;
    return {
      rms,
      map,
      vmax,
      pz: rms[pre.names.indexOf('Pz')],
      med: median(others.map((i) => rms[i])),
      bads: BAD.filter((b) => present.includes(pre.names.indexOf(b))).map((b) => ({ b, v: rms[pre.names.indexOf(b)] })),
      rank: rawRank(M, pre.C),
      nCh: present.length,
      present,
      traces,
      step,
      t: Array.from({ length: i1 - i0 }, (_, k) => TRACE[0] + k / sf),
    };
  }, [raw, pre, ref, bad]);

  const controls = (
    <>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">Reference</div>
          <div className="demo-seg" role="group" aria-label="Reference" style={{ fontSize: '0.8rem' }}>
            {REFS.map((r) => (
              <button key={r} type="button" aria-pressed={r === ref} onClick={() => setRef(r)} style={{ padding: '0.3rem 0.5rem' }}>
                {RAW_REF_LABEL[r]}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Segmented
          label="Bad channels F3 and C4"
          options={[
            { value: 'keep', label: 'Keep' },
            { value: 'drop', label: 'Drop' },
            { value: 'interpolate', label: 'Interpolate' },
          ]}
          value={bad}
          onChange={setBad}
        />
      </div>
    </>
  );
  const code = <CodeBlock code={rawBadCode({ ref, bad })} note="Downloads participant 31’s raw recording from OSF (about 67 MB)." />;
  if (!raw || !pre || !view)
    return (
      <div>
        {controls}
        <p className="demo-readout">{error ? `Could not load the data: ${error}` : raw ? 'Computing spectra…' : 'Loading the ERP CORE recording…'}</p>
        {code}
      </div>
    );
  const unit = ref === 'csd' ? 'µV/cm²' : 'µV';
  const dig = ref === 'csd' ? 3 : 2;
  const electrodes = view.present.map((i) => ({
    u: pre.u[i] as Vec3,
    name: raw.meta.channels_mne[raw.meta.channels.indexOf(pre.names[i])],
    highlight: BAD.includes(pre.names[i]),
  }));
  const n = view.traces.length;
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">Line noise: 57–63 Hz RMS, {ref === 'none' ? 'as recorded' : ref === 'csd' ? 'CSD' : `${RAW_REF_LABEL[ref].replace('Average', 'average')} reference`}</div>
          <HeadMap values={view.map} vmax={view.vmax} unit={ref === 'csd' ? 'dB re 0.1 µV/cm²' : 'dB re 1 µV'} electrodes={electrodes} />
          <p className="demo-note">Highlighted: the bad channels. Red: more than {ref === 'csd' ? '0.1 µV/cm²' : '1 µV'} of line noise; blue: less. The scale stops at ±12 dB (×4), so the bad channels saturate.</p>
        </div>
        <div>
          <div className="demo-panel-title">One second of the recording ({TRACE[0]}–{TRACE[1]} s)</div>
          <LinePlot
            x={view.t}
            width={400}
            height={280}
            xLabel="Time in the excerpt (s)"
            yLabel={`${unit}, channels offset`}
            yDomain={[-view.step * (n - 0.3), view.step * 0.7]}
            series={view.traces.map((tr, k) => ({
              y: tr.y.map((v) => Math.max(-view.step * (n - 0.3), Math.min(view.step * 0.7, v - k * view.step))),
              color: BAD.includes(tr.c) ? 'var(--c-pitfall)' : 'var(--accent)',
              label: tr.c,
            }))}
          />
          <p className="demo-note">From top: {view.traces.map((t) => t.c).join(', ')}. Red: bad channels (clipped to their lane). Mean removed in this window.</p>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          57–63 Hz RMS at Pz <b>{view.pz.toFixed(dig)}</b> {unit}; median of the other good channels <b>{view.med.toFixed(dig)}</b> {unit}
        </span>
        {view.bads.length > 0 && (
          <span>
            {view.bads.map((x) => `${x.b} ${x.v.toFixed(dig)}`).join(', ')} {unit}
          </span>
        )}
        <span>
          rank of the data <b>{view.rank}</b> ({view.nCh} channels)
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE P3 task, participant 31, the first 150 s of the raw recording (BioSemi ActiveTwo, 30 scalp channels recorded single-ended against the CMS/DRL
        circuit; median removed and resampled to 256 Hz, no filter). The authors interpolated F3 and C4 for this participant. Line noise: Welch spectrum with 10 s
        Hamming windows, summed from 57 to 63 Hz. Interpolation: spherical splines from the 28 good channels. Average: the mean of the channels present.
      </p>
      {code}
    </div>
  );
}
