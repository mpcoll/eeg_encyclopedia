/**
 * The contralateral delay activity (CDA) pattern of Vogel & Machizawa (2004), simulated. Each
 * simulated participant holds min(set size, capacity K) items, and the CDA (contralateral minus
 * ipsilateral) grows with the number of items held. The set-size increase from 2 to 4 items then
 * tracks each person's capacity, measured separately from behaviour.
 */
import { useEffect, useMemo, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { timeVector } from '../../../lib/dsp/simulate';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { DWScatter, fixedNoise, pearson, ramp } from './dwShared';
import { cdaCode } from './code/differenceWaves';

const SFREQ = 100;
const TIMES = timeVector(SFREQ, -0.2, 1.2);
const N = TIMES.length;
const SET_SIZES = [1, 2, 3, 4, 6];
const PER_ITEM = -0.4; // µV per item held
const WIN: [number, number] = [0.3, 0.9];
const MAX_SUBJ = 60;
const TEMPLATE = (() => {
  const on = ramp(TIMES, 0.15, 0.35);
  const off = ramp(TIMES, 0.95, 1.1);
  return Float64Array.from(on, (v, i) => v * (1 - off[i]));
})();

/** Fixed simulated participants: capacity, behavioural estimate noise, and measurement noise per set size. */
const SUBJ = (() => {
  const randn = gaussian(rng(5));
  return Array.from({ length: MAX_SUBJ }, () => ({
    k: Math.min(5, Math.max(1.5, 3 + randn())),
    kNoise: randn(),
    eeg: SET_SIZES.map(() => randn()),
  }));
})();
const WAVE_NOISE = fixedNoise(N, SET_SIZES.length, 31);

type Model = 'capacity' | 'linear';

export default function DWClassicCDA() {
  const [nSubj, setNSubj] = useState(30);
  const [noise, setNoise] = useState(0.15);
  const [model, setModel] = useState<Model>('capacity');
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const subj = SUBJ.slice(0, nSubj);
    const held = (k: number, n: number) => (model === 'capacity' ? Math.min(n, k) : n);
    // CDA amplitude in the window, per participant and set size
    const amp = subj.map((s) => SET_SIZES.map((n, j) => PER_ITEM * held(s.k, n) + noise * s.eeg[j]));
    const means = SET_SIZES.map((_, j) => amp.reduce((a, r) => a + r[j], 0) / nSubj);
    const waves = SET_SIZES.map((_, j) =>
      Array.from(TEMPLATE, (v, i) => means[j] * v + (noise / Math.sqrt(nSubj)) * 0.5 * WAVE_NOISE[j][i]),
    );
    const kBehav = subj.map((s) => s.k + 0.3 * s.kNoise);
    const i2 = SET_SIZES.indexOf(2);
    const i4 = SET_SIZES.indexOf(4);
    const increase = amp.map((r) => r[i2] - r[i4]); // positive: the CDA grows from 2 to 4 items
    return {
      waves,
      means,
      kBehav,
      increase,
      r: pearson(kBehav, increase),
    };
  }, [nSubj, noise, model, ready]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Simulated participants" value={nSubj} min={10} max={MAX_SUBJ} step={5} onChange={setNSubj} />
      <Slider label="Measurement noise of a participant’s CDA" value={noise} min={0.05} max={0.6} step={0.05} format={(v) => `${v.toFixed(2)} µV`} onChange={setNoise} />
    </div>
  );
  const seg = <div style={{ marginTop: '0.6rem' }}>
      <Segmented<Model>
        label="What the CDA reflects"
        options={[
          { value: 'capacity', label: 'Items held, up to each person’s capacity' },
          { value: 'linear', label: 'Every item shown (no limit)' },
        ]}
        value={model}
        onChange={setModel}
      />
    </div>;
  if (!res) return <div>{seg}{controls}<p className="demo-readout">Computing…</p></div>;

  const t = Array.from(TIMES);
  const colors = ['var(--c-math)', 'var(--c-choose)', 'var(--c-decide)', 'var(--accent)', 'var(--c-pitfall)'];
  const M = 'var(--text-muted)';
  return (
    <div>
      {seg}
      {controls}
      <LinePlot
        title="Grand-average CDA (contralateral − ipsilateral) by set size"
        x={t}
        series={[...res.waves.map((y, j) => ({ y, color: colors[j] })), { y: t.map(() => 0), color: M, dashed: true }]}
        yDomain={[-2.5, 0.5]}
        xLabel="Time from memory array (s)"
        yLabel="Amplitude (µV)"
        vlines={[{ x: 0, label: 'array' }, { x: 1, label: 'test' }]}
        spans={[{ x0: WIN[0], x1: WIN[1], color: M }]}
        height={220}
      />
      <div className="demo-legend">
        {SET_SIZES.map((n, j) => (
          <span key={n} style={{ ['--sw' as string]: colors[j] }}>
            {n} item{n > 1 ? 's' : ''}
          </span>
        ))}
      </div>
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">Mean CDA, {WIN[0]}–{WIN[1]} s</div>
          <LinePlot
            x={SET_SIZES}
            series={[{ y: res.means, color: 'var(--accent)' }]}
            dots={SET_SIZES.map((n, j) => ({ x: n, y: res.means[j], color: colors[j] }))}
            xDomain={[0.5, 6.5]}
            yDomain={[-2.5, 0]}
            xLabel="Set size (items per hemifield)"
            yLabel="CDA (µV)"
            height={230}
            width={420}
          />
        </div>
        <div>
          <div className="demo-panel-title">Individual differences</div>
          <DWScatter
            x={res.kBehav}
            y={res.increase}
            xDomain={[1, 5.5]}
            yDomain={[-1.5, 2]}
            xLabel="Capacity K from behaviour (items)"
            yLabel="CDA increase, 2 → 4 items (µV)"
            height={230}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          mean CDA: {SET_SIZES.map((n, j) => (
            <span key={n}>
              {n} → <b>{fmt(res.means[j], 2)}</b>{j < SET_SIZES.length - 1 ? ', ' : ' µV'}
            </span>
          ))}
        </span>
        <span>
          correlation of K with the CDA increase: r = <b>{res.r.toFixed(2)}</b>
        </span>
      </div>
      <p className="demo-note">
        Simulated, not the original data. Capacities are drawn between 1.5 and 5 items (mean 3); each item held adds {PER_ITEM} µV to the CDA.
        Behavioural K is the true capacity plus estimation noise (SD 0.3 items). The increase is the 2-item CDA minus the 4-item CDA, so positive
        values mean the CDA grew.
      </p>
      <CodeBlock
        code={cdaCode({ win: WIN })}
        title="MNE-Python: CDA by set size from your own epochs"
        note="The demo's participants are simulated; the code computes the contralateral − ipsilateral wave and its set-size increase for one participant's mne.Epochs."
      />
    </div>
  );
}
