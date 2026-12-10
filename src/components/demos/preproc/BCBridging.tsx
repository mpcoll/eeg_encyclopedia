/**
 * Real data with a simulated bridge: electrical distance (variance of the difference between two
 * channels) for every pair of the typical ERP CORE participant, in 2 s epochs after a 0.5–30 Hz
 * band-pass, as in MNE's compute_bridged_electrodes. Smearing gel between two electrodes is
 * simulated by mixing their signals; the bridged pair then forms a separate cluster near 0 µV².
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreRaw, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { bandpass, bridgedPairs, edLocalMinimum, electricalDistance } from '../../../lib/dsp/badChannels';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadDots from './bcHeadDots';
import { scalpOf } from './bcReal';
import { bcBridgeCode } from './code/badChannels';

const PAIRS = ['FC3-C3', 'Cz-CPz', 'F4-F8', 'PO4-O2'] as const;
type Pair = (typeof PAIRS)[number];
const LM_CUTOFF = 16;
const EPOCH_S = 2;
const XMAX = 30;

export default function BCBridging() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [raw, setRaw] = useState<ErpcoreRaw | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pair, setPair] = useState<Pair>('FC3-C3');
  const [mixPct, setMixPct] = useState(90);
  useEffect(() => {
    if (ready) loadErpcoreRaw('typical').then(setRaw, (e) => setError(String(e?.message ?? e)));
  }, [ready]);

  const base = useMemo(() => {
    if (!raw) return null;
    const s = scalpOf(raw);
    return { s, x: s.x.map((c) => bandpass(c, s.fs, 0.01, 0.5, 30, 37.5)) };
  }, [raw]);
  const res = useMemo(() => {
    if (!base) return null;
    const { s, x } = base;
    const [na, nb] = pair.split('-');
    const a = s.names.indexOf(na);
    const b = s.names.indexOf(nb);
    // A bridge shorts the two electrodes: each records a mixture of both sites.
    const k = mixPct / 200;
    const y = x.slice();
    y[a] = Float64Array.from(x[a], (v, t) => (1 - k) * v + k * x[b][t]);
    y[b] = Float64Array.from(x[b], (v, t) => (1 - k) * v + k * x[a][t]);
    const ed = electricalDistance(y, Math.round(EPOCH_S * s.fs));
    const lm = edLocalMinimum(ed, LM_CUTOFF);
    const bridged = lm ? bridgedPairs(ed, lm.threshold) : [];
    const pairEd = ed.map((m) => m[Math.min(a, b)][Math.max(a, b)]).sort((p, q) => p - q);
    // Histogram of all ED values (pairs × epochs) up to XMAX.
    const bin = 0.5;
    const nb2 = XMAX / bin;
    const hist = new Float64Array(nb2);
    for (const m of ed)
      for (const row of m)
        for (const v of row) {
          if (v < XMAX) hist[Math.floor(v / bin)]++;
        }
    // Lowest median ED among the other (unbridged) pairs.
    let low = { name: '', med: Infinity };
    for (let p = 0; p < 30; p++)
      for (let q = p + 1; q < 30; q++) {
        if ((p === Math.min(a, b) && q === Math.max(a, b))) continue;
        const v = ed.map((m) => m[p][q]).sort((u, w) => u - w);
        const med = (v[(v.length - 1) >> 1] + v[v.length >> 1]) / 2;
        if (med < low.med) low = { name: `${s.names[p]}–${s.names[q]}`, med };
      }
    return { a, b, lm, bridged, pairEd, hist, bin, low };
  }, [base, pair, mixPct]);

  const controls = (
    <div className="demo-controls">
      <Segmented label="Bridged pair" options={PAIRS.map((p) => ({ value: p, label: p.replace('-', '–') }))} value={pair} onChange={setPair} />
      <Slider label="Bridge strength (signal mixed)" value={mixPct} min={0} max={100} step={5} format={(v) => `${v}%`} onChange={setMixPct} />
    </div>
  );
  const code = <CodeBlock code={bcBridgeCode({ pair: pair.split('-') as [string, string], mix: mixPct / 100 })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!base || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading 150 s of raw data…</p>
        {code}
      </div>
    );

  const { s } = base;
  const { a, b, lm, bridged, pairEd, hist, bin, low } = res;
  const medPair = (pairEd[(pairEd.length - 1) >> 1] + pairEd[pairEd.length >> 1]) / 2;
  const fracBelow = lm ? pairEd.filter((v) => v < lm.threshold).length / pairEd.length : 0;
  const bx = Array.from(hist, (_, i) => (i + 0.5) * bin);
  const counts = Array.from(hist);
  const kdeY = lm ? bx.map((x) => (x < LM_CUTOFF ? lm.kde(x) * lm.below.length * bin : NaN)) : null;
  const inBridge = (i: number) => bridged.some(([p, q]) => p === i || q === i);

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ alignItems: 'center' }}>
        <div>
          <LinePlot
            x={bx}
            height={240}
            width={400}
            xDomain={[0, XMAX]}
            yDomain={[0, Math.max(...counts) * 1.05]}
            xLabel="Electrical distance (µV²)"
            yLabel="Pair-epochs per 0.5 µV²"
            series={[
              { y: counts, color: 'var(--accent)' },
              ...(kdeY ? [{ y: kdeY, color: 'var(--c-decide)', dashed: true }] : []),
            ]}
            vlines={lm ? [{ x: lm.threshold, color: 'var(--c-pitfall)', label: 'local min.' }] : []}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>all pairs × 2 s epochs</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>KDE below 16 µV² (dashed)</span>
          </div>
        </div>
        <HeadDots
          title="Bridges detected"
          dots={s.names.map((n, i) => ({
            name: n,
            u: s.u[i],
            fill: inBridge(i) ? 'var(--c-pitfall)' : i === a || i === b ? 'var(--accent)' : 'var(--bg-elev)',
            emphasis: i === a || i === b,
          }))}
          lines={bridged.map(([p, q]) => ({ a: s.u[p], b: s.u[q], color: 'var(--c-pitfall)' }))}
        />
      </div>
      <p className="demo-readout"><span>
        {s.names[a]}–{s.names[b]}: median electrical distance <b>{medPair.toFixed(2)} µV²</b>
        {lm ? (
          <>
            ; KDE local minimum at <b>{lm.threshold.toFixed(2)} µV²</b>; the pair is below it in <b>{(100 * fracBelow).toFixed(0)}%</b> of epochs
          </>
        ) : (
          <>; no local minimum below 16 µV², so no threshold</>
        )}
        . Bridges detected: <b>{bridged.length ? bridged.map(([p, q]) => `${s.names[p]}–${s.names[q]}`).join(', ') : 'none'}</b>. Closest
        unbridged pair: {low.name} ({low.med.toFixed(1)} µV²).
      </span></p>
      {code}
    </div>
  );
}
