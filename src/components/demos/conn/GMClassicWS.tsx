/**
 * Classic result: Watts & Strogatz (1998). A ring lattice rewired with probability p keeps its
 * high clustering long after its path length has collapsed to that of a random graph.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { averageClustering, pathStats, ringLattice, wattsStrogatz } from '../../../lib/dsp/graph';
import { rng } from '../../../lib/dsp/random';
import { classicCode } from './code/graphMetrics';

const N = 1000;
const K = 10;
const PS = Array.from({ length: 14 }, (_, i) => 10 ** (-4 + (4 * i) / 13));
const MAX_REAL = 5;

export default function GMClassicWS() {
  const base = useMemo(() => {
    const L = ringLattice(N, K);
    return { C0: averageClustering(L, N), L0: pathStats(L, N).charPath };
  }, []);
  // sums[i] = { c, l, k } accumulated over realizations
  const [sums, setSums] = useState(() => PS.map(() => ({ c: 0, l: 0, k: 0 })));
  const [running, setRunning] = useState(false);
  const started = useRef(false);
  const [pIdx, setPIdx] = useState(6);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    setRunning(true);
    let cancelled = false;
    let real = 0;
    let i = 0;
    const step = () => {
      if (cancelled) return;
      const A = wattsStrogatz(N, K, PS[i], rng(1000 * real + i + 1));
      const c = averageClustering(A, N);
      const l = pathStats(A, N).charPath;
      const ii = i;
      setSums((s) => s.map((v, j) => (j === ii ? { c: v.c + c, l: v.l + l, k: v.k + 1 } : v)));
      i++;
      if (i === PS.length) {
        i = 0;
        real++;
      }
      if (real < MAX_REAL) setTimeout(step, 0);
      else setRunning(false);
    };
    const t = setTimeout(step, 50);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, []);

  const cr = sums.map((v) => (v.k ? v.c / v.k / base.C0 : NaN));
  const lr = sums.map((v) => (v.k ? v.l / v.k / base.L0 : NaN));
  const done = Math.min(...sums.map((v) => v.k));
  const p = PS[pIdx];
  return (
    <div>
      <div className="demo-controls">
        <Slider label="Rewiring probability p" value={pIdx} min={0} max={PS.length - 1} step={1} format={(v) => fmt(PS[v], 2)} onChange={setPIdx} />
      </div>
      <LinePlot
        x={PS}
        xLog
        height={250}
        xLabel="Rewiring probability p (log scale)"
        yDomain={[0, 1.05]}
        series={[
          { y: cr, color: 'var(--fig-pos)' },
          { y: lr, color: 'var(--fig-neg)' },
        ]}
        vlines={[{ x: p }]}
        dots={[
          ...(Number.isFinite(cr[pIdx]) ? [{ x: p, y: cr[pIdx], color: 'var(--fig-pos)' }] : []),
          ...(Number.isFinite(lr[pIdx]) ? [{ x: p, y: lr[pIdx], color: 'var(--fig-neg)' }] : []),
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--fig-pos)' }}>clustering C(p) / C(0)</span>
        <span style={{ ['--sw' as string]: 'var(--fig-neg)' }}>path length L(p) / L(0)</span>
      </div>
      <div className="demo-readout">
        <span>
          lattice: C(0) <b>{fmt(base.C0, 3)}</b>, L(0) <b>{fmt(base.L0, 3)}</b> steps
        </span>
        <span>
          at p = <b>{fmt(p, 2)}</b>: C(p)/C(0) <b>{fmt(cr[pIdx], 3)}</b>, L(p)/L(0) <b>{fmt(lr[pIdx], 3)}</b>
          {Number.isFinite(lr[pIdx]) && ` (L = ${fmt(lr[pIdx] * base.L0, 3)} steps)`}
        </span>
        <span>
          {running ? 'computing… ' : ''}
          {done} of {MAX_REAL} random realizations per point
        </span>
      </div>
      <CodeBlock title="networkx" code={classicCode()} />
    </div>
  );
}
