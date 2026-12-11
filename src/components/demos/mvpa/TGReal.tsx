/**
 * Real temporal generalization: ERP CORE N170 (faces vs cars) and P3 (rare vs frequent), mean over
 * participants with a cluster-based permutation test over the whole train × test matrix; or one
 * participant's matrix decoded live in the browser.
 */
import { useEffect, useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { generalizationScores, gridAdjacency, makeLda, meanRows, stratifiedKFold, withScaler } from '../../../lib/dsp/decoding';
import { clusterTest1samp, tQuantile } from '../../../lib/dsp/sourceAnalysis';
import { loadDecodingGroup, loadN170Live, type DecodingGroup, type N170Live } from '../../../lib/data/mvDecoding';
import { CurvePlot, Legend, Pair, TGMatrix, WrapSeg } from './mvShared';
import { tgRealCode } from './code/decoding';

type View = 'N170' | 'P3' | 'live0' | 'live1';

interface Shown {
  M: Float64Array;
  timesMs: number[];
  mask?: boolean[];
  sem?: Float64Array;
  n: number;
  label: string;
  pvals?: number[];
}

export default function TGReal() {
  const [group, setGroup] = useState<DecodingGroup | null>(null);
  const [live, setLive] = useState<N170Live | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadDecodingGroup().then(setGroup, (e) => setError(String(e)));
  }, []);
  const [view, setView] = useState<View>('N170');
  const [trainIdx, setTrainIdx] = useState(13);
  useEffect(() => {
    if ((view === 'live0' || view === 'live1') && !live) loadN170Live().then(setLive, (e) => setError(String(e)));
  }, [view, live]);

  const [shown, setShown] = useState<Shown | null>(null);
  useEffect(() => {
    setShown(null);
    if (!group) return;
    const id = setTimeout(() => {
      if (view === 'N170' || view === 'P3') {
        const g = group[view];
        const T = g.nTimes;
        const S = g.subjects.length;
        const M = meanRows(g.gen);
        const sem = new Float64Array(T * T);
        for (let k = 0; k < T * T; k++) {
          let v = 0;
          for (const r of g.gen) v += (r[k] - M[k]) ** 2;
          sem[k] = Math.sqrt(v / (S - 1) / S);
        }
        const ct = clusterTest1samp(
          g.gen.map((r) => Float64Array.from(r, (v) => v - 0.5)),
          { threshold: tQuantile(0.05, S - 1), adjacency: gridAdjacency(T), nPermutations: 500, tail: 0, seed: 1 },
        );
        const mask = new Array<boolean>(T * T).fill(false);
        ct.clusters.forEach((c, i) => {
          if (ct.pvals[i] < 0.05) for (const k of c.idx) mask[k] = true;
        });
        setShown({ M, timesMs: g.timesMs, mask, sem, n: S, label: `${view}, mean of ${S} participants`, pvals: ct.pvals.filter((p) => p < 0.05) });
      } else if (live) {
        const s = live.subjects[view === 'live0' ? 0 : 1];
        const M = generalizationScores(s.ep, s.y, withScaler(makeLda()), stratifiedKFold(s.y, 5, { shuffle: true, seed: s.subject }));
        setShown({ M, timesMs: live.timesMs, n: 1, label: `N170, participant ${s.subject} (live)` });
      }
    }, 30);
    return () => clearTimeout(id);
  }, [group, live, view]);

  const T = shown?.timesMs.length ?? 36;
  const ti = Math.min(trainIdx, T - 1);
  const curves = useMemo(() => {
    if (!shown) return null;
    const diag = Array.from({ length: T }, (_, i) => shown.M[i * T + i]);
    const row = Array.from(shown.M.subarray(ti * T, (ti + 1) * T));
    const rowSem = shown.sem ? Array.from(shown.sem.subarray(ti * T, (ti + 1) * T)) : null;
    const rowMask = shown.mask ? shown.mask.slice(ti * T, (ti + 1) * T) : null;
    return { diag, row, rowSem, rowMask };
  }, [shown, ti, T]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg<View>
        label="Data"
        options={[
          { value: 'N170', label: 'N170 group (37)' },
          { value: 'P3', label: 'P3 group (34)' },
          { value: 'live0', label: 'N170, participant 36' },
          { value: 'live1', label: 'N170, participant 39' },
        ]}
        value={view}
        onChange={setView}
      />
      <Slider label={`Training time: ${shown ? Math.round(shown.timesMs[ti]) : '…'} ms`} value={ti} min={0} max={T - 1} step={1} onChange={setTrainIdx} />
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  const paradigm = view === 'P3' ? 'P3' : 'N170';
  const code = group ? <CodeBlock title="MNE-Python: generalization matrices for every participant, then the cluster test" code={tgRealCode({ paradigm, subjects: group[paradigm].subjects })} /> : null;
  if (!shown || !curves)
    return (
      <div>
        {controls}
        <p className="demo-readout">{group ? 'Computing…' : 'Loading…'}</p>
        {code}
      </div>
    );
  const sigTest = curves.rowMask ? curves.rowMask.filter(Boolean).length : 0;
  const dt = shown.timesMs[1] - shown.timesMs[0];
  return (
    <div>
      {controls}
      <Pair>
        <div>
          <TGMatrix matrix={shown.M} timesMs={shown.timesMs} spread={shown.n > 1 ? 0.25 : 0.4} mask={shown.mask} trainIdx={ti} onPick={setTrainIdx} title={shown.label} />
        </div>
        <div>
          <CurvePlot
            x={shown.timesMs}
            yDomain={shown.n > 1 ? [0.4, 0.8] : [0.2, 1]}
            width={420}
            height={300}
            title={`Trained at ${Math.round(shown.timesMs[ti])} ms, tested everywhere`}
            xLabel="Testing time (ms)"
            yLabel="ROC AUC"
            hlines={[{ y: 0.5 }]}
            vlines={[{ x: shown.timesMs[ti] }]}
            bands={curves.rowSem ? [{ lo: curves.row.map((v, k) => v - curves.rowSem![k]), hi: curves.row.map((v, k) => v + curves.rowSem![k]), color: 'var(--c-decide)', opacity: 0.25 }] : []}
            curves={[
              { y: curves.diag, color: 'var(--accent)', width: 2.2 },
              { y: curves.row, color: 'var(--c-decide)', width: 2, dashed: true },
            ]}
            sig={curves.rowMask ? [{ mask: curves.rowMask, color: 'var(--c-pitfall)' }] : undefined}
          />
          <Legend
            items={[
              { label: 'diagonal', color: 'var(--accent)' },
              { label: `row trained at ${Math.round(shown.timesMs[ti])} ms${shown.sem ? ' (± SEM)' : ''}`, color: 'var(--c-decide)', dashed: true },
              ...(curves.rowMask ? [{ label: 'inside a significant cluster', color: 'var(--c-pitfall)' }] : []),
            ]}
          />
        </div>
      </Pair>
      <p className="demo-readout">
        Diagonal peak {fmt(Math.max(...curves.diag), 2)} at {Math.round(shown.timesMs[curves.diag.indexOf(Math.max(...curves.diag))])} ms. The decoder trained at{' '}
        {Math.round(shown.timesMs[ti])} ms {shown.mask ? (sigTest > 0 ? `is inside a significant cluster at ${sigTest} testing times (≈ ${Math.round(sigTest * dt)} ms)` : 'is not inside any significant cluster') : `scores above 0.6 at ${curves.row.filter((v) => v > 0.6).length} testing times`}.{' '}
        {shown.mask && (
          <span className="demo-note">
            Outline: clusters with p &lt; .05 (cluster-forming threshold p &lt; .05 two-sided, 500 sign-flip permutations, neighbours share an edge of the matrix).
          </span>
        )}
        {shown.n === 1 && <span className="demo-note">One participant is noisy: compare with the group matrix before reading structure into it.</span>}
      </p>
      {code}
    </div>
  );
}
