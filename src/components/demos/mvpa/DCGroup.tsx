/**
 * Real data, every participant: the cross-validated AUC time course of the same decoder for each
 * ERP CORE participant (precomputed with MNE + scikit-learn, identical to the browser's decoder),
 * their mean ± SEM, and a one-sided cluster-based permutation test of AUC − 0.5 across participants.
 */
import { useEffect, useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { chainAdjacency, meanRows } from '../../../lib/dsp/decoding';
import { clusterTest1samp, tQuantile } from '../../../lib/dsp/sourceAnalysis';
import { loadDecodingGroup, type DecodingGroup } from '../../../lib/data/mvDecoding';
import { CurvePlot, Legend, WrapSeg } from './mvShared';
import { groupCode } from './code/decoding';

type Par = 'N170' | 'P3';

export default function DCGroup() {
  const [data, setData] = useState<DecodingGroup | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadDecodingGroup().then(setData, (e) => setError(String(e)));
  }, []);
  const [par, setPar] = useState<Par>('N170');
  const [hi, setHi] = useState(0);
  const g = data?.[par];

  const res = useMemo(() => {
    if (!g) return null;
    const S = g.subjects.length;
    const T = g.nTimes;
    const mean = meanRows(g.sliding);
    const sem = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      let v = 0;
      for (const r of g.sliding) v += (r[t] - mean[t]) ** 2;
      sem[t] = Math.sqrt(v / (S - 1) / S);
    }
    const X = g.sliding.map((r) => Float64Array.from(r, (v) => v - 0.5));
    const thr = tQuantile(0.1, S - 1); // one-sided p < .05
    const ct = clusterTest1samp(X, { threshold: thr, adjacency: chainAdjacency(T), nPermutations: 1000, tail: 1, seed: 1 });
    const mask = new Array<boolean>(T).fill(false);
    const sig = ct.clusters.map((c, i) => ({ c, p: ct.pvals[i] })).filter((x) => x.p < 0.05);
    for (const { c } of sig) for (const i of c.idx) mask[i] = true;
    const peak = mean.reduce((b, v, i) => (v > mean[b] ? i : b), 0);
    const peaks = g.sliding.map((r) => Math.max(...r));
    return { mean, sem, mask, sig, peak, thr, peaks, all: ct.clusters.map((c, i) => ({ c, p: ct.pvals[i] })) };
  }, [g]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg<Par>
        label="Component"
        options={[
          { value: 'N170', label: 'N170: faces vs cars' },
          { value: 'P3', label: 'P3: rare vs frequent letters' },
        ]}
        value={par}
        onChange={(v) => {
          setPar(v);
          setHi(0);
        }}
      />
      <Slider
        label={hi === 0 ? 'Highlight a participant: none' : `Highlight participant ${g?.subjects[hi - 1] ?? hi}`}
        value={hi}
        min={0}
        max={g?.subjects.length ?? 37}
        step={1}
        onChange={setHi}
      />
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!g || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading…</p>
      </div>
    );
  const tMs = g.timesMs;
  const S = g.subjects.length;
  const one = hi > 0 ? hi - 1 : -1;
  const sorted = [...res.peaks].sort((a, b) => a - b);
  return (
    <div>
      {controls}
      <div className="demo-panel-title">
        {S} participants, {g.labels[1]} vs {g.labels[0]}: cross-validated ROC AUC (shrinkage LDA, 5 folds)
      </div>
      <CurvePlot
        x={tMs}
        yDomain={[0.3, 1]}
        xLabel="Time from the stimulus (ms)"
        yLabel="ROC AUC"
        vlines={[{ x: 0 }]}
        hlines={[{ y: 0.5, label: 'chance' }]}
        bands={[{ lo: Array.from(res.mean, (m, t) => m - res.sem[t]), hi: Array.from(res.mean, (m, t) => m + res.sem[t]), color: 'var(--accent)', opacity: 0.3 }]}
        curves={[
          ...g.sliding.map((r) => ({ y: r, color: 'var(--text-muted)', width: 1, opacity: 0.28 })),
          ...(one >= 0 ? [{ y: g.sliding[one], color: 'var(--c-decide)', width: 2 }] : []),
          { y: res.mean, color: 'var(--accent)', width: 2.4 },
        ]}
        sig={[{ mask: res.mask, color: 'var(--c-pitfall)' }]}
      />
      <Legend
        items={[
          { label: 'each participant', color: 'var(--text-muted)' },
          { label: 'mean ± SEM', color: 'var(--accent)' },
          ...(one >= 0 ? [{ label: `participant ${g.subjects[one]}`, color: 'var(--c-decide)' }] : []),
          { label: 'significant cluster (one-sided, p < .05)', color: 'var(--c-pitfall)' },
        ]}
      />
      <p className="demo-readout">
        Group peak {fmt(res.mean[res.peak], 2)} at {Math.round(tMs[res.peak])} ms. Individual peaks range from {fmt(sorted[0], 2)} to {fmt(sorted[S - 1], 2)}.{' '}
        {res.sig.length
          ? res.sig
              .map(({ c, p }) => `Cluster ${Math.round(tMs[c.idx[0]])} to ${Math.round(tMs[c.idx[c.idx.length - 1]])} ms, p = ${p < 0.001 ? '< .001' : fmt(p, 2)}`)
              .join('; ') + '.'
          : 'No significant cluster.'}{' '}
        {one >= 0 && `Participant ${g.subjects[one]}: ${g.nTrials[one][1]} ${g.labels[1]} and ${g.nTrials[one][0]} ${g.labels[0]} trials, peak ${fmt(res.peaks[one], 2)}.`}
        <span className="demo-note">
          {' '}
          Cluster-forming threshold t({S - 1}) = {fmt(res.thr, 2)}, 1000 sign-flip permutations. A cluster’s extent is not a precise onset estimate (see Pitfalls).
        </span>
      </p>
      <CodeBlock title="MNE-Python: every participant, then the cluster test" code={groupCode({ paradigm: par, subjects: g.subjects, tail: 1 })} />
    </div>
  );
}
