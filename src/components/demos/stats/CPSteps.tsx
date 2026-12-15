/**
 * cluster-permutation: the cluster-based permutation test on real ERP CORE data, one step at a
 * time: t-map → threshold → clusters → cluster mass → permutation distribution → p-values.
 */
import { useEffect, useMemo, useState } from 'react';
import { ERPCORE_NEIGHBORS } from '../../../lib/data/erpcoreAdjacency';
import { clusterPermTest1samp, gridAdjacency, percentileSorted, tThreshold } from '../../../lib/dsp/massUnivariate';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider } from '../ui';
import { cpStepsCode } from './code/statsPy';
import { CLUSTER_COLORS, NullHistogram, PARADIGM_INFO, StatRaster, differenceRows, fmtP, frontToBack, useDebounced, useErpcore, type StatsParadigm } from './statsShared';

const N_PERM = 1000;
const P_LEVELS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.001, 0.0001];
const STEPS = [
  {
    label: '1 t-map',
    text: 'A paired t-test at every channel and time point: the same t-map as the point-wise corrections start from.',
  },
  {
    label: '2 threshold',
    text: 'Keep only the points whose |t| exceeds the cluster-forming threshold. This threshold is not a significance test; it only decides which points may join a cluster.',
  },
  {
    label: '3 clusters',
    text: 'Group supra-threshold points of the same sign that touch: the same channel at the next or previous sample, or a neighbouring channel at the same sample.',
  },
  {
    label: '4 mass',
    text: 'Score each cluster by its mass, the sum of its t-values. Only one number per cluster goes on to the test.',
  },
  {
    label: '5 permutations',
    text: 'Flip the sign of the difference in a random subset of participants (= swap their conditions), recompute the t-map and its clusters, and keep the largest |mass|. Repeat.',
  },
  {
    label: '6 p-values',
    text: 'Each observed cluster’s p-value is the share of permutations (the observed one included) whose largest |mass| is at least as large.',
  },
];

export default function CPSteps() {
  const [paradigm, setParadigm] = useState<StatsParadigm>('p3');
  const avg = useErpcore(paradigm);
  const [nSubj, setNSubj] = useState(12);
  const [pIdx, setPIdx] = useState(1);
  const [step, setStep] = useState(0);
  const [shown, setShown] = useState(N_PERM);
  const nSubjD = useDebounced(nSubj);
  const pIdxD = useDebounced(pIdx);
  const pThr = P_LEVELS[pIdxD];

  const res = useMemo(() => {
    if (!avg) return null;
    const n = Math.min(nSubjD, avg.data[0].length);
    const X = differenceRows(avg, n);
    const nCh = avg.meta.channels.length;
    const nT = avg.times.length;
    const adjacency = gridAdjacency(nCh, nT, ERPCORE_NEIGHBORS);
    const threshold = tThreshold(pThr, n - 1);
    const examples: { k: number; t: Float64Array }[] = [];
    const r = clusterPermTest1samp(X, {
      threshold,
      adjacency,
      nPermutations: N_PERM,
      seed: 1,
      onPermutation: (t, _s, k) => {
        if (k % 25 === 0) examples.push({ k: k + 1, t: Float64Array.from(t) });
      },
    });
    // Clusters ordered by |mass|; labels for the outline.
    const order = r.clusters.map((_, i) => i).sort((a, b) => Math.abs(r.clusters[b].stat) - Math.abs(r.clusters[a].stat));
    const label = new Int32Array(r.t.length).fill(-1);
    order.forEach((ci, rank) => {
      for (const i of r.clusters[ci].idx) label[i] = rank;
    });
    const supra = Uint8Array.from(r.t, (v) => (Math.abs(v) > threshold ? 1 : 0));
    const absH0 = Float64Array.from(r.H0, Math.abs).sort();
    return {
      n,
      r,
      order,
      label,
      supra,
      threshold,
      examples,
      absH0,
      crit: percentileSorted(absH0, 95),
      nT,
    };
  }, [avg, nSubjD, pThr]);

  // Step 5: reveal the permutation distribution progressively.
  useEffect(() => {
    if (step !== 4) {
      setShown(N_PERM);
      return;
    }
    setShown(1);
    let k = 1;
    const id = setInterval(() => {
      k = Math.min(N_PERM, k + 20);
      setShown(k);
      if (k >= N_PERM) clearInterval(id);
    }, 30);
    return () => clearInterval(id);
  }, [step, res]);

  if (!avg || !res) return <p className="demo-note">Loading ERP CORE {PARADIGM_INFO[paradigm].label}…</p>;
  const info = PARADIGM_INFO[paradigm];
  const names = avg.meta.channels_mne;
  const rowOrder = frontToBack(avg);
  const { r, order, label } = res;
  const nShowClusters = Math.min(5, order.length);
  // What the raster shows at each step.
  let values: ArrayLike<number> = r.t;
  let mask: ArrayLike<number> | null = null;
  let outline: Int32Array | null = null;
  let title = `${info.label} ${info.contrast}, ${res.n} participants: t-map`;
  if (step >= 1) {
    mask = res.supra;
    title = `|t| > ${res.threshold.toFixed(2)} (p < ${pThr} uncorrected, two-sided)`;
  }
  if (step >= 2) {
    outline = Int32Array.from(label, (v) => (v >= 0 && v < nShowClusters ? v : -1));
    title = `${r.clusters.length} clusters (the ${nShowClusters} largest outlined)`;
  }
  if (step === 4) {
    const ex = res.examples.filter((e) => e.k <= shown).at(-1) ?? res.examples[0];
    values = ex.t;
    mask = Uint8Array.from(ex.t, (v) => (Math.abs(v) > res.threshold ? 1 : 0));
    outline = null;
    title = `Permutation ${ex.k}: random sign flips, the same threshold`;
  }
  if (step === 5) {
    mask = new Uint8Array(r.t.length);
    r.clusters.forEach((c, ci) => {
      if (r.pvals[ci] <= 0.05) for (const i of c.idx) (mask as Uint8Array)[i] = 1;
    });
    const nSig = r.pvals.filter((p) => p <= 0.05).length;
    title = `${nSig} significant cluster${nSig === 1 ? '' : 's'} (p ≤ .05) in colour`;
  }
  const cl = (rank: number) => r.clusters[order[rank]];
  const pv = (rank: number) => r.pvals[order[rank]];
  const span = (rank: number) => {
    const idx = cl(rank).idx;
    let t0 = Infinity;
    let t1 = -Infinity;
    const chans = new Set<number>();
    for (const i of idx) {
      const t = i % res.nT;
      t0 = Math.min(t0, t);
      t1 = Math.max(t1, t);
      chans.add(Math.floor(i / res.nT));
    }
    return `${Math.round(avg.times[t0] * 1000)} to ${Math.round(avg.times[t1] * 1000)} ms, ${chans.size} ch`;
  };
  const nP = res.r.H0.length;
  const shownH0 = res.r.H0.subarray(0, step === 4 ? Math.min(shown, nP) : nP);
  const nMax = avg.data[0].length;
  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Data"
          options={(['p3', 'n400'] as StatsParadigm[]).map((v) => ({
            value: v,
            label: `${PARADIGM_INFO[v].label}: ${PARADIGM_INFO[v].contrast}`,
          }))}
          value={paradigm}
          onChange={setParadigm}
        />
        <Slider label="Participants" value={Math.min(nSubj, nMax)} min={6} max={nMax} onChange={setNSubj} />
        <Slider label="Cluster-forming p" value={pIdx} min={0} max={P_LEVELS.length - 1} format={(i) => String(P_LEVELS[i])} onChange={setPIdx} />
      </div>
      <div className="demo-controls">
        <Segmented
          label="Step"
          options={STEPS.map((_, i) => ({
            value: String(i),
            label: String(i + 1),
          }))}
          value={String(step)}
          onChange={(v) => setStep(Number(v))}
        />
        <div>
          <div className="demo-sub">&nbsp;</div>
          <button type="button" className="demo-button" disabled={step >= STEPS.length - 1} onClick={() => setStep(Math.min(STEPS.length - 1, step + 1))}>
            next step →
          </button>
        </div>
      </div>
      <p className="demo-note" style={{ minHeight: '2.6em' }}>
        <b>{STEPS[step].label.replace(/^\d /, `Step ${step + 1}, `)}.</b> {STEPS[step].text}
      </p>
      <StatRaster values={values} nCh={names.length} times={avg.times} channels={names} order={rowOrder} vmax={8} mask={mask} outline={outline} colorbarLabel="t" title={title} />
      {step >= 3 && step !== 4 && (
        <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
          <table className="demo-table">
            <thead>
              <tr>
                <th />
                <th>points</th>
                <th>mass (Σt)</th>
                <th>extent</th>
                {step === 5 && <th>p</th>}
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: nShowClusters }, (_, k) => (
                <tr key={k}>
                  <td>
                    <span
                      style={{
                        display: 'inline-block',
                        width: 12,
                        height: 12,
                        border: `2px solid ${CLUSTER_COLORS[k]}`,
                        verticalAlign: 'middle',
                      }}
                    />
                  </td>
                  <td>{cl(k).idx.length}</td>
                  <td>{cl(k).stat.toFixed(1)}</td>
                  <td>{span(k)}</td>
                  {step === 5 && <td style={pv(k) <= 0.05 ? { fontWeight: 600 } : undefined}>{fmtP(pv(k))}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {step >= 4 && (
        <NullHistogram
          values={Float64Array.from(shownH0, Math.abs)}
          xLabel="largest |cluster mass| in each permutation"
          title={step === 4 ? `Permutation distribution: ${shownH0.length} of ${nP}` : `Permutation distribution (${nP}, observed included)`}
          markers={[
            ...(step === 5
              ? [
                  {
                    x: res.crit,
                    label: `95th percentile ${res.crit.toFixed(0)}`,
                    color: 'var(--text-muted)',
                  },
                ]
              : []),
            ...Array.from({ length: Math.min(3, nShowClusters) }, (_, k) => ({
              x: Math.abs(cl(k).stat),
              label: `cluster ${k + 1}: ${Math.abs(cl(k).stat).toFixed(0)}`,
              color: CLUSTER_COLORS[k],
            })),
          ]}
          xMax={Math.max(...Array.from(r.H0, Math.abs), ...(nShowClusters ? [Math.abs(cl(0).stat)] : []))}
        />
      )}
      <p className="demo-note">
        Real data: ERP CORE {info.label}, first {res.n} of {nMax} participants, 28 channels × 256 samples from −200 to 800 ms, two-sided test,{' '}
        {r.exact ? `all ${nP} distinct sign-flip patterns (with this few participants, an exact test)` : `${N_PERM} random sign flips (seed 1)`}. Channel neighbours are those
        MNE-Python finds for these 28 electrodes (69 pairs). The observed largest cluster is the first entry of the permutation distribution, so no p-value is below 1/{nP}.
      </p>
      <CodeBlock
        title="MNE-Python: the same test"
        code={cpStepsCode({
          paradigm: info.py,
          subjects: avg.meta.subjects.slice(0, res.n),
          pThresh: pThr,
          nPerm: N_PERM,
        })}
      />
    </div>
  );
}
