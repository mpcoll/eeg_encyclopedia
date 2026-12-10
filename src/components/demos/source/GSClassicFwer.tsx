/**
 * Simulated, in the spirit of Pantazis et al. (2005): many group experiments with no effect at
 * all (noise from the real ERP CORE noise covariance, dSPM on 28 electrodes, 1284 sources). How
 * often does each correction declare at least one source significant (the familywise error rate)?
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { vertexDistance } from '../../../lib/data/sourceModel';
import { clusterTest1samp, ico3Adjacency, tQuantile, ttest1samp } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { Segmented } from '../ui';
import { fwerCode } from './code/sourceGroupStats';
import { maxTNull, quantile, simulateGroup } from './gsSim';
import { useN170, useReady, useTemplate } from './saHooks';
import { cachedMinNorm, cachedMontage } from './saShared';

export const FW_N_EXP = 100;
export const FW_N_SUBJ = 16;
export const FW_PERM = 200;
const METHODS = [
  { key: 'unc', label: 'uncorrected, p < .05 at each source' },
  { key: 'bonf', label: 'Bonferroni over 1284 sources' },
  { key: 'maxt', label: 'permutation, maximum |t|' },
  { key: 'clus', label: 'cluster permutation (p < .01 to form clusters)' },
] as const;
type Key = (typeof METHODS)[number]['key'];

export default function GSClassicFwer() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const { n170 } = useN170();
  const [nExp, setNExp] = useState<'50' | '100' | '200'>('100');
  const [state, setState] = useState<{ done: number; hits: Record<Key, number>; meanBonf: number; meanMaxT: number } | null>(null);
  const run = useRef(0);

  const base = useMemo(() => {
    if (!ready || !mesh || !lf || !n170) return null;
    const lfm = cachedMontage(lf, n170.channels, 'erpcore28');
    const op = cachedMinNorm('erpcore28-n170cov', lfm, n170.noiseCov, 'dSPM');
    const ico3 = Array.from(mesh.ico3);
    // any ico-3 source will do: there is no effect
    return { lfm, op, adj: ico3Adjacency(mesh), source: ico3.reduce((b, v) => (vertexDistance(mesh, v, 0) < vertexDistance(mesh, b, 0) ? v : b), ico3[0]) };
  }, [ready, mesh, lf, n170]);

  useEffect(() => {
    if (!base || !mesh || !n170) return;
    const id = ++run.current;
    const total = Number(nExp);
    const hits: Record<Key, number> = { unc: 0, bonf: 0, maxt: 0, clus: 0 };
    let done = 0;
    let sumMaxT = 0;
    const tUnc = tQuantile(0.05, FW_N_SUBJ - 1);
    const tBonf = tQuantile(0.05 / 1284, FW_N_SUBJ - 1);
    const tClus = tQuantile(0.01, FW_N_SUBJ - 1);
    setState({ done: 0, hits: { ...hits }, meanBonf: tBonf, meanMaxT: 0 });
    const step = () => {
      if (id !== run.current) return;
      const until = Math.min(total, done + 5);
      for (; done < until; done++) {
        const X = simulateGroup(mesh, base.lfm, base.op, n170.noiseCov, { nSubjects: FW_N_SUBJ, amp: 0, jitter: 0, source: base.source, seed: 1000 + done });
        const t = ttest1samp(X);
        let mx = 0;
        for (const v of t) mx = Math.max(mx, Math.abs(v));
        if (mx > tUnc) hits.unc++;
        if (mx > tBonf) hits.bonf++;
        const thrMax = quantile(maxTNull(X, FW_PERM, 7 + done), 0.95);
        sumMaxT += thrMax;
        if (mx > thrMax) hits.maxt++;
        const ct = clusterTest1samp(X, { threshold: tClus, adjacency: base.adj, nPermutations: FW_PERM, seed: 7 + done });
        if (ct.pvals.some((p) => p < 0.05)) hits.clus++;
      }
      setState({ done, hits: { ...hits }, meanBonf: tBonf, meanMaxT: sumMaxT / done });
      if (done < total) setTimeout(step, 0);
    };
    setTimeout(step, 0);
    return () => {
      run.current++;
    };
  }, [base, mesh, n170, nExp]);

  const total = Number(nExp);
  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Null experiments" options={(['50', '100', '200'] as const).map((v) => ({ value: v, label: v }))} value={nExp} onChange={setNExp} />
      </div>
      {state ? (
        <>
          <table className="demo-table">
            <thead>
              <tr>
                <th>Correction</th>
                <th>experiments with ≥ 1 false positive</th>
              </tr>
            </thead>
            <tbody>
              {METHODS.map((m) => (
                <tr key={m.key}>
                  <td>{m.label}</td>
                  <td>
                    <b>{state.done ? Math.round((100 * state.hits[m.key]) / state.done) : 0}%</b> ({state.hits[m.key]} of {state.done})
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="demo-readout">
            <span>
              Bonferroni |t| &gt; <b>{state.meanBonf.toFixed(2)}</b>
            </span>
            <span>
              permutation maximum-|t| threshold, mean over experiments: <b>{state.meanMaxT ? state.meanMaxT.toFixed(2) : '…'}</b>
            </span>
            <span>{state.done < total ? `running… ${state.done} of ${total}` : 'done'}</span>
          </div>
          <p className="demo-note">
            Simulated: {FW_N_SUBJ} participants per experiment, no source at all, noise drawn from the real ERP CORE noise covariance of an average, dSPM on the 28 ERP CORE
            electrodes, 1284 sources; {FW_PERM} sign flips per permutation test. A correct 5% test should be wrong in about 5% of experiments (with 100 experiments, anything
            from about 1% to 9% is consistent with 5%).
          </p>
        </>
      ) : (
        <p className="demo-note">Loading…</p>
      )}
      <CodeBlock code={fwerCode(total)} title="MNE-Python: the same simulation" />
    </div>
  );
}
