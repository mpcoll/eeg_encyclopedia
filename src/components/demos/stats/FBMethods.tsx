/**
 * fdr-bonferroni: one real ERP CORE contrast tested at every channel and time point, corrected
 * with Bonferroni, Holm, Benjamini–Hochberg, Benjamini–Yekutieli or the permutation maximum |t|.
 */
import { useMemo, useState } from 'react';
import { correctP, maxTTest1samp, percentileSorted, tOneSample, tThreshold, tToP, type CorrectionMethod } from '../../../lib/dsp/massUnivariate';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider } from '../ui';
import { fbMethodsCode } from './code/statsPy';
import { PARADIGM_INFO, StatRaster, differenceRows, frontToBack, useDebounced, useErpcore, type StatsParadigm } from './statsShared';

const N_PERM = 1000;
type Method = CorrectionMethod | 'maxt';
const METHODS: { key: Method; label: string; long: string }[] = [
  { key: 'none', label: 'none', long: 'uncorrected p < α' },
  { key: 'bonferroni', label: 'Bonferroni', long: 'Bonferroni' },
  { key: 'holm', label: 'Holm', long: 'Holm (step-down Bonferroni)' },
  { key: 'maxt', label: 'maxT', long: 'permutation maximum |t|' },
  { key: 'fdr_bh', label: 'BH', long: 'FDR, Benjamini–Hochberg' },
  { key: 'fdr_by', label: 'BY', long: 'FDR, Benjamini–Yekutieli' },
];

export default function FBMethods() {
  const [paradigm, setParadigm] = useState<StatsParadigm>('p3');
  const avg = useErpcore(paradigm);
  const [nSubj, setNSubj] = useState(12);
  const [alphaKey, setAlphaKey] = useState<'0.05' | '0.01'>('0.05');
  const [method, setMethod] = useState<Method>('fdr_bh');
  const alpha = Number(alphaKey);
  const nSubjD = useDebounced(nSubj);

  const res = useMemo(() => {
    if (!avg) return null;
    const n = Math.min(nSubjD, avg.data[0].length);
    const X = differenceRows(avg, n);
    const nT = avg.times.length;
    const t = tOneSample(X);
    const p = tToP(t, n - 1);
    const mt = maxTTest1samp(X, { nPermutations: N_PERM, seed: 1 });
    const reject: Record<Method, Uint8Array> = {} as Record<Method, Uint8Array>;
    for (const m of METHODS) reject[m.key] = m.key === 'maxt' ? Uint8Array.from(mt.p, (v) => (v <= alpha ? 1 : 0)) : correctP(p, m.key as CorrectionMethod, alpha).reject;
    const rows = METHODS.map((m) => {
      const r = reject[m.key];
      let count = 0;
      let pre = 0;
      let first = Infinity;
      let minT = Infinity;
      for (let i = 0; i < r.length; i++) {
        if (!r[i]) continue;
        count++;
        const ti = avg.times[i % nT];
        if (ti < 0) pre++;
        else first = Math.min(first, ti);
        minT = Math.min(minT, Math.abs(t[i]));
      }
      return { ...m, count, pre, first, minT };
    });
    return {
      n,
      t,
      reject,
      rows,
      maxtCrit: percentileSorted(mt.H0, 100 * (1 - alpha)),
      bonfCrit: tThreshold(alpha / t.length, n - 1),
      m: t.length,
      exact: mt.exact,
    };
  }, [avg, nSubjD, alpha]);

  if (!avg || !res) return <p className="demo-note">Loading ERP CORE {PARADIGM_INFO[paradigm].label}…</p>;
  const info = PARADIGM_INFO[paradigm];
  const nMax = avg.data[0].length;
  const names = avg.meta.channels_mne;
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
        <Segmented
          label="α"
          options={[
            { value: '0.05', label: '.05' },
            { value: '0.01', label: '.01' },
          ]}
          value={alphaKey}
          onChange={setAlphaKey}
        />
        <Segmented label="Correction" options={METHODS.map((m) => ({ value: m.key, label: m.label }))} value={method} onChange={setMethod} />
      </div>
      <StatRaster
        values={res.t}
        nCh={names.length}
        times={avg.times}
        channels={names}
        order={frontToBack(avg)}
        vmax={8}
        mask={res.reject[method]}
        colorbarLabel="t"
        title={`${info.label}, ${res.n} participants: significant with ${METHODS.find((m) => m.key === method)!.long} in colour`}
      />
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Correction</th>
              <th>significant points (of {res.m})</th>
              <th>smallest significant |t|</th>
              <th>before 0 ms</th>
              <th>first after 0 ms</th>
            </tr>
          </thead>
          <tbody>
            {res.rows.map((r) => (
              <tr key={r.key} style={r.key === method ? { fontWeight: 600 } : undefined}>
                <td>{r.long}</td>
                <td>{r.count}</td>
                <td>{r.count ? r.minT.toFixed(2) : '–'}</td>
                <td>{r.pre}</td>
                <td>{isFinite(r.first) ? `${Math.round(r.first * 1000)} ms` : '–'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>
          Bonferroni critical |t|: <b>{res.bonfCrit.toFixed(2)}</b>
        </span>
        <span>
          maxT critical |t|: <b>{res.maxtCrit.toFixed(2)}</b> ({res.exact ? 'all' : N_PERM} sign flips)
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE {info.label}, first {res.n} of {nMax} participants, 28 channels × 256 samples from −200 to 800 ms, a paired t-test at every point. Rows run front (top)
        to back. Points before 0 ms are a rough check: the baseline was subtracted, so an effect there is almost certainly a false positive (or a slow drift). The maxT test uses{' '}
        {N_PERM} random sign flips (seed 1); the others need only the p-values.
      </p>
      <CodeBlock
        title="scipy + statsmodels + MNE-Python: the same tests"
        code={fbMethodsCode({
          paradigm: info.py,
          subjects: avg.meta.subjects.slice(0, res.n),
          alpha,
          nPerm: N_PERM,
        })}
      />
    </div>
  );
}
