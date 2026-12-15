/**
 * Real data: the same ERP CORE contrast over 28 channels × 0–600 ms, corrected nine ways. A table of
 * how many points each correction declares significant, over which times and channels, and the map
 * of the chosen one. The permutation corrections share 1000 sign flips, run in batches.
 */
import { useEffect, useMemo, useState } from 'react';
import { spatioTemporalAdjacency, toGraph, Workspace } from '../../../lib/dsp/tfce';
import CodeBlock from '../CodeBlock';
import { Segmented } from '../ui';
import { CC_LABEL, corrector } from './ccSim';
import { realCode } from './code/compareCorrections';
import TFChanTime from './TFChanTime';
import { DISPLAY_ORDER, ERPCORE_CREDIT, ERPCORE_NEIGHBORS, ST_PARADIGMS, chanTimeRows, loadDiff, type StDiff, type StParadigm } from './tfShared';

const N_PERM = 1000;
const METHODS = ['none', 'bonferroni', 'holm', 'fdr_bh', 'fdr_by', 'maxT', 'clu05', 'clu001', 'tfce'] as const;
type Method = (typeof METHODS)[number];
const LABEL: Record<Method, string> = { ...CC_LABEL, fdr_by: 'BY-FDR' };

interface State {
  key: StParadigm;
  done: number;
  total: number;
  t: Float64Array;
  masks: Record<Method, Uint8Array> | null;
  thr05: number;
  thr001: number;
}

export default function CCReal() {
  const [paradigm, setParadigm] = useState<StParadigm>('n170');
  const [data, setData] = useState<StDiff | null>(null);
  const [show, setShow] = useState<Method>('maxT');
  const [state, setState] = useState<State | null>(null);
  const cfg = ST_PARADIGMS.find((p) => p.value === paradigm)!;

  useEffect(() => {
    let live = true;
    setData(null);
    loadDiff(paradigm).then((d) => live && setData(d));
    return () => {
      live = false;
    };
  }, [paradigm]);

  const prep = useMemo(() => {
    if (!data || data.paradigm !== paradigm) return null;
    const { X, times } = chanTimeRows(data, 0, 0.6, 2);
    return {
      X,
      times: times.map((v) => v * 1000),
      G: toGraph(spatioTemporalAdjacency(times.length, ERPCORE_NEIGHBORS)),
    };
  }, [data, paradigm]);

  useEffect(() => {
    if (!prep) return;
    let live = true;
    const c = corrector(prep.X, prep.G, { nPerm: N_PERM, step: 0.2, seed: 1 }, new Workspace(prep.G.n));
    const base = {
      key: paradigm,
      total: c.total,
      t: c.t,
      thr05: c.thresholds.thr05,
      thr001: c.thresholds.thr001,
    };
    let done = 0;
    setState({ ...base, done: 0, masks: null });
    const step = () => {
      if (!live) return;
      c.run(done, done + 40);
      done = Math.min(c.total, done + 40);
      setState({ ...base, done, masks: done >= c.total ? c.masks() : null });
      if (done < c.total) setTimeout(step, 0);
    };
    const timer = setTimeout(step, 0);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [prep, paradigm]);

  const rows = useMemo(() => {
    if (!state?.masks || !prep) return null;
    return METHODS.map((m) => {
      const mask = state.masks![m];
      const ts = new Set<number>();
      const cs = new Set<number>();
      let nSig = 0;
      mask.forEach((v, j) => {
        if (v) {
          nSig++;
          ts.add(Math.floor(j / 28));
          cs.add(j % 28);
        }
      });
      const tt = [...ts].sort((a, b) => a - b);
      return {
        m,
        nSig,
        span: tt.length ? `${Math.round(prep.times[tt[0]])}–${Math.round(prep.times[tt[tt.length - 1]])} ms` : '–',
        nCh: cs.size,
      };
    });
  }, [state, prep]);

  const ready = state && prep && state.key === paradigm;
  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Effect (ERP CORE)"
          options={ST_PARADIGMS.map((p) => ({
            value: p.value,
            label: p.label,
          }))}
          value={paradigm}
          onChange={setParadigm}
        />
      </div>
      {ready ? (
        <>
          {rows ? (
            <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
              <table className="demo-table" style={{ fontSize: '0.85rem' }}>
                <thead>
                  <tr>
                    <th>correction</th>
                    <th>significant points</th>
                    <th>time span</th>
                    <th>channels</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.m} style={r.m === show ? { fontWeight: 600 } : undefined} onClick={() => setShow(r.m)}>
                      <td>{LABEL[r.m]}</td>
                      <td>{r.nSig}</td>
                      <td>{r.span}</td>
                      <td>{r.nCh}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="demo-readout">
              <span>
                running… {state!.done} of {state!.total} sign flips
              </span>
            </div>
          )}
          <div className="demo-controls">
            <Segmented label="Map" options={METHODS.map((m) => ({ value: m, label: LABEL[m] }))} value={show} onChange={setShow} />
          </div>
          <TFChanTime
            values={state!.t}
            nCh={28}
            channels={data!.channels}
            order={DISPLAY_ORDER}
            times={prep!.times}
            mask={state!.masks ? Array.from(state!.masks[show], (v) => v === 1) : null}
            colorbarLabel="t"
            title={`${cfg.label}, ${cfg.contrast}: t, outlined where significant (${LABEL[show]})`}
            height={400}
          />
          <p className="demo-note">
            Real data: ERP CORE {cfg.label}, {data!.diff.length} participants, {cfg.contrast}, 28 electrodes, 0–600 ms at 128 Hz ({prep!.times.length * 28} tests). One-sample
            t-tests; Bonferroni, Holm, Benjamini–Hochberg and Benjamini–Yekutieli on parametric p-values; maxT, cluster mass (|t| &gt; {state!.thr05.toFixed(2)} and &gt;{' '}
            {state!.thr001.toFixed(2)}) and TFCE (E = 0.5, H = 2, step 0.2) with the same {N_PERM} sign flips. {ERPCORE_CREDIT}
          </p>
        </>
      ) : (
        <p className="demo-note">Loading ERP CORE…</p>
      )}
      <CodeBlock code={realCode(paradigm)} title="Python: the same corrections" />
    </div>
  );
}
