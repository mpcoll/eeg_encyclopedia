/**
 * Real data: TFCE over channels × time. ERP CORE difference waves at 28 electrodes, 0–600 ms at
 * 128 Hz, one-sample t, TFCE with MNE's spatio-temporal adjacency (Delaunay neighbours at the same
 * time, the same channel at adjacent times), pointwise p-values from the maximum TFCE score over
 * sign flips, computed in small batches. A cluster-mass test with the same flips for comparison.
 */
import { useEffect, useMemo, useState } from 'react';
import { pFromNull, signFlips, spatioTemporalAdjacency, tfceScores, toGraph, ttest1samp, Workspace, findClusters, type Graph } from '../../../lib/dsp/tfce';
import { tQuantile } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { Segmented } from '../ui';
import { tfceMapCode } from './code/tfce';
import TFChanTime from './TFChanTime';
import { DISPLAY_ORDER, ERPCORE_CREDIT, ERPCORE_NEIGHBORS, ST_PARADIGMS, chanTimeRows, loadDiff, type StDiff, type StParadigm } from './tfShared';

const N_PERM = 1000;
const STEP = 0.2;
const DECIM = 2;
const TMAX = 0.6;

type Show = 't' | 'tfce';

interface MapState {
  key: string;
  done: number;
  t: Float64Array;
  score: Float64Array;
  H0tfce: Float64Array;
  H0clu: Float64Array;
  times: number[];
}

/** Largest |cluster mass| of a t map (0 if no point passes the threshold). */
function maxMass(t: Float64Array, G: Graph, thr: number): number {
  let best = 0;
  for (const c of findClusters(t, G, thr, 0)) if (Math.abs(c.mass) > Math.abs(best)) best = c.mass;
  return Math.abs(best);
}

export default function TFMap() {
  const [paradigm, setParadigm] = useState<StParadigm>('n170');
  const [show, setShow] = useState<Show>('tfce');
  const [data, setData] = useState<StDiff | null>(null);
  const [state, setState] = useState<MapState | null>(null);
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
    if (!data) return null;
    const { X, times } = chanTimeRows(data, 0, TMAX, DECIM);
    const G = toGraph(spatioTemporalAdjacency(times.length, ERPCORE_NEIGHBORS));
    return {
      X,
      times: times.map((v) => v * 1000),
      G,
      thr: tQuantile(0.05, X.length - 1),
    };
  }, [data]);

  useEffect(() => {
    if (!prep) return;
    let live = true;
    const { X, G, thr, times } = prep;
    const ws = new Workspace(G.n);
    const opts = { start: 0, step: STEP, tail: 0 as const };
    const t = ttest1samp(X);
    const raw = tfceScores(t, G, opts, ws);
    const score = Float64Array.from(raw, (v, i) => v * Math.sign(t[i]));
    const flips = signFlips(X.length, N_PERM, 0, 1);
    const H0tfce = new Float64Array(flips.length + 1);
    const H0clu = new Float64Array(flips.length + 1);
    H0tfce[0] = Math.max(...raw);
    H0clu[0] = maxMass(t, G, thr);
    const key = paradigm;
    let done = 0;
    setState({ key, done: 0, t, score, H0tfce, H0clu, times });
    const step = () => {
      if (!live) return;
      const end = Math.min(flips.length, done + 40);
      for (let k = done; k < end; k++) {
        const tp = ttest1samp(X, flips[k]);
        const sc = tfceScores(tp, G, opts, ws);
        let mx = 0;
        for (const v of sc) if (v > mx) mx = v;
        H0tfce[k + 1] = mx;
        H0clu[k + 1] = maxMass(tp, G, thr);
      }
      done = end;
      setState({ key, done, t, score, H0tfce, H0clu, times });
      if (done < flips.length) setTimeout(step, 0);
    };
    setTimeout(step, 0);
    return () => {
      live = false;
    };
  }, [prep, paradigm]);

  const total = N_PERM - 1;
  const ready = state && prep && state.key === paradigm && state.done >= total;
  const result = useMemo(() => {
    if (!ready || !state || !prep) return null;
    const pT = pFromNull(Float64Array.from(state.score, Math.abs), state.H0tfce, 1);
    const sigT = Array.from(pT, (v) => v < 0.05);
    const clusters = findClusters(state.t, prep.G, prep.thr, 0);
    const pc = pFromNull(clusters.map((c) => Math.abs(c.mass)), state.H0clu, 1);
    const sigC = new Array<boolean>(state.t.length).fill(false);
    clusters.forEach((c, i) => {
      if (pc[i] < 0.05) for (const k of c.indices) sigC[k] = true;
    });
    const nCh = 28;
    const summary = (sig: boolean[]) => {
      const tt = new Set<number>();
      const cc = new Set<number>();
      sig.forEach((s, k) => {
        if (s) {
          tt.add(Math.floor(k / nCh));
          cc.add(k % nCh);
        }
      });
      const ts = [...tt].sort((a, b) => a - b);
      return {
        n: sig.filter(Boolean).length,
        t0: ts.length ? state.times[ts[0]] : NaN,
        t1: ts.length ? state.times[ts[ts.length - 1]] : NaN,
        nCh: cc.size,
      };
    };
    return {
      sigT,
      sigC,
      sT: summary(sigT),
      sC: summary(sigC),
      nSigClusters: pc.filter((v) => v < 0.05).length,
    };
  }, [ready, state, prep]);

  const fmtSpan = (s: { n: number; t0: number; t1: number; nCh: number }) =>
    s.n ? `${s.n} points, ${Math.round(s.t0)}–${Math.round(s.t1)} ms, ${s.nCh} channels` : 'none';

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
        <Segmented
          label="Show"
          options={[
            { value: 'tfce', label: 'TFCE score' },
            { value: 't', label: 't' },
          ]}
          value={show}
          onChange={setShow}
        />
      </div>
      {state && prep && state.key === paradigm ? (
        <>
          <TFChanTime
            values={show === 'tfce' ? state.score : state.t}
            nCh={28}
            channels={data!.channels}
            order={DISPLAY_ORDER}
            times={state.times}
            mask={result ? (show === 'tfce' ? result.sigT : result.sigC) : null}
            colorbarLabel={show === 'tfce' ? 'TFCE score' : 't'}
            title={`${cfg.label}, ${cfg.contrast}: ${show === 'tfce' ? 'TFCE, outlined where p < .05' : 't, outlined: significant clusters (cluster mass)'}`}
            height={420}
          />
          <div className="demo-readout">
            {result ? (
              <>
                <span>
                  TFCE p &lt; .05: <b>{fmtSpan(result.sT)}</b>
                </span>
                <span>
                  cluster mass (|t| &gt; {prep.thr.toFixed(2)}): <b>{result.nSigClusters}</b> significant, <b>{fmtSpan(result.sC)}</b>
                </span>
              </>
            ) : (
              <span>running… {state.done} of {total} sign flips</span>
            )}
          </div>
          <p className="demo-note">
            Real data: ERP CORE {cfg.label}, {data!.diff.length} participants, {cfg.contrast}, 28 electrodes, 0–600 ms at 128 Hz ({state.times.length} time points,{' '}
            {state.times.length * 28} tests). Neighbours: the channel adjacency MNE finds for these electrodes (Delaunay triangulation, 3–7 neighbours each) at the same time point,
            and the same channel at the adjacent time points. TFCE with E = 0.5, H = 2, step 0.2, start 0; {N_PERM} sign flips (the observed data included) shared by TFCE and the
            cluster-mass test (cluster-forming threshold two-sided p &lt; .05). Faded cells are not significant. {ERPCORE_CREDIT}
          </p>
        </>
      ) : (
        <p className="demo-note">Loading ERP CORE…</p>
      )}
      <CodeBlock code={tfceMapCode(cfg, STEP, DECIM, TMAX)} title="MNE-Python: the same test" />
    </div>
  );
}
