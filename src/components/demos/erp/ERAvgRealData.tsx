/**
 * Real data: how the precision (SME) and reliability of a P3 mean amplitude grow with the number of
 * trials, in the ERP CORE oddball task (34 participants, Pz, single trials).
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreTrials, meanInWindow, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { rng } from '../../../lib/dsp/random';
import { realDataCode } from './code/erpAveraging';

type Cond = 'rare' | 'frequent';
const WIN: [number, number] = [300, 600];
const REPS = 60;

function shuffled(n: number, rand: () => number): number[] {
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
const avgOf = (y: number[]) => y.reduce((s, v) => s + v, 0) / y.length;
function sd(y: number[]) {
  const m = avgOf(y);
  return Math.sqrt(y.reduce((s, v) => s + (v - m) ** 2, 0) / (y.length - 1));
}
function corr(a: number[], b: number[]) {
  const ma = avgOf(a);
  const mb = avgOf(b);
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < a.length; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

/** Split-half reliability of an N-trial score, Spearman–Brown corrected, averaged over random splits. */
function splitHalf(scores: number[][], n: number, rand: () => number): number {
  let rSum = 0;
  for (let r = 0; r < REPS; r++) {
    const a: number[] = [];
    const b: number[] = [];
    for (const y of scores) {
      const idx = shuffled(y.length, rand).slice(0, n);
      const h = Math.floor(n / 2);
      a.push(avgOf(idx.slice(0, h).map((i) => y[i])));
      b.push(avgOf(idx.slice(h).map((i) => y[i])));
    }
    rSum += corr(a, b);
  }
  const rh = rSum / REPS;
  return (2 * rh) / (1 + rh);
}

export default function ERAvgRealData() {
  const [data, setData] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreTrials('p3').then(setData, (e) => setError(String(e)));
  }, []);
  const [cond, setCond] = useState<Cond>('rare');
  const [n, setN] = useState(10);
  const [subj, setSubj] = useState(0);
  const [seed, setSeed] = useState(1);

  /** Non-flagged trials and their single-trial mean amplitudes (300–600 ms), per participant. */
  const prep = useMemo(() => {
    if (!data) return null;
    const per = data.subjects.map((s) => {
      const trials = s.trials[cond].filter((_, i) => !s.flagged[cond][i]);
      return { subject: s.subject, trials, y: trials.map((x) => meanInWindow(x, data.times, WIN)) };
    });
    const nMax = Math.min(...per.map((p) => p.trials.length));
    return { per, nMax };
  }, [data, cond]);

  const N = prep ? Math.min(n, prep.nMax) : n;

  const curves = useMemo(() => {
    if (!prep) return null;
    const rand = rng(1000 + seed);
    const scores = prep.per.map((p) => p.y);
    const grid = Array.from(new Set([2, 4, 6, 8, 10, 12, 16, 20, 26, 32, 40, 50, 60, 80, 100, 123].filter((v) => v <= prep.nMax).concat([prep.nMax]))).sort((a, b) => a - b);
    const sds = scores.map(sd);
    const meanVar = avgOf(sds.map((v) => v * v));
    // True-score variance: variance of all-trial scores minus their mean squared SME.
    const full = scores.map(avgOf);
    const varFull = sd(full) ** 2;
    const varTrue = varFull - avgOf(sds.map((v, i) => (v * v) / scores[i].length));
    return {
      grid,
      rmsSme: grid.map((g) => Math.sqrt(meanVar / g)),
      rel: grid.map((g) => splitHalf(scores, g, rand)),
      relPred: grid.map((g) => varTrue / (varTrue + meanVar / g)),
      sdTrue: Math.sqrt(Math.max(0, varTrue)),
    };
  }, [prep, seed]);

  const current = useMemo(() => {
    if (!prep || !data) return null;
    const rand = rng(seed * 7919 + N);
    const picks = prep.per.map((p) => shuffled(p.trials.length, rand).slice(0, N));
    const smes = prep.per.map((p, k) => sd(picks[k].map((i) => p.y[i])) / Math.sqrt(N));
    const p = prep.per[subj];
    const nt = data.times.length;
    const avgN = new Float64Array(nt);
    const avgAll = new Float64Array(nt);
    for (const i of picks[subj]) for (let t = 0; t < nt; t++) avgN[t] += p.trials[i][t] / N;
    for (const x of p.trials) for (let t = 0; t < nt; t++) avgAll[t] += x[t] / p.trials.length;
    return {
      rmsSme: Math.sqrt(avgOf(smes.map((v) => v * v))),
      rel: splitHalf(prep.per.map((q) => q.y), N, rng(seed * 31 + N)),
      avgN,
      avgAll,
      scoreN: avgOf(picks[subj].map((i) => p.y[i])),
      smeN: smes[subj],
      scoreAll: avgOf(p.y),
      nAll: p.trials.length,
    };
  }, [prep, data, N, subj, seed]);

  const subjectNumber = prep ? prep.per[subj].subject : 1;
  const controls = (
    <div className="demo-controls">
      <Segmented<Cond>
        label="Trials"
        options={[
          { value: 'rare', label: 'Rare (P3)' },
          { value: 'frequent', label: 'Frequent' },
        ]}
        value={cond}
        onChange={setCond}
      />
      <Slider label="Trials per participant" value={N} min={2} max={prep?.nMax ?? 26} step={1} onChange={setN} />
      <Slider label="Participant shown" value={subj} min={0} max={(prep?.per.length ?? 34) - 1} step={1} format={(i) => (prep ? `${prep.per[i].subject}` : `${i + 1}`)} onChange={setSubj} />
      <div>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>New random draw</button>
      </div>
    </div>
  );
  const code = <CodeBlock code={realDataCode({ subject: subjectNumber, cond, nTrials: N, subjects: prep ? prep.per.map((q) => q.subject) : [subjectNumber] })} title="MNE-Python equivalent of the current settings" />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !prep || !curves || !current)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE trials…</p>
        {code}
      </div>
    );

  const A = 'var(--accent)';
  const M = 'var(--text-muted)';
  const tMs = Array.from(data.times, (t) => t * 1000);
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Participant {subjectNumber}: {N} random {cond} trials vs all {current.nAll}
      </div>
      <LinePlot
        x={tMs}
        height={220}
        xLabel="Time (ms)"
        yLabel="µV at Pz"
        yDomain={[-15, 30]}
        spans={[{ x0: WIN[0], x1: WIN[1], color: M }]}
        vlines={[{ x: 0, color: M }]}
        series={[
          { y: Array.from(current.avgAll), color: 'var(--text)', dashed: true },
          { y: Array.from(current.avgN), color: A },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>average of all trials (dashed)</span>
        <span style={{ ['--sw' as string]: A }}>average of {N} trials</span>
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Measurement error vs trials</div>
          <LinePlot
            x={curves.grid}
            width={400}
            height={210}
            xLabel="Trials per participant"
            yLabel="RMS(SME), µV"
            yDomain={[0, Math.ceil(curves.rmsSme[0])]}
            vlines={[{ x: N, color: M }]}
            series={[{ y: curves.rmsSme, color: A }]}
          />
        </div>
        <div>
          <div className="demo-panel-title">Reliability vs trials</div>
          <LinePlot
            x={curves.grid}
            width={400}
            height={210}
            xLabel="Trials per participant"
            yLabel="reliability"
            yDomain={[0, 1]}
            vlines={[{ x: N, color: M }]}
            series={[
              { y: curves.relPred, color: 'var(--text)', dashed: true },
              { y: curves.rel, color: A },
            ]}
          />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: A }}>measured (split-half, Spearman–Brown)</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>predicted from the SME (dashed)</span>
      </div>
      <div className="demo-readout">
        <span>
          participant {subjectNumber}: <b>{fmt(current.scoreN, 3)}</b> ± {fmt(current.smeN, 2)} µV (SME) with {N} trials; <b>{fmt(current.scoreAll, 3)}</b> µV with all
        </span>
        <span>
          RMS(SME) across {prep.per.length} participants <b>{fmt(current.rmsSme, 2)}</b> µV
        </span>
        <span>
          SD of true scores ≈ <b>{fmt(curves.sdTrue, 2)}</b> µV
        </span>
        <span>
          split-half reliability <b>{fmt(current.rel, 2)}</b>
        </span>
      </div>
      <p className="demo-note">
        Mean amplitude from 300 to 600 ms at Pz, the ERP CORE measurement, computed from {N} randomly drawn {cond} trials per participant (trials the
        authors flagged for artefacts left out). The SME of each participant is the SD of their single-trial mean amplitudes divided by √N. Reliability is
        the correlation across participants between scores from two random halves of the N trials, corrected to N trials with the Spearman–Brown
        formula and averaged over {REPS} random splits. The curves use at most {prep.nMax} trials, the smallest number any participant has.
      </p>
      {code}
    </div>
  );
}
