/**
 * multiple-comparisons: ERP CORE N400 differences with the conditions swapped in a random half of
 * the participants (no true effect left), or independent noise of the same size. How many tests
 * come out 'significant', and how often does an experiment find at least one?
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { tOneSample, tThreshold, tToP } from '../../../lib/dsp/massUnivariate';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider, seriesColors } from '../ui';
import { mcNoiseCode } from './code/statsPy';
import { StatRaster, differenceRows, frontToBack, useErpcore } from './statsShared';

const N_EXP = 200;
const CH_SETS = { '1': 1, '5': 5, '13': 13, '28': 28 } as const;
type ChKey = keyof typeof CH_SETS;
const WINDOWS = {
  pt: { label: '400', win: [0.398, 0.402] },
  w200: { label: '300–500', win: [0.3, 0.5] },
  w400: { label: '200–600', win: [0.2, 0.6] },
  w800: { label: '0–800', win: [0, 0.8] },
  all: { label: '−200–800', win: [-0.2, 0.8] },
} as const;
type WinKey = keyof typeof WINDOWS;
type DataKey = 'erp' | 'noise';

/** Fill the gaps of a sparse series by linear interpolation in log x (NaN outside its own points). */
function along(x: number[], y: number[]): number[] {
  const known = y.map((v, i) => (Number.isFinite(v) ? i : -1)).filter((i) => i >= 0);
  return y.map((v, i) => {
    if (Number.isFinite(v)) return v;
    const a = [...known].reverse().find((k) => k < i);
    const b = known.find((k) => k > i);
    if (a === undefined || b === undefined) return NaN;
    const w = (Math.log(x[i]) - Math.log(x[a])) / (Math.log(x[b]) - Math.log(x[a]) || 1);
    return y[a] + w * (y[b] - y[a]);
  });
}

export default function MCNoise() {
  const avg = useErpcore('n400');
  const [data, setData] = useState<DataKey>('erp');
  const [chKey, setChKey] = useState<ChKey>('13');
  const [winKey, setWinKey] = useState<WinKey>('w800');
  const [exp, setExp] = useState(1);
  const [curve, setCurve] = useState<{
    done: number;
    unc: number[];
    bonf: number[];
  } | null>(null);
  const run = useRef(0);

  const base = useMemo(() => {
    if (!avg) return null;
    const X = differenceRows(avg, avg.data[0].length);
    const nCh = avg.meta.channels.length;
    const nT = avg.times.length;
    const names = avg.meta.channels_mne ?? avg.meta.channels;
    // Channels ordered by distance from CPz (the authors' N400 site), nearest first.
    const u = avg.meta.u as unknown as number[][];
    const cpz = names.indexOf('CPz');
    const near = names
      .map((_, i) => i)
      .sort((a, b) => {
        const d = (i: number) => (u[i][0] - u[cpz][0]) ** 2 + (u[i][1] - u[cpz][1]) ** 2 + (u[i][2] - u[cpz][2]) ** 2;
        return d(a) - d(b);
      });
    return {
      X,
      nCh,
      nT,
      names,
      near,
      order: frontToBack(avg),
      times: avg.times,
    };
  }, [avg]);

  // Every combination of channel set and window: its tests (indices) and their number.
  const combos = useMemo(() => {
    if (!base) return [];
    const out: { ch: ChKey; win: WinKey; m: number; idx: Int32Array }[] = [];
    for (const ch of Object.keys(CH_SETS) as ChKey[])
      for (const win of Object.keys(WINDOWS) as WinKey[]) {
        const [lo, hi] = WINDOWS[win].win;
        const ts: number[] = [];
        base.times.forEach((t, i) => t >= lo - 1e-6 && t <= hi + 1e-6 && ts.push(i));
        const chs = base.near.slice(0, CH_SETS[ch]);
        const idx = new Int32Array(chs.length * ts.length);
        let k = 0;
        for (const c of chs) for (const t of ts) idx[k++] = c * base.nT + t;
        out.push({ ch, win, m: idx.length, idx });
      }
    return out;
  }, [base]);

  /** The rows of null experiment e (1-based seeds as in the code panel). */
  const nullRows = (e: number): Float64Array[] => {
    if (!base) return [];
    if (data === 'erp') {
      const rand = rng(1000 + e);
      return base.X.map((row) => {
        const s = rand() < 0.5 ? -1 : 1;
        return s === 1 ? row : row.map((v) => -v);
      });
    }
    const g = gaussian(rng(5000 + e));
    return base.X.map((row) => Float64Array.from(row, () => g()));
  };

  // Familywise error over N_EXP null experiments, for every combination (in small batches).
  useEffect(() => {
    if (!base || !combos.length) return;
    const id = ++run.current;
    const unc = new Array(combos.length).fill(0);
    const bonf = new Array(combos.length).fill(0);
    const n = base.X.length;
    const tc = tThreshold(0.05, n - 1);
    const tb = combos.map((c) => tThreshold(0.05 / c.m, n - 1));
    let done = 0;
    setCurve(null);
    const step = () => {
      if (id !== run.current) return;
      const until = Math.min(N_EXP, done + (data === 'erp' ? 20 : 5));
      for (; done < until; done++) {
        const t = tOneSample(nullRows(done));
        combos.forEach((c, k) => {
          let mx = 0;
          for (const i of c.idx) mx = Math.max(mx, Math.abs(t[i]));
          if (mx > tc) unc[k]++;
          if (mx > tb[k]) bonf[k]++;
        });
      }
      setCurve({ done, unc: [...unc], bonf: [...bonf] });
      if (done < N_EXP) setTimeout(step, 0);
    };
    setTimeout(step, 0);
    return () => {
      run.current++;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, combos, data]);

  const view = useMemo(() => {
    if (!base || !combos.length) return null;
    const combo = combos.find((c) => c.ch === chKey && c.win === winKey)!;
    const n = base.X.length;
    const t = tOneSample(nullRows(exp - 1));
    const p = tToP(t, n - 1);
    const inSet = new Uint8Array(t.length);
    for (const i of combo.idx) inSet[i] = 1;
    const mask = new Uint8Array(t.length);
    const outline = new Int32Array(t.length).fill(-1);
    let nSig = 0;
    let pMin = 1;
    for (const i of combo.idx) {
      outline[i] = 0;
      if (p[i] < 0.05) {
        mask[i] = 1;
        nSig++;
      }
      pMin = Math.min(pMin, p[i]);
    }
    return { combo, t, mask, outline, nSig, pMin, n };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, combos, chKey, winKey, exp, data]);

  if (!base || !view) return <p className="demo-note">Loading ERP CORE N400…</p>;
  const sorted = combos.map((c, k) => ({ m: c.m, k })).sort((a, b) => a.m - b.m);
  const ms = sorted.map((d) => d.m);
  const cur = combos.indexOf(view.combo);
  const done = curve?.done ?? 0;
  const subjects = avg!.meta.subjects;
  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Data"
          options={[
            { value: 'erp', label: 'N400, shuffled' },
            { value: 'noise', label: 'independent noise' },
          ]}
          value={data}
          onChange={setData}
        />
        <Segmented
          label="Channels (nearest CPz first)"
          options={(Object.keys(CH_SETS) as ChKey[]).map((v) => ({
            value: v,
            label: v,
          }))}
          value={chKey}
          onChange={setChKey}
        />
        <Segmented
          label="Time window (ms)"
          options={(Object.keys(WINDOWS) as WinKey[]).map((v) => ({
            value: v,
            label: WINDOWS[v].label,
          }))}
          value={winKey}
          onChange={setWinKey}
        />
        <Slider label="Null experiment" value={exp} min={1} max={N_EXP} onChange={setExp} />
      </div>
      <StatRaster
        values={view.t}
        nCh={base.nCh}
        times={base.times}
        channels={base.names}
        order={base.order}
        vmax={5}
        mask={view.mask}
        outline={view.outline}
        outlineColors={['var(--text)']}
        colorbarLabel="t"
        title={`Null experiment ${exp}: tests inside the outline, p < .05 uncorrected in colour`}
      />
      <div className="demo-readout">
        <span>
          tests: <b>{view.combo.m}</b>
        </span>
        <span>
          ‘significant’ at p &lt; .05: <b>{view.nSig}</b> (chance expects {(0.05 * view.combo.m).toFixed(1)})
        </span>
        <span>
          smallest p: <b>{view.pMin < 0.001 ? view.pMin.toExponential(1) : view.pMin.toFixed(3)}</b>
        </span>
      </div>
      <LinePlot
        x={ms}
        xLog
        xLabel="number of tests (channels × time points)"
        yLabel="experiments with ≥ 1 ‘effect’"
        yDomain={[0, 1]}
        height={250}
        series={[
          {
            y: ms.map((m) => 1 - 0.95 ** m),
            label: 'independent tests: 1 − 0.95^m',
            color: 'var(--text-muted)',
            dashed: true,
          },
          ...(Object.keys(CH_SETS) as ChKey[]).map((ch, j) => ({
            // uncorrected, one line per channel set (windows nested in time)
            y: done
              ? along(
                  ms,
                  sorted.map((d) => (combos[d.k].ch === ch ? curve!.unc[d.k] / done : NaN)),
                )
              : ms.map(() => NaN),
            label: `uncorrected, ${ch} channel${ch === '1' ? '' : 's'}`,
            color: seriesColors[[1, 2, 3, 4][j]],
          })),
          {
            y: sorted.map((d) => (done ? curve!.bonf[d.k] / done : NaN)),
            label: 'Bonferroni',
            color: 'var(--accent)',
          },
        ]}
        vlines={[{ x: view.combo.m, label: 'this choice' }]}
        dots={
          done
            ? [
                {
                  x: view.combo.m,
                  y: curve!.unc[cur] / done,
                  color: seriesColors[[1, 2, 3, 4][(Object.keys(CH_SETS) as ChKey[]).indexOf(chKey)]],
                },
                {
                  x: view.combo.m,
                  y: curve!.bonf[cur] / done,
                  color: 'var(--accent)',
                },
              ]
            : []
        }
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>independent tests, 1 − 0.95^m</span>
        {(Object.keys(CH_SETS) as ChKey[]).map((ch, j) => (
          <span key={ch} style={{ ['--sw' as string]: seriesColors[[1, 2, 3, 4][j]] }}>
            uncorrected, {ch} channel{ch === '1' ? '' : 's'}
          </span>
        ))}
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>Bonferroni, p &lt; .05/m</span>
      </div>
      <div className="demo-readout">
        <span>
          this choice, uncorrected: <b>{done ? Math.round((100 * curve!.unc[cur]) / done) : '…'}%</b> of experiments
        </span>
        <span>
          Bonferroni: <b>{done ? ((100 * curve!.bonf[cur]) / done).toFixed(1) : '…'}%</b>
        </span>
        <span>{done < N_EXP ? `running… ${done} of ${N_EXP}` : `${N_EXP} null experiments`}</span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE N400, {view.n} participants, unrelated − related, 28 channels × 256 samples (256 Hz). In each null experiment the two conditions are swapped in a random
        half of the participants, which removes the effect but keeps the real correlations across channels and time. ‘Independent noise’ replaces the data with unrelated Gaussian
        values of the same shape. With 200 experiments a true rate of 5% is observed anywhere between about 2% and 8%.
      </p>
      {data === 'erp' ? (
        <CodeBlock
          title="MNE-Python + scipy: the same null experiments"
          code={mcNoiseCode({
            subjects,
            channels: base.near.slice(0, CH_SETS[chKey]).map((i) => base.names[i]),
            win: [...WINDOWS[winKey].win] as [number, number],
            nExp: N_EXP,
            exp,
          })}
        />
      ) : (
        <p className="demo-note">The code panel reproduces the shuffled-N400 experiments; switch back to see it.</p>
      )}
    </div>
  );
}
