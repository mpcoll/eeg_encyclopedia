/**
 * Spectrum builder: an aperiodic component (offset, exponent, knee) plus one Gaussian peak, compared
 * with a fixed reference spectrum. Shows how fixed-band power and band ratios change when only the
 * aperiodic component changes, and that the flattened (periodic) part does not.
 *
 * In the group and condition modes, simulated participants scatter around the reference (A) and the
 * current settings (B); the demo compares mean band power with mean periodic power above specparam's
 * aperiodic fit, with t-tests, to show an aperiodic difference passing for a difference in power.
 */
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { aperiodicCurve, gaussians, specparam } from '../../../lib/dsp/specparam';
import { gaussian, rng } from '../../../lib/dsp/random';
import { tTestInd, tTestRel } from '../../../lib/dsp/stats';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { builderCode, groupBuilderCode, GROUP_SIM, type SpectrumParams } from './code/aperiodic';

const FREQS = Array.from({ length: 89 }, (_, i) => 1 + 0.5 * i); // 1–45 Hz
const REF: SpectrumParams = { offset: 2, exponent: 1.5, kneeHz: 0, cf: 10, height: 0.6, bw: 2 };
/** COBIDAS MEEG band edges: lower edge included, upper edge excluded (beta includes 30 Hz). */
const BANDS: { name: string; lo: number; hi: number; hiIncl: boolean; label: string }[] = [
  { name: 'theta', lo: 4, hi: 8, hiIncl: false, label: '4 to <8 Hz' },
  { name: 'alpha', lo: 8, hi: 13, hiIncl: false, label: '8 to <13 Hz' },
  { name: 'beta', lo: 13, hi: 30, hiIncl: true, label: '13–30 Hz' },
];
const inBand = (f: number, b: (typeof BANDS)[number]) => f >= b.lo && (b.hiIncl ? f <= b.hi : f < b.hi);

function build(p: SpectrumParams) {
  const knee = p.kneeHz > 0 ? p.kneeHz ** p.exponent : 0;
  const ap = aperiodicCurve(FREQS, p.offset, knee, p.exponent, p.kneeHz > 0 ? 'knee' : 'fixed');
  const pk = gaussians(FREQS, [p.cf, p.height, p.bw / 2]);
  return { ap, log: ap.map((v, i) => v + pk[i]), periodic: pk };
}

type Mode = 'spectra' | 'groups' | 'conditions';
const N_OPTIONS = ['10', '20', '40'];

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const sem = (v: number[]) => {
  const m = mean(v);
  return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1) / v.length);
};
const bandMeanLog = (log: number[], b: (typeof BANDS)[number]) => {
  const v = FREQS.map((f, i) => (inBand(f, b) ? log[i] : NaN)).filter(Number.isFinite);
  return mean(v);
};

interface Participant {
  log: number[];
  apFit: number[];
  flat: number[];
  exponent: number;
  /** Band power (µV²/Hz), per band. */
  band: number[];
  /** Mean height of the spectrum above the aperiodic fit (log10), per band. */
  periodic: number[];
}

/** Simulated participants around the parameters of A (reference) and B (current); see GROUP_SIM. */
function simulate(a: SpectrumParams, b: SpectrumParams, n: number, paired: boolean, seed: number) {
  const g = gaussian(rng(seed * 7919 + (paired ? 1 : 0)));
  const S = GROUP_SIM;
  const person = () => ({ off: S.offSd * g(), exp: S.expSd * g(), h: S.heightSd * g(), cf: S.cfSd * g() });
  const one = (p: SpectrumParams, d: ReturnType<typeof person>): number[] => {
    const q = { ...p, offset: p.offset + d.off, exponent: p.exponent + d.exp, height: Math.max(p.height + d.h, 0), cf: p.cf + d.cf };
    return build(q).log.map((v) => v + S.noise * g());
  };
  const A: number[][] = [];
  const B: number[][] = [];
  for (let i = 0; i < n; i++) {
    const da = person();
    // Conditions: the same people in both, with a small within-person change; groups: different people.
    const db = paired ? { off: da.off + S.withinSd * g(), exp: da.exp + S.withinSd * g(), h: da.h + S.withinSd * g(), cf: da.cf } : person();
    A.push(one(a, da));
    B.push(one(b, db));
  }
  const mode = b.kneeHz > 0 ? 'knee' : 'fixed';
  const measure = (log: number[]): Participant => {
    const fit = specparam(FREQS, log, { peakWidthLimits: [1, 8], maxNPeaks: 4, minPeakHeight: 0.1, aperiodicMode: mode });
    const flat = log.map((v, i) => v - fit.apFit[i]);
    return {
      log,
      apFit: fit.apFit,
      flat,
      exponent: fit.aperiodic.exponent,
      band: BANDS.map((bd) => bandPower(log, bd)),
      periodic: BANDS.map((bd) => bandMeanLog(flat, bd)),
    };
  };
  return { A: A.map(measure), B: B.map(measure) };
}

function bandPower(log: number[], b: (typeof BANDS)[number]): number {
  let s = 0;
  let n = 0;
  FREQS.forEach((f, i) => {
    if (inBand(f, b)) {
      s += 10 ** log[i];
      n++;
    }
  });
  return s / n;
}

export default function APSpectrumBuilder() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [offset, setOffset] = useState(2);
  const [exponent, setExponent] = useState(1.1);
  const [kneeHz, setKneeHz] = useState(0);
  const [cf, setCf] = useState(10);
  const [height, setHeight] = useState(0.6);
  const [bw, setBw] = useState(2);
  const [logLog, setLogLog] = useState(true);
  const [mode, setMode] = useState<Mode>('spectra');
  const [n, setN] = useState(20);
  const [seed, setSeed] = useState(3);
  const cur: SpectrumParams = { offset, exponent, kneeHz, cf, height, bw };
  const paired = mode === 'conditions';
  const names = mode === 'groups' ? ['Group A', 'Group B'] : mode === 'conditions' ? ['Condition A', 'Condition B'] : ['reference', 'current'];

  // The group simulation fits specparam to every participant: defer it so sliders stay responsive.
  const simKey = useDeferredValue(JSON.stringify({ cur, n, paired, seed, mode }));
  const groups = useMemo(() => {
    if (!ready || mode === 'spectra') return null;
    const k = JSON.parse(simKey) as { cur: SpectrumParams; n: number; paired: boolean; seed: number; mode: Mode };
    if (k.mode === 'spectra') return null;
    const sim = simulate(REF, k.cur, k.n, k.paired, k.seed);
    const test = k.paired ? tTestRel : tTestInd;
    const avg = (ps: Participant[], key: 'log' | 'apFit' | 'flat') => FREQS.map((_, i) => mean(ps.map((p) => p[key][i])));
    const stat = (get: (p: Participant) => number, transform = (v: number) => v) => {
      const a = sim.A.map(get);
      const b = sim.B.map(get);
      return { a: mean(a), b: mean(b), semA: sem(a), semB: sem(b), ...test(b.map(transform), a.map(transform)) };
    };
    return {
      n: k.n,
      paired: k.paired,
      meanA: avg(sim.A, 'log'),
      meanB: avg(sim.B, 'log'),
      apB: avg(sim.B, 'apFit'),
      flatA: avg(sim.A, 'flat'),
      flatB: avg(sim.B, 'flat'),
      // Band power is compared on log10 power, which is closer to normally distributed.
      band: BANDS.map((_, j) => stat((p) => p.band[j], Math.log10)),
      periodic: BANDS.map((_, j) => stat((p) => p.periodic[j])),
      exponent: stat((p) => p.exponent),
    };
  }, [ready, mode, simKey]);
  const stale = mode !== 'spectra' && (!groups || simKey !== JSON.stringify({ cur, n, paired, seed, mode }));

  const res = useMemo(() => {
    if (!ready) return null;
    const r = build(REF);
    const c = build(cur);
    const bands = BANDS.map((b) => ({ ...b, ref: bandPower(r.log, b), cur: bandPower(c.log, b) }));
    const tbr = (x: typeof bands, k: 'ref' | 'cur') => x[0][k] / x[2][k];
    const fit = specparam(FREQS, c.log, { peakWidthLimits: [1, 8], maxNPeaks: 4, aperiodicMode: kneeHz > 0 ? 'knee' : 'fixed' });
    return { r, c, bands, tbrRef: tbr(bands, 'ref'), tbrCur: tbr(bands, 'cur'), fit };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, offset, exponent, kneeHz, cf, height, bw]);

  const reset = () => {
    setOffset(REF.offset);
    setExponent(REF.exponent);
    setKneeHz(REF.kneeHz);
    setCf(REF.cf);
    setHeight(REF.height);
    setBw(REF.bw);
  };

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<Mode>
          label="Compare"
          value={mode}
          onChange={setMode}
          options={[
            { value: 'spectra', label: 'Two spectra' },
            { value: 'groups', label: 'Two groups' },
            { value: 'conditions', label: 'Two conditions' },
          ]}
        />
      </div>
      {mode !== 'spectra' && (
        <div className="demo-controls">
          <>
            <Segmented<string> label={paired ? 'Participants' : 'Participants per group'} value={String(n)} onChange={(v) => setN(Number(v))} options={N_OPTIONS.map((v) => ({ value: v, label: v }))} />
            <div style={{ alignSelf: 'end' }}>
              <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>New sample</button>
            </div>
          </>
        </div>
      )}
      {mode !== 'spectra' && (
        <p className="demo-note">
          {paired
            ? 'The same simulated participants are recorded in both conditions. '
            : 'Two independent groups of simulated participants. '}
          A keeps the reference values; the sliders set the average values of B. Each person deviates from these averages (offset, exponent, peak height and frequency), plus measurement noise.
        </p>
      )}
      <div className="demo-sub">Aperiodic component{mode !== 'spectra' ? ' of B' : ''}</div>
      <div className="demo-controls">
        <Slider label="Offset" value={offset} min={1} max={3} step={0.05} format={(v) => v.toFixed(2)} unit="log10 µV²/Hz" onChange={setOffset} />
        <Slider label="Exponent" value={exponent} min={0.5} max={3} step={0.05} format={(v) => v.toFixed(2)} onChange={setExponent} />
        <Slider label="Knee" value={kneeHz} min={0} max={20} step={1} format={(v) => (v === 0 ? 'none' : `${v} Hz`)} onChange={setKneeHz} />
      </div>
      <div className="demo-sub">Alpha peak{mode !== 'spectra' ? ' of B' : ''}</div>
      <div className="demo-controls">
        <Slider label="Centre frequency" value={cf} min={6} max={14} step={0.5} unit="Hz" onChange={setCf} />
        <Slider label="Height above the 1/f" value={height} min={0} max={1.2} step={0.05} format={(v) => v.toFixed(2)} unit="log10" onChange={setHeight} />
        <Slider label="Bandwidth" value={bw} min={1} max={6} step={0.5} unit="Hz" onChange={setBw} />
      </div>
      <div className="demo-controls">
        <Checkbox label="Log-log axes" checked={logLog} onChange={setLogLog} />
        <button type="button" className="demo-button" onClick={reset}>Same as reference</button>
      </div>
    </>
  );
  const code =
    mode === 'spectra' ? (
      <CodeBlock code={builderCode(REF, cur)} title="NumPy + specparam equivalent of the current settings" />
    ) : (
      <CodeBlock
        code={groupBuilderCode(REF, cur, { n, paired, seed })}
        title="NumPy + SciPy + specparam equivalent of the current settings"
        note="The browser and NumPy draw different random numbers, so individual values differ; the pattern of results is the same."
      />
    );

  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Building the spectra…</p>
        {code}
      </div>
    );

  const R = 'var(--text-muted)';
  const C = 'var(--accent)';
  if (mode !== 'spectra') {
    if (!groups)
      return (
        <div>
          {controls}
          <p className="demo-readout">Simulating participants and fitting specparam to each…</p>
          {code}
        </div>
      );
    const tTxt = (s: { t: number; df: number; p: number }) => `t(${s.df}) = ${s.t.toFixed(1).replace('-', '−')}, ${pTxt(s.p)}`;
    const alphaB = groups.band[1];
    const alphaP = groups.periodic[1];
    return (
      <div style={{ opacity: stale ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={stale}>
        {controls}
        <div className="demo-panel-title">Average spectra ({groups.paired ? `${groups.n} participants` : `${groups.n} per group`}), log10 power</div>
        <LinePlot
          x={FREQS}
          xLog={logLog}
          xDomain={[1, 45]}
          height={240}
          xLabel="Frequency (Hz)"
          yLabel="log10 µV²/Hz"
          spans={BANDS.map((b) => ({ x0: b.lo, x1: b.hi, label: b.name, color: 'var(--text-muted)' }))}
          series={[
            { y: groups.meanA, color: R },
            { y: groups.meanB, color: C },
            { y: groups.apB, color: C, dashed: true },
          ]}
        />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: R }}>{names[0]}</span>
          <span style={{ ['--sw' as string]: C }}>{names[1]}</span>
          <span style={{ ['--sw' as string]: C }}>{names[1]}: average specparam aperiodic fit (dashed)</span>
        </div>
        <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
          <div>
            <div className="demo-panel-title">What a band analysis reports: mean band power</div>
            <BandBars stats={groups.band} names={names} colors={[R, C]} unit="µV²/Hz" sharedScale={false} />
            <p className="demo-note">Mean ± SEM; each band has its own scale starting at 0. Tests on log10 band power.</p>
          </div>
          <div>
            <div className="demo-panel-title">What the oscillations do: power above the 1/f</div>
            <BandBars stats={groups.periodic} names={names} colors={[R, C]} unit="log10 above 1/f" sharedScale />
            <p className="demo-note">Mean ± SEM of the spectrum minus each participant’s specparam aperiodic fit, averaged over the band.</p>
          </div>
        </div>
        <div className="demo-readout">
          <span>
            alpha band power: {names[0]} <b>{fmt(alphaB.a, 2)}</b>, {names[1]} <b>{fmt(alphaB.b, 2)}</b> µV²/Hz (×{fmt(alphaB.b / alphaB.a, 2)}), {tTxt(alphaB)}
          </span>
        </div>
        <div className="demo-readout">
          <span>
            alpha above the 1/f: <b>{alphaP.a.toFixed(2)}</b> vs <b>{alphaP.b.toFixed(2)}</b> log10, {tTxt(alphaP)}
          </span>
        </div>
        <div className="demo-readout">
          <span>
            aperiodic exponent (specparam): <b>{groups.exponent.a.toFixed(2)}</b> vs <b>{groups.exponent.b.toFixed(2)}</b>, {tTxt(groups.exponent)}
          </span>
        </div>
        <p className="demo-note">{verdict(groups.band, groups.periodic, groups.exponent, names)}</p>
        {code}
      </div>
    );
  }
  const ratio = (a: number, b: number) => `×${fmt(a / b, 2)}`;
  return (
    <div>
      {controls}
      <div className="demo-panel-title">Power spectrum (log10 power)</div>
      <LinePlot
        x={FREQS}
        xLog={logLog}
        xDomain={[1, 45]}
        height={260}
        xLabel="Frequency (Hz)"
        yLabel="log10 µV²/Hz"
        spans={BANDS.map((b) => ({ x0: b.lo, x1: b.hi, label: b.name, color: 'var(--text-muted)' }))}
        series={[
          { y: res.r.log, color: R },
          { y: res.c.log, color: C },
          { y: res.c.ap, color: C, dashed: true },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: R }}>reference (offset 2, exponent 1.5, alpha 0.6 at 10 Hz)</span>
        <span style={{ ['--sw' as string]: C }}>current spectrum</span>
        <span style={{ ['--sw' as string]: C }}>its aperiodic component (dashed)</span>
      </div>
      <div className="demo-panel-title">After removing the aperiodic component (the periodic part)</div>
      <LinePlot
        x={FREQS}
        xLog={logLog}
        xDomain={[1, 45]}
        height={150}
        xLabel="Frequency (Hz)"
        yLabel="log10 above 1/f"
        yDomain={[0, 1.3]}
        series={[
          { y: res.r.periodic, color: R },
          { y: res.c.periodic, color: C },
        ]}
      />
      <div className="demo-readout">
        {res.bands.map((b) => (
          <span key={b.name}>
            {b.name} ({b.label}): <b>{fmt(b.ref, 2)}</b> → <b>{fmt(b.cur, 2)}</b> µV²/Hz ({ratio(b.cur, b.ref)})
          </span>
        ))}
      </div>
      <div className="demo-readout">
        <span>
          theta/beta ratio: <b>{fmt(res.tbrRef, 2)}</b> → <b>{fmt(res.tbrCur, 2)}</b>
        </span>
        <span>
          alpha peak above the 1/f: <b>{REF.height.toFixed(2)}</b> → <b>{height.toFixed(2)}</b> log10
        </span>
      </div>
      <div className="demo-readout">
        <span>
          specparam fit of the current spectrum: offset <b>{res.fit.aperiodic.offset.toFixed(2)}</b>
          {kneeHz > 0 && (
            <>
              , knee <b>{fmt(res.fit.aperiodic.knee, 2)}</b> (≈ <b>{fmt(res.fit.aperiodic.knee ** (1 / res.fit.aperiodic.exponent), 2)}</b> Hz)
            </>
          )}
          , exponent <b>{res.fit.aperiodic.exponent.toFixed(2)}</b>
          {res.fit.peaks.length > 0
            ? `; peak at ${res.fit.peaks[0].cf.toFixed(1)} Hz, height ${res.fit.peaks[0].pw.toFixed(2)}, bandwidth ${res.fit.peaks[0].bw.toFixed(1)} Hz`
            : '; no peak'}
        </span>
      </div>
      {code}
    </div>
  );
}

function pTxt(p: number): string {
  return p < 0.001 ? 'p < .001' : `p = ${p.toFixed(3).replace(/^0/, '')}`;
}

type Stat = { a: number; b: number; semA: number; semB: number; t: number; df: number; p: number };

/** One sentence: which bands differ in band power, and whether the oscillations do. */
function verdict(band: Stat[], periodic: Stat[], exponent: Stat, names: string[]): string {
  const sig = (s: Stat[]) => BANDS.filter((_, j) => s[j].p < 0.05).map((b) => b.name);
  const bp = sig(band);
  const pp = sig(periodic);
  const list = (v: string[]) => (v.length > 1 ? `${v.slice(0, -1).join(', ')} and ${v[v.length - 1]}` : v[0]);
  const bandPart = bp.length
    ? `A band analysis finds a significant difference in ${list(bp)} power`
    : 'A band analysis finds no significant difference in band power';
  const perPart = pp.length ? `power above the 1/f differs in ${list(pp)}` : 'power above the 1/f does not differ significantly in any band';
  const expPart = exponent.p < 0.05 ? `; the aperiodic exponent differs (${names[0]} ${exponent.a.toFixed(2)}, ${names[1]} ${exponent.b.toFixed(2)}).` : '.';
  return `${bandPart}; ${perPart}${expPart}`;
}

/** Grouped bars (A, B) per band with SEM whiskers and the test result above each pair. */
function BandBars(props: { stats: Stat[]; names: string[]; colors: [string, string]; unit: string; sharedScale: boolean }) {
  const W = 400;
  const H = 210;
  const m = { left: 12, right: 12, top: 34, bottom: 40 };
  const groupW = (W - m.left - m.right) / BANDS.length;
  const top = (s: Stat) => Math.max(s.a + s.semA, s.b + s.semB, 0);
  const bottom = (s: Stat) => Math.min(s.a - s.semA, s.b - s.semB, 0);
  const sharedHi = Math.max(...props.stats.map(top));
  const sharedLo = Math.min(...props.stats.map(bottom));
  const plotH = H - m.top - m.bottom;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Mean ${props.unit} per band, ${props.names.join(' vs ')}`}>
      {props.stats.map((s, j) => {
        const hi = (props.sharedScale ? sharedHi : top(s)) * 1.08 || 1;
        const lo = props.sharedScale ? sharedLo * 1.08 : bottom(s) * 1.08;
        const sy = (v: number) => m.top + ((hi - v) / (hi - lo)) * plotH;
        const x0 = m.left + j * groupW;
        const bw = groupW * 0.28;
        const cx = [x0 + groupW / 2 - bw - 3, x0 + groupW / 2 + 3];
        const vals = [
          { v: s.a, e: s.semA },
          { v: s.b, e: s.semB },
        ];
        const sigTxt = s.p < 0.001 ? '***' : s.p < 0.01 ? '**' : s.p < 0.05 ? '*' : 'n.s.';
        return (
          <g key={BANDS[j].name}>
            {vals.map((d, k) => (
              <g key={k}>
                <rect x={cx[k]} y={Math.min(sy(d.v), sy(0))} width={bw} height={Math.abs(sy(0) - sy(d.v))} fill={props.colors[k]} opacity={k === 0 ? 0.55 : 0.85} />
                <line x1={cx[k] + bw / 2} x2={cx[k] + bw / 2} y1={sy(d.v - d.e)} y2={sy(d.v + d.e)} stroke="var(--text)" strokeWidth={1.2} />
                <line x1={cx[k] + bw / 2 - 4} x2={cx[k] + bw / 2 + 4} y1={sy(d.v + d.e)} y2={sy(d.v + d.e)} stroke="var(--text)" strokeWidth={1.2} />
                <line x1={cx[k] + bw / 2 - 4} x2={cx[k] + bw / 2 + 4} y1={sy(d.v - d.e)} y2={sy(d.v - d.e)} stroke="var(--text)" strokeWidth={1.2} />
              </g>
            ))}
            <line x1={x0 + 8} x2={x0 + groupW - 8} y1={sy(0)} y2={sy(0)} className="axis" />
            <text x={x0 + groupW / 2} y={m.top - 18} className="label" textAnchor="middle" style={{ fontWeight: 600, fill: s.p < 0.05 ? 'var(--text)' : 'var(--text-muted)' }}>
              {sigTxt}
            </text>
            <text x={x0 + groupW / 2} y={m.top - 5} className="tick" textAnchor="middle">
              {pTxt(s.p)}
            </text>
            <text x={x0 + groupW / 2} y={H - m.bottom + 16} className="label" textAnchor="middle" style={{ fill: 'var(--text)' }}>
              {BANDS[j].name}
            </text>
            {!props.sharedScale && (
              <text x={x0 + groupW / 2} y={H - m.bottom + 31} className="tick" textAnchor="middle">
                {fmt(s.a, 2)} vs {fmt(s.b, 2)}
              </text>
            )}
          </g>
        );
      })}
      {props.sharedScale && (
        <text x={W / 2} y={H - 6} className="tick" textAnchor="middle">
          bars from 0 (no power above the 1/f); same scale for all bands
        </text>
      )}
    </svg>
  );
}
