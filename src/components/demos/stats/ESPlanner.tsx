/**
 * Sample-size planner for a paired / one-sample t-test (noncentral t, as statsmodels' TTestPower),
 * with the ERP CORE authors' effects as references: d_z with its 95% CI, d_av, and the N they imply.
 */
import { useMemo, useState } from 'react';
import { fmt, LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { nForPower, pairedEffect, powerOneSample } from '../../../lib/dsp/effectSize';
import { Legend } from '../glm/glmShared';
import { loadEffects, useLoaded } from './statsYShared';
import { esPlannerCode } from './code/effectSizes';

type Alpha = '0.05' | '0.01' | '0.005';
type Pw = '0.8' | '0.9' | '0.95';

export default function ESPlanner() {
  const { data, error } = useLoaded(loadEffects);
  const [d, setD] = useState(0.5);
  const [alpha, setAlpha] = useState<Alpha>('0.05');
  const [pw, setPw] = useState<Pw>('0.9');
  const a = Number(alpha);
  const target = Number(pw);
  const n = nForPower(d, target, a);
  const N = Math.ceil(n);
  const curve = useMemo(() => {
    const ns = Array.from({ length: 120 }, (_, i) => 3 + Math.round(i * Math.max(1, (Math.min(400, Math.max(30, 2.2 * N)) - 3) / 119)));
    const uniq = Array.from(new Set(ns));
    return {
      ns: uniq,
      p: uniq.map((k) => powerOneSample(d, k, a)),
      half: uniq.map((k) => powerOneSample(d / 2, k, a)),
    };
  }, [d, a, N]);
  const table = useMemo(() => {
    if (!data) return null;
    return data
      .filter((e) => e.source === 'authors')
      .map((e) => {
        const ef = pairedEffect(e.x1, e.x2);
        const dz = Math.abs(ef.dz);
        const lo = Math.min(Math.abs(ef.ciDz[0]), Math.abs(ef.ciDz[1]));
        return {
          e,
          ef,
          n: Math.ceil(nForPower(dz, target, a)),
          nLo: Math.ceil(nForPower(lo, target, a)),
          nHalf: Math.ceil(nForPower(dz / 2, target, a)),
          nAvWrong: Math.ceil(nForPower(Math.abs(ef.dav), target, a)),
        };
      });
  }, [data, target, a]);

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Effect size d_z" value={d} min={0.1} max={2.5} step={0.05} format={(v) => v.toFixed(2)} onChange={setD} />
        <Segmented<Alpha>
          label="α (two-sided)"
          options={[
            { value: '0.05', label: '0.05' },
            { value: '0.01', label: '0.01' },
            { value: '0.005', label: '0.005' },
          ]}
          value={alpha}
          onChange={setAlpha}
        />
        <Segmented<Pw>
          label="Target power"
          options={[
            { value: '0.8', label: '80%' },
            { value: '0.9', label: '90%' },
            { value: '0.95', label: '95%' },
          ]}
          value={pw}
          onChange={setPw}
        />
      </div>
      <LinePlot
        x={curve.ns}
        series={[
          { y: curve.p, color: 'var(--accent)' },
          { y: curve.half, color: 'var(--c-pitfall)', dashed: true },
          {
            y: curve.ns.map(() => target),
            color: 'var(--text-muted)',
            dashed: true,
          },
        ]}
        vlines={[{ x: N, label: `N = ${N}` }]}
        xLabel="participants"
        yLabel="power"
        yDomain={[0, 1]}
        height={230}
      />
      <Legend
        items={[
          { label: `power for d_z = ${d.toFixed(2)}`, color: 'var(--accent)' },
          {
            label: `if the true effect is half as large (${(d / 2).toFixed(3)})`,
            color: 'var(--c-pitfall)',
            dashed: true,
          },
        ]}
      />
      <div className="demo-readout">
        <span>
          paired t-test, d_z = {d.toFixed(2)}, α = {alpha}: <b>N = {N}</b> participants for {Math.round(target * 100)}% power (exact solution {fmt(n, 4)}); with N = {N}, power is{' '}
          {fmt(powerOneSample(d / 2, N, a) * 100, 2)}% if the true effect is half as large
        </span>
      </div>
      {error && <p className="demo-readout">Could not load the ERP CORE effects: {error}</p>}
      {table && (
        <>
          <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
            ERP CORE mean-amplitude effects (authors’ scores) and the N each implies for {Math.round(target * 100)}% power at α = {alpha}
          </div>
          <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
            <table className="demo-table">
              <thead>
                <tr>
                  <th style={{ textAlign: 'left' }}>Effect</th>
                  <th>µV [95% CI]</th>
                  <th>d_z [95% CI]</th>
                  <th>d_av</th>
                  <th>N (d_z)</th>
                  <th>N (CI bound)</th>
                  <th>N (d_z / 2)</th>
                  <th>N (d_av, wrong)</th>
                </tr>
              </thead>
              <tbody>
                {table.map((r) => (
                  <tr key={r.e.id}>
                    <td>
                      {r.e.label}{' '}
                      <span style={{ color: 'var(--text-muted)' }}>
                        ({r.e.site}, n = {r.ef.n})
                      </span>
                    </td>
                    <td>
                      {fmt(r.ef.meanDiff, 2)} [{fmt(r.ef.ciMean[0], 2)}, {fmt(r.ef.ciMean[1], 2)}]
                    </td>
                    <td>
                      {fmt(r.ef.dz, 2)} [{fmt(r.ef.ciDz[0], 2)}, {fmt(r.ef.ciDz[1], 2)}]
                    </td>
                    <td>{fmt(r.ef.dav, 2)}</td>
                    <td>
                      <b>{r.n}</b>
                    </td>
                    <td>{r.nLo}</td>
                    <td>{r.nHalf}</td>
                    <td>{r.nAvWrong}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="demo-note">
            d_z = mean difference / SD of the differences (what the paired t-test’s power depends on); d_av = mean difference / average SD of the two conditions. ‘CI bound’ uses
            the 95% CI bound of d_z nearest zero; ‘d_z / 2’ allows for a smaller effect in a new sample or a noisier measure. ‘d_av, wrong’ plugs d_av into the paired-test formula,
            a common error: it gives far larger N when the conditions correlate strongly (N2pc, LRP: contralateral and ipsilateral channels share most of their variance). Each N is
            then rounded up and is a floor: exclusions, fewer trials or a different measure all lower power.
          </p>
        </>
      )}
      <CodeBlock title="statsmodels / SciPy equivalent" code={esPlannerCode({ d, alpha: a, power: target })} />
    </div>
  );
}
