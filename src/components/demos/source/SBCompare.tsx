/**
 * Sparse estimates against a distributed one on the same simulated data: two focal sources, or one
 * extended patch, on the 64-electrode template model (ico-3 sources). MxNE (α in percent of α_max),
 * Gamma-MAP (noise variance α) and dSPM.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import { ico3ToIco4, vertexDistance, vertexPlace } from '../../../lib/data/sourceModel';
import { backgroundNoiseCov } from '../../../lib/dsp/beamformer';
import { makeMinNorm } from '../../../lib/dsp/inverse';
import { gammaMap, mxne } from '../../../lib/dsp/sparse';
import { labelCentre, useDeferred, useModel } from './bfShared';
import { makeTruth, simulate, SB_TIMES_MS, PATCH_RADIUS, type Scenario } from './sbSim';
import { sparseCode } from './code/sparseBayesian';

type Method = 'mxne' | 'gamma' | 'dspm';
const GAMMA_ALPHAS = [0.5, 1, 2, 4, 8];

export default function SBCompare() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const { model, error } = useModel('64', true);
  const [scenario, setScenario] = useState<Scenario>('two');
  const [method, setMethod] = useState<Method>('mxne');
  const [snr, setSnr] = useState(2);
  const [alpha, setAlpha] = useState(50);
  const [gi, setGi] = useState(2);

  const setup = useMemo(() => {
    if (!ready || !model) return null;
    const { mesh, gain } = model;
    const seeds: [number, number] = [labelCentre(mesh, 'superiortemporal', 'lh'), labelCentre(mesh, 'inferiorparietal', 'rh')];
    const N = backgroundNoiseCov(gain);
    return { seeds, N, dspm: makeMinNorm(gain, N, 'dSPM') };
  }, [ready, model]);

  const sim = useMemo(() => {
    if (!model || !setup) return null;
    const truth = makeTruth(model.mesh, scenario, setup.seeds);
    return { truth, ...simulate(model.gain, truth, setup.N, snr) };
  }, [model, setup, scenario, snr]);

  const { value: est, busy } = useDeferred(
    model && setup && sim
      ? () => {
          const { gain, mesh } = model;
          const t0 = performance.now();
          let rms: Float64Array;
          let active: number[] = [];
          let X: Float64Array[] = [];
          let explained: number | null = null;
          let note = '';
          if (method === 'dspm') {
            const st = setup.dspm.applyTimes(sim.data);
            rms = Float64Array.from(st, (r) => Math.sqrt(r.reduce((s, x) => s + x * x, 0) / r.length));
          } else if (method === 'mxne') {
            const r = mxne(gain, setup.N, sim.data, { alpha });
            rms = r.rms;
            active = r.active;
            X = r.X;
            explained = r.explained;
            note = r.converged ? `converged in ${r.iterations} passes` : `stopped after ${r.iterations} passes`;
          } else {
            const r = gammaMap(gain, setup.N, sim.data, { alpha: GAMMA_ALPHAS[gi], maxIter: 600, tol: 1e-6 });
            const peak = Math.max(...r.rms);
            const keep = r.active.map((j, k) => ({ j, k })).filter(({ j }) => r.rms[j] > 1e-3 * peak);
            rms = r.rms;
            active = keep.map((o) => o.j);
            X = keep.map((o) => r.X[o.k]);
            explained = r.explained;
            note = r.converged ? `converged in ${r.iterations} iterations` : `stopped after ${r.iterations} iterations (not fully converged)`;
          }
          const ms = performance.now() - t0;
          // nearest estimated source to each true centre (for dSPM: the peak)
          let peak = 0;
          for (let j = 1; j < rms.length; j++) if (rms[j] > rms[peak]) peak = j;
          const cand = method === 'dspm' ? [peak] : active;
          const near = sim.truth.centres.map((c) => {
            let best = -1;
            let bd = Infinity;
            for (const a of cand) {
              const d = vertexDistance(mesh, mesh.ico3[a], mesh.ico3[c]);
              if (d < bd) {
                bd = d;
                best = a;
              }
            }
            return { idx: best, dist: bd };
          });
          // Kept with the simulation and scenario it belongs to: while the next estimate is computed, the
          // demo shows this one, and must not pair it with a new simulation that has more sources.
          return { rms, rms4: ico3ToIco4(mesh, rms), active, X, explained, note, ms, peak, near, sim, scenario };
        }
      : null,
    [model, setup, sim, method, alpha, gi],
  );

  const markers = useMemo(() => {
    if (!model || !sim) return [];
    const m = sim.truth.centres.map((c) => ({ vertex: model.mesh.ico3[c], color: 'var(--fig-accent)', ghost: true }));
    if (est && method !== 'dspm') {
      const top = [...est.active].sort((a, b) => est.rms[b] - est.rms[a]).slice(0, 8);
      for (const a of top) m.push({ vertex: model.mesh.ico3[a], color: 'var(--fig-neg)', ghost: true });
    }
    return m;
  }, [model, sim, est, method, scenario]);
  const highlights = useMemo(() => (sim && sim.truth.patch4.length ? [{ vertices: sim.truth.patch4, color: 'var(--fig-accent)', mode: 'outline' as const }] : []), [sim]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<Scenario>
          label="True sources"
          value={scenario}
          onChange={setScenario}
          options={[
            { value: 'two', label: 'Two focal sources' },
            { value: 'patch', label: `One patch (${PATCH_RADIUS * 100} cm radius)` },
          ]}
        />
        <Segmented<Method>
          label="Method"
          value={method}
          onChange={setMethod}
          options={[
            { value: 'mxne', label: 'MxNE' },
            { value: 'gamma', label: 'Gamma-MAP' },
            { value: 'dspm', label: 'dSPM' },
          ]}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Signal-to-noise ratio (RMS)" value={snr} min={0.5} max={5} step={0.5} format={(v) => fmt(v, 2)} onChange={setSnr} />
        {method === 'mxne' && <Slider label="MxNE α (% of α_max)" value={alpha} min={5} max={95} step={5} onChange={setAlpha} />}
        {method === 'gamma' && <Slider label="Gamma-MAP α (noise variance, whitened units)" value={gi} min={0} max={GAMMA_ALPHAS.length - 1} step={1} format={(i) => String(GAMMA_ALPHAS[i])} onChange={setGi} />}
      </div>
    </>
  );
  const code = <CodeBlock title="The same simulation in MNE-Python" code={sparseCode(scenario, method, snr, alpha, GAMMA_ALPHAS[gi], sim ? sim.truth.sources.map((x) => x.idx) : [], sim ? sim.truth.centres : [])} note="The noise is drawn with NumPy, so the numbers differ slightly from the browser’s." />;
  if (error) return <p className="demo-readout">Could not load the head model: {error}</p>;
  const unit = method === 'dspm' ? '' : 'nA·m';
  const vmax = est ? Math.max(...est.rms) : 1;
  return (
    <div>
      {controls}
      <BrainView
        mesh={model?.mesh ?? null}
        values={est?.rms4 ?? null}
        colormap="sequential"
        limits={[0, vmax || 1]}
        threshold={method === 'dspm' ? 0.5 * vmax : 0.02 * vmax}
        views={['lateral-left', 'lateral-right']}
        columns={2}
        markers={markers}
        highlights={highlights}
        colorbar={{ label: method === 'dspm' ? 'dSPM (RMS over time)' : 'amplitude (RMS over time)', unit, format: (v) => fmt(v, 2) }}
        ariaLabel="Source estimate on the left and right hemispheres"
      />
      {model && sim && est && !busy ? (
        <>
          <div className="demo-readout">
            <span>
              green dots: {scenario === 'patch' ? 'patch centre (outline: the patch)' : 'true sources'}{method !== 'dspm' ? '; blue dots: estimated sources' : ''}
            </span>
            {method === 'dspm' ? (
              <span>
                peak in the <b>{vertexPlace(model.mesh, model.mesh.ico3[est.peak])}</b>
              </span>
            ) : (
              <span>
                <b>{est.active.length}</b> active source{est.active.length === 1 ? '' : 's'} of 1284 (true: {est.sim.truth.sources.length})
              </span>
            )}
            {est.sim.truth.centres.map((c, i) => (
              <span key={c}>
                {est.scenario === 'patch' ? 'patch centre' : `source ${i + 1}`} ({vertexPlace(model.mesh, model.mesh.ico3[c])}): {method === 'dspm' ? 'peak' : 'nearest estimate'} <b>{Number.isFinite(est.near[i].dist) ? `${fmt(100 * est.near[i].dist, 2)} cm` : '—'}</b> away
              </span>
            ))}
            {est.explained !== null && (
              <span>
                explained variance <b>{fmt(100 * est.explained, 3)}%</b> ({est.note}, {fmt(est.ms / 1000, 2)} s)
              </span>
            )}
          </div>
          {method !== 'dspm' && est.active.length > 0 && (
            <LinePlot
              x={SB_TIMES_MS}
              series={est.sim.truth.centres.flatMap((_c, i) => {
                const near = est.near[i];
                const k = est.active.indexOf(near.idx);
                const trueTc = est.scenario === 'patch' ? est.sim.truth.sources.reduce((acc, s) => acc.map((v, t) => v + s.tc[t] * est.sim.scale), new Float64Array(SB_TIMES_MS.length)) : est.sim.truth.sources[i].tc.map((v) => v * est.sim.scale);
                const out = [{ y: Array.from(trueTc), color: i ? 'var(--fig-pos)' : 'var(--fig-accent)', dashed: true, label: est.scenario === 'patch' ? 'true (sum over the patch)' : `true ${i + 1}` }];
                if (k >= 0) out.push({ y: Array.from(est.X[k]), color: i ? 'var(--fig-pos)' : 'var(--fig-accent)', dashed: false, label: `estimate nearest ${est.scenario === 'patch' ? 'the patch' : i + 1}` });
                return out;
              })}
              xLabel="Time (ms)"
              yLabel="nA·m"
              height={200}
              title="Time courses: true (dashed) and the estimated source nearest each (solid)"
            />
          )}
        </>
      ) : (
        <p className="demo-readout">Computing…</p>
      )}
      {code}
    </div>
  );
}
