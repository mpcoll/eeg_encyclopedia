/**
 * Compare page arena: six simulated scenarios with a known truth, run through six inverse methods
 * (MNE, dSPM, sLORETA, eLORETA, LCMV, MxNE) on the 64-channel montage and the fsaverage template.
 * Every method sees the same data and the same (true) noise covariance; each map is the RMS over
 * time of the estimate, normalized to its maximum, and scored against the truth.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView, { type BrainHighlight, type BrainMarker, type ViewName } from '../../source/BrainView';
import { Checkbox } from '../ui';
import { WrapSeg } from './resSeg';
import CodeBlock from '../CodeBlock';
import { loadLeadfieldFixed, pickMontage, vertexNeighbors } from '../../../lib/data/sourceModel';
import { makeLcmv } from '../../../lib/dsp/inverse';
import { mxne } from '../../../lib/dsp/sparse';
import {
  ARENA_MXNE_ALPHA,
  ARENA_METHODS,
  makeScenarios,
  runArena,
  vertexAreas,
  SCENARIO_LABEL,
  type ArenaData,
  type ArenaMethod,
  type ArenaResult,
  type Scenario,
  type ScenarioId,
} from '../../../lib/dsp/inverseCompare';
import { afterPaint, linearInverse, loadModel, mm, type Model } from './resShared';
import { arenaCode } from './code/compareInverse';

export const ARENA_RHO = 0.98;

const VIEWS: Record<ScenarioId, ViewName[]> = {
  focal: ['lateral-left', 'dorsal'],
  deep: ['lateral-left', 'ventral'],
  two: ['lateral-left', 'lateral-right'],
  correlated: ['lateral-left', 'lateral-right'],
  close: ['lateral-left', 'dorsal'],
  extended: ['dorsal', 'lateral-left'],
};

const METHOD_LABEL: Record<ArenaMethod, string> = {
  MNE: 'MNE',
  dSPM: 'dSPM',
  sLORETA: 'sLORETA',
  eLORETA: 'eLORETA',
  LCMV: 'LCMV',
  MxNE: 'MxNE',
};

type SnrKey = '10' | '3' | '1';

export default function CIArena() {
  const [model, setModel] = useState<Model | null>(null);
  const [scenarios, setScenarios] = useState<Record<ScenarioId, Scenario> | null>(null);
  const [extra, setExtra] = useState<{ areas: Float64Array; nb: number[][] } | null>(null);
  const [sid, setSid] = useState<ScenarioId>('correlated');
  const [snr, setSnr] = useState<SnrKey>('3');
  const [data, setData] = useState<ArenaData>('recording');
  const [seed, setSeed] = useState(1);
  const [method, setMethod] = useState<ArenaMethod>('LCMV');
  const [inflated, setInflated] = useState(false);
  const [results, setResults] = useState<ArenaResult[] | null>(null);
  const [busy, setBusy] = useState(true);

  useEffect(() => {
    Promise.all([loadModel('64'), loadLeadfieldFixed()]).then(([m, lf0]) => {
      const sc = makeScenarios(m.mesh, pickMontage(lf0, 'all'));
      sc.correlated.rho = ARENA_RHO;
      setScenarios(sc);
      setExtra({ areas: vertexAreas(m.mesh), nb: vertexNeighbors(m.mesh) });
      setModel(m);
    });
  }, []);

  useEffect(() => {
    if (!model || !scenarios || !extra) return;
    setBusy(true);
    return afterPaint(() => {
      const mn = {
        MNE: linearInverse(model, 'MNE'),
        dSPM: linearInverse(model, 'dSPM'),
        sLORETA: linearInverse(model, 'sLORETA'),
        eLORETA: linearInverse(model, 'eLORETA'),
      };
      const r = runArena(
        model.lf,
        model.noiseCov,
        mn,
        scenarios[sid],
        Number(snr),
        data,
        seed,
        model.mesh,
        extra.areas,
        extra.nb,
        (g, Cd, Cn) => makeLcmv(g, Cd, Cn),
        (g, Cn, d) => mxne(g, Cn, d, { alpha: ARENA_MXNE_ALPHA }),
      );
      setResults(r);
      setBusy(false);
    });
  }, [model, scenarios, extra, sid, snr, data, seed]);

  const sc = scenarios?.[sid] ?? null;
  const shown = results?.find((r) => r.method === method) ?? null;
  const markers = useMemo<BrainMarker[]>(() => {
    if (!sc) return [];
    return sc.sources
      .filter((vs) => vs.length === 1)
      .map((vs, k) => ({ vertex: vs[0], color: 'var(--fig-ink)', label: sc.sources.length > 1 ? `true ${k + 1}` : 'true source', size: 0.003 }));
  }, [sc]);
  const highlights = useMemo<BrainHighlight[]>(() => (sc && sc.id === 'extended' ? [{ vertices: sc.sources[0], color: 'var(--fig-ink)', mode: 'outline' }] : []), [sc]);
  const values = shown?.map ?? null;

  const controls = (
    <div className="demo-controls">
      <div>
        <div className="demo-sub">Scenario</div>
        <select value={sid} onChange={(e) => setSid(e.target.value as ScenarioId)} aria-label="Scenario">
          {(Object.keys(SCENARIO_LABEL) as ScenarioId[]).map((s) => (
            <option key={s} value={s}>
              {SCENARIO_LABEL[s]}
            </option>
          ))}
        </select>
      </div>
      <WrapSeg
        label="Sensor SNR (RMS signal / RMS noise)"
        options={[
          { value: '10', label: '10' },
          { value: '3', label: '3' },
          { value: '1', label: '1' },
        ]}
        value={snr}
        onChange={setSnr}
      />
      <WrapSeg
        label="Data"
        options={[
          { value: 'recording', label: 'One 3 s recording' },
          { value: 'exact', label: 'Unlimited data' },
        ]}
        value={data}
        onChange={setData}
      />
      <WrapSeg label="Map shown" options={ARENA_METHODS.map((m) => ({ value: m, label: METHOD_LABEL[m] }))} value={method} onChange={setMethod} />
      <div style={{ display: 'flex', gap: '1rem', alignItems: 'center', flexWrap: 'wrap' }}>
        <Checkbox label="Inflated surface" checked={inflated} onChange={setInflated} />
        {data === 'recording' && (
          <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
            New noise
          </button>
        )}
      </div>
    </div>
  );

  return (
    <div>
      {controls}
      <BrainView
        mesh={model?.mesh ?? null}
        values={values}
        colormap="sequential"
        limits={[0, 1]}
        threshold={0.5}
        views={VIEWS[sid]}
        surface={inflated ? 'inflated' : 'pial'}
        markers={markers}
        highlights={highlights}
        colorbar={{ label: `${METHOD_LABEL[method]}, RMS / max` }}
        ariaLabel={`${METHOD_LABEL[method]} estimate for the scenario ${SCENARIO_LABEL[sid]}`}
      />
      <div style={{ overflowX: 'auto', opacity: busy ? 0.5 : 1 }} aria-busy={busy}>
        <table className="demo-table">
          <thead>
            <tr>
              <th>Method</th>
              <th>Peak error</th>
              <th>Sources found</th>
              <th>Area ≥ half max</th>
              <th>of it within 2 cm of the truth</th>
            </tr>
          </thead>
          <tbody>
            {(results ?? []).map((r) => (
              <tr key={r.method} onClick={() => setMethod(r.method)} style={{ cursor: 'pointer', background: r.method === method ? 'var(--accent-soft)' : undefined }}>
                <td>{r.method === method ? <b>{METHOD_LABEL[r.method]}</b> : METHOD_LABEL[r.method]}</td>
                <td>{Number.isFinite(r.score.peakError) ? mm(r.score.peakError) : '–'}</td>
                <td>
                  {r.score.found.filter(Boolean).length} of {r.score.found.length}
                </td>
                <td>{(r.score.areaHalfMax * 1e4).toFixed(1)} cm²</td>
                <td>{Math.round(100 * r.score.areaNearTruth)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="demo-readout">
        <span>{busy ? 'Computing…' : `true sources: ${sc ? (sc.id === 'extended' ? `one patch of ${sc.sources[0].length} vertices, 2 cm radius` : `${sc.sources.length} point source${sc.sources.length > 1 ? 's' : ''}`) : ''}`}</span>
        {sc?.rho ? <span>time-course correlation <b>{sc.rho.toFixed(2)}</b></span> : null}
      </div>
      <p className="demo-note">
        Simulated data on the fsaverage template, 64 electrodes, average reference. Each source is a 7 Hz (second source: 11 Hz) burst of 10 nA·m; noise is the background
        of distributed cortical activity plus sensor noise, and every method is given that noise covariance. MNE, dSPM, sLORETA and eLORETA use λ² = 1/9 and depth
        weighting 0.8 (none for eLORETA); LCMV is unit-noise-gain with 5% regularization and the data covariance of the recording; MxNE uses α = {ARENA_MXNE_ALPHA}% of
        α_max {data === 'recording' ? 'on every 6th sample' : 'on data with the exact covariance'}. Maps: RMS over time, coloured where they reach half their maximum.
        Sources found: a local maximum of at least half the global maximum (and twice the median of the map) within 2 cm of a true source. Click a row to show its map.
      </p>
      <CodeBlock code={arenaCode({ scenario: sid, snr: Number(snr), data, vertices: sc?.sources ?? [], rho: sc?.rho ?? 0 })} title="MNE-Python: the same scenario" />
    </div>
  );
}
