/**
 * Simulated: narrow-band sources A (left postcentral) and B (right postcentral), optionally
 * phase-coupled with a lag, a strong uncoupled rhythm C (right lateral occipital), 300 weak
 * background rhythms and sensor noise. The exact cross-spectrum of the 64 electrodes is projected
 * through a minimum-norm operator and coherency between a seed and every source is mapped.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { vertexDistance } from '../../../lib/data/sourceModel';
import { seedCoherency, sourcePower } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider } from '../ui';
import { seedMapCode } from './code/sourceConnectivity';
import { useReady, useTemplate } from './saHooks';
import { cachedMinNorm, cachedMontage, identityCov } from './saShared';
import { CONN_DEFAULT, connSites, exactCsd } from './scConn';

type Measure = 'abs' | 'imag';
type Method = 'MNE' | 'eLORETA';
type Scenario = 'coupled' | 'none';

export default function SCSeedMap() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const [measure, setMeasure] = useState<Measure>('abs');
  const [method, setMethod] = useState<Method>('MNE');
  const [scenario, setScenario] = useState<Scenario>('coupled');
  const [lag, setLag] = useState(90);
  const [seedChoice, setSeedChoice] = useState<'A' | 'An' | 'clicked'>('A');
  const [seedPick, setSeed] = useState<number | null>(null);

  const sites = useMemo(() => (mesh ? connSites(mesh) : null), [mesh]);
  const seed = seedChoice === 'clicked' && seedPick !== null ? seedPick : seedChoice === 'An' ? (sites?.An ?? 0) : (sites?.A ?? 0);
  const lfm = useMemo(() => (ready && lf ? cachedMontage(lf, '64') : null), [ready, lf]);
  const op = useMemo(() => (lfm ? cachedMinNorm(`64-white-${method}`, lfm, identityCov(64), method) : null), [lfm, method]);
  const csd = useMemo(() => {
    if (!lfm || !sites || !op) return null;
    const S = exactCsd(lfm, sites, { ...CONN_DEFAULT, lagDeg: lag }, scenario === 'coupled');
    return { S, P: sourcePower(op.K, op.nSrc, op.nChan, S) };
  }, [lfm, sites, op, lag, scenario]);
  const res = useMemo(() => {
    if (!csd || !op || !mesh) return null;
    const C = seedCoherency(op.K, op.nSrc, op.nChan, csd.S, seed, csd.P);
    const abs = Float32Array.from(C.re, (r, v) => Math.hypot(r, C.im[v]));
    const im = Float32Array.from(C.im);
    let n5 = 0;
    let imMax = 0;
    for (let v = 0; v < abs.length; v++) {
      if (abs[v] > 0.5) n5++;
      imMax = Math.max(imMax, Math.abs(im[v]));
    }
    return { abs, im, n5, imMax };
  }, [csd, op, seed, mesh]);
  const markers = useMemo(() => {
    if (!sites) return [];
    const m = [
      { vertex: sites.A, color: 'var(--fig-accent)', label: 'A', ghost: false },
      { vertex: sites.B, color: 'var(--fig-accent)', label: 'B', ghost: false },
      { vertex: sites.C, color: 'var(--fig-ink)', label: 'C', ghost: false },
    ];
    if (seed !== sites.A) m.push({ vertex: seed, color: 'var(--c-pitfall)', label: 'seed', ghost: false });
    return m;
  }, [sites, seed]);

  const at = (v: number) => (res ? (measure === 'abs' ? res.abs[v] : res.im[v]) : 0);
  const name = (v: number) => (mesh && mesh.label[v] >= 0 ? `${mesh.labelNames[mesh.label[v]]} (${mesh.hemi[v] ? 'R' : 'L'})` : 'medial wall');
  const lim = res ? Math.max(0.05, res.imMax) : 1;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Map"
          options={[
            { value: 'abs', label: '|coherency|' },
            { value: 'imag', label: 'imaginary coherency' },
          ]}
          value={measure}
          onChange={setMeasure}
        />
        <Segmented
          label="A and B"
          options={[
            { value: 'coupled', label: 'coupled' },
            { value: 'none', label: 'B silent' },
          ]}
          value={scenario}
          onChange={setScenario}
        />
        <Segmented
          label="Inverse"
          options={[
            { value: 'MNE', label: 'MNE' },
            { value: 'eLORETA', label: 'eLORETA' },
          ]}
          value={method}
          onChange={setMethod}
        />
      </div>
      <div className="demo-controls">
        <Segmented
          label="Seed"
          options={[
            { value: 'A', label: 'A' },
            { value: 'An', label: '2 cm from A' },
            ...(seedPick !== null ? [{ value: 'clicked' as const, label: 'clicked point' }] : []),
          ]}
          value={seedChoice}
          onChange={setSeedChoice}
        />
        <Slider label="Phase lag of B behind A" value={lag} min={0} max={180} step={15} unit="°" onChange={setLag} />
      </div>
      <BrainView
        mesh={mesh}
        values={res ? (measure === 'abs' ? res.abs : res.im) : null}
        colormap={measure === 'abs' ? 'sequential' : 'diverging'}
        limits={measure === 'abs' ? [0, 1] : [-lim, lim]}
        threshold={measure === 'abs' ? 0.1 : 0.1 * lim}
        views={['dorsal', 'lateral-left', 'lateral-right', 'posterior']}
        columns={2}
        markers={markers}
        onPick={(v) => (setSeed(v), setSeedChoice('clicked'))}
        colorbar={{ label: measure === 'abs' ? '|coherency| with the seed' : 'imaginary coherency with the seed' }}
        ariaLabel="Coherency between the seed source and every cortical source"
      />
      {res && sites && mesh ? (
        <>
          <div className="demo-readout">
            <span>
              seed: <b>{seed === sites.A ? 'A' : seed === sites.An ? '2 cm from A' : name(seed)}</b>
            </span>
            {(
              [
                ['2 cm from A', sites.An],
                ['B', sites.B],
                ['2 cm from B', sites.Bn],
                ['C', sites.C],
              ] as const
            ).map(([l, v]) => (
              <span key={l}>
                {l}: <b>{at(v).toFixed(2)}</b>
              </span>
            ))}
            <span>
              sources with |coherency| &gt; 0.5: <b>{res.n5}</b> of 5124
            </span>
            {seed !== sites.A && (
              <span>
                seed {(vertexDistance(mesh, seed, sites.A) * 100).toFixed(1)} cm from A
              </span>
            )}
          </div>
          <p className="demo-note">
            Simulated: A and B 20 nA·m RMS each{scenario === 'coupled' ? `, coherence 0.6 at a ${lag}° lag` : ' (B silent)'}; C 40 nA·m, uncoupled; 300 background sources of
            6 nA·m; white sensor noise 0.5 µV; 64 electrodes, exact cross-spectrum, {method} with λ² = 1/9. Click the cortex to move the seed.
          </p>
        </>
      ) : (
        <p className="demo-note">Loading the template…</p>
      )}
      <CodeBlock code={seedMapCode(method, lag, scenario === 'coupled')} title="MNE-Python: the same maps" />
    </div>
  );
}
