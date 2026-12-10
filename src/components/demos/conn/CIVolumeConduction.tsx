/**
 * Volume conduction: one cortical source (or two coupled ones) under a background of independent
 * sources, seen by 64 electrodes. Maps of coherence, |imaginary coherency| and debiased wPLI²
 * between a seed electrode and every other electrode, at one frequency.
 */
import { useEffect, useMemo, useState } from 'react';
import ScalpMap from '../../source/ScalpMap';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadLeadfieldFixed, loadSourceMesh, pickMontage, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import { VC, pickBackground, seedMaps, simulateScalp } from './connSim';
import { volumeConductionCode } from './code/connectivityIntro';


type Scenario = 'one' | 'two';
const SEEDS = ['C3', 'Cz', 'Fz', 'O1', 'T7'];

export default function CIVolumeConduction() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [lf, setLf] = useState<Leadfield | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [scenario, setScenario] = useState<Scenario>('one');
  const [seedName, setSeedName] = useState('C3');
  const [nEpochs, setNEpochs] = useState(100);
  const [lag, setLag] = useState(60);

  useEffect(() => {
    Promise.all([loadSourceMesh(), loadLeadfieldFixed()])
      .then(([m, l]) => {
        setMesh(m);
        setLf(pickMontage(l, '64'));
      })
      .catch((e) => setError(String(e)));
  }, []);

  const res = useMemo(() => {
    if (!lf) return null;
    const bg = pickBackground(lf.nSrc, VC.nBackground, VC.bgSeed, [VC.a, VC.b]);
    const X = simulateScalp({
      G: lf.G,
      nChan: lf.nChan,
      nSrc: lf.nSrc,
      a: VC.a,
      ampA: VC.ampA,
      ...(scenario === 'two' ? { b: VC.b, ampB: VC.ampB, coupling: VC.coupling, lagDeg: lag } : {}),
      background: bg,
      ampBg: VC.ampBg,
      noise: VC.noise,
      nEpochs,
      seed: VC.seed,
    });
    const seed = lf.channels.indexOf(seedName);
    const maps = seedMaps(X, seed, ['coh', 'imcoh', 'wpli2_debiased']);
    // The seed's connectivity with itself is undefined (NaN), which would poison the spline
    // interpolation: show coherence 1 and zero lagged coupling there.
    const coh = maps.coh.map((v, i) => (i === seed ? 1 : v));
    const abs = maps.imcoh.map((v, i) => (i === seed ? 0 : Math.abs(v)));
    const wpli = maps.wpli2_debiased.map((v, i) => (i === seed ? 0 : v));
    return { coh, imcoh: abs, wpli, signed: maps.imcoh };
  }, [lf, scenario, seedName, nEpochs, lag]);

  if (error) return <p className="demo-readout">Could not load the head model: {error}</p>;
  const ch = lf?.channels ?? [];
  const at = (arr: Float64Array | undefined, name: string) => (arr ? arr[ch.indexOf(name)] : NaN);
  const show = ['C4', 'T8', 'Pz'].filter((n) => n !== seedName);
  const sourceText = scenario === 'one' ? 'one source in the left precentral gyrus' : `left and right precentral sources, correlated (0.7), the right one lagging by ${lag}°`;
  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Sources"
          options={[
            { value: 'one', label: 'One source' },
            { value: 'two', label: 'Two coupled sources' },
          ]}
          value={scenario}
          onChange={setScenario}
        />
        <Segmented label="Seed electrode" options={SEEDS.map((s) => ({ value: s, label: s }))} value={seedName} onChange={setSeedName} />
        <Slider label="Epochs" value={nEpochs} min={20} max={400} step={10} onChange={setNEpochs} />
        {scenario === 'two' && <Slider label="Lag of the right source" value={lag} min={0} max={180} step={5} format={(v) => `${v}°`} onChange={setLag} />}
      </div>
      {mesh && res ? (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '0.6rem' }}>
          <ScalpMap mesh={mesh} channels={ch} values={res.coh} vmax={1} unit="" title="Coherence" highlight={[seedName]} />
          <ScalpMap mesh={mesh} channels={ch} values={res.imcoh} vmax={0.5} unit="" title="|Imaginary coherency|" highlight={[seedName]} />
          <ScalpMap mesh={mesh} channels={ch} values={res.wpli} vmax={0.5} unit="" title="Debiased wPLI²" highlight={[seedName]} />
        </div>
      ) : (
        <p className="demo-readout">Loading the template head…</p>
      )}
      {res && (
        <div className="demo-readout">
          <span>{sourceText}; seed {seedName}</span>
          {show.map((n) => (
            <span key={n}>
              {seedName}–{n}: coherence <b>{at(res.coh, n).toFixed(2)}</b>, |imag. coherency| <b>{at(res.imcoh, n).toFixed(2)}</b>, wPLI² <b>{at(res.wpli, n).toFixed(2)}</b>
            </span>
          ))}
        </div>
      )}
      <CodeBlock code={volumeConductionCode({ scenario, seedName, nEpochs, lag })} title="Python: the same simulation (same random numbers) with the template forward model" />
    </div>
  );
}
