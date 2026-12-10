/**
 * The null space of the leadfield: source patterns the electrodes cannot see. A true source pattern
 * plus any null-space pattern gives exactly the same electrode data.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { SOURCE_DEG, apply, bump, norm, nullProject, svd, toyLeadfield } from '../../../lib/dsp/toyInverse';
import { PRESET_OPTIONS, SOURCE_CM, ToyHead, electrodeCm, presetSources, type Preset } from './ipShared';
import { nullSpaceCode } from './code/inverseProblem';

type NE = '8' | '16' | '32';

export default function IPNullSpace() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [ne, setNe] = useState<NE>('16');
  const [preset, setPreset] = useState<Preset>('one');
  const [pos, setPos] = useState(-2);
  const [width, setWidth] = useState(0.4);
  const [amount, setAmount] = useState(1);

  const model = useMemo(() => {
    if (!ready) return null;
    const L = toyLeadfield(Number(ne));
    return { L, ...svd(L) };
  }, [ready, ne]);

  const res = useMemo(() => {
    if (!model) return null;
    const j = presetSources(preset);
    const b = bump((pos / (Math.PI * 7)) * 180, width / 100);
    const nb = nullProject(model.V, b);
    const invisibleFraction = norm(nb) / norm(b);
    const peakTrue = Math.max(...j.map(Math.abs));
    const peakNull = Math.max(...nb.map(Math.abs));
    const j0 = nb.map((v) => (v / peakNull) * amount * peakTrue);
    const j1 = j.map((v, i) => v + j0[i]);
    const d = apply(model.L, j);
    const d1 = apply(model.L, j1);
    let maxDiff = 0;
    for (let i = 0; i < d.length; i++) maxDiff = Math.max(maxDiff, Math.abs(d1[i] - d[i]));
    return { j, j1, d, d1, maxDiff, peakData: Math.max(...d.map(Math.abs)), invisibleFraction, energyRatio: norm(j1) / norm(j) };
  }, [model, preset, pos, width, amount]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<NE> label="Electrodes" value={ne} onChange={setNe} options={[{ value: '8', label: '8' }, { value: '16', label: '16' }, { value: '32', label: '32' }]} />
        <Segmented<Preset> label="True sources" value={preset} onChange={setPreset} options={PRESET_OPTIONS} />
      </div>
      <div className="demo-controls">
        <Slider label="Invisible pattern: centre" value={pos} min={-8} max={8} step={0.1} unit="cm" format={(v) => v.toFixed(1)} onChange={setPos} />
        <Slider label="width" value={width} min={0.3} max={3} step={0.05} unit="cm" format={(v) => v.toFixed(2)} onChange={setWidth} />
        <Slider label="amount" value={amount} min={-3} max={3} step={0.1} unit="× the true peak" format={(v) => v.toFixed(1)} onChange={setAmount} />
      </div>
    </>
  );
  const code = <CodeBlock title="The toy model with MNE’s spherical head, and its null space" code={nullSpaceCode(Number(ne))} />;
  if (!model || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const N = SOURCE_DEG.length;
  const ecm = electrodeCm(Number(ne));
  const rel = res.maxDiff / res.peakData;
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <ToyHead arc={res.j1} nElec={Number(ne)} elecValues={res.d1} title="True sources + invisible pattern" />
          <p className="demo-note" style={{ marginTop: 0 }}>
            Coloured arc: 61 radial sources 2 cm below the scalp (orange pointing out, blue pointing in; stronger colour, larger moment). Dots: electrodes, coloured by their potential.
          </p>
        </div>
        <div>
          <LinePlot
            x={SOURCE_CM}
            series={[
              { y: Array.from(res.j1), color: 'var(--c-pitfall)', label: 'with the invisible pattern' },
              { y: Array.from(res.j), color: 'var(--text-muted)', dashed: true, label: 'true' },
            ]}
            xLabel="Position along the cortex (cm from the vertex)"
            yLabel="nA·m"
            width={400}
            height={200}
            title="Sources"
          />
          <LinePlot
            x={ecm}
            series={[
              { y: Array.from(res.d1), color: 'var(--c-pitfall)' },
              { y: Array.from(res.d), color: 'var(--text-muted)', dashed: true },
            ]}
            dots={ecm.map((x, i) => ({ x, y: res.d1[i], color: 'var(--c-pitfall)' }))}
            xLabel="Position along the scalp (cm from the vertex)"
            yLabel="µV"
            width={400}
            height={180}
            title="Electrode data (average reference)"
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          largest change at an electrode <b>{res.maxDiff < 1e-9 ? res.maxDiff.toExponential(1) : fmt(res.maxDiff, 4)}</b> µV ({rel < 1e-6 ? `${rel.toExponential(0)} of the peak` : `${fmt(rel * 100, 3)}% of the peak`})
        </span>
        <span>
          invisible dimensions <b>{N - model.rank}</b> of {N}
        </span>
        <span>
          invisible share of the chosen bump <b>{(res.invisibleFraction * 100).toFixed(1)}</b>%
        </span>
      </div>
      <p className="demo-note">
        Grey dashed: the true sources and their data. Orange: the true sources plus the invisible pattern, the part of a Gaussian bump (centre and width above) that lies in the null space of the leadfield, scaled to the chosen amount. The two data curves overlap: the electrodes record the same values to within rounding error. With {ne} electrodes and an average reference the leadfield has rank {model.rank}, so {N - model.rank} independent patterns of the 61 sources produce no signal at all.
      </p>
      {code}
    </div>
  );
}
