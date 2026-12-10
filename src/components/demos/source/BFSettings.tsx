/**
 * Beamformer settings with one source (click the cortex to move it): how many samples the data
 * covariance is estimated from, the regularization, and the weight normalization. Unit-gain filters
 * put the maximum in deep cortex whatever the source; unit-noise-gain filters remove that bias;
 * a covariance from few samples needs regularization.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider, fmt } from '../ui';
import { vertexDistance, vertexPlace } from '../../../lib/data/sourceModel';
import { backgroundNoiseCov, twoSourceCov } from '../../../lib/dsp/beamformer';
import { filterPower, makeLcmv } from '../../../lib/dsp/inverse';
import { argmax, labelCentre, useModel } from './bfShared';
import { settingsCode } from './code/beamformers';

type Norm = 'unit-noise-gain' | 'unit-gain';
const SAMPLES = [0, 5000, 1000, 300, 120, 80];
const REGS = [0, 0.001, 0.01, 0.05, 0.1, 0.5, 1];
const AMP = 20;

export default function BFSettings() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const { model, error } = useModel('64');
  const [src, setSrc] = useState<number | null>(null);
  const [si, setSi] = useState(0);
  const [ri, setRi] = useState(3);
  const [norm, setNorm] = useState<Norm>('unit-noise-gain');

  const N = useMemo(() => (ready && model ? backgroundNoiseCov(model.gain) : null), [ready, model]);
  const v = useMemo(() => (model ? src ?? labelCentre(model.mesh, 'precentral', 'lh') : null), [model, src]);

  const out = useMemo(() => {
    if (!model || !N || v === null) return null;
    const { lf, gain } = model;
    const g = Float64Array.from({ length: lf.nChan }, (_, c) => lf.G[c * lf.nSrc + v]);
    const C = twoSourceCov(g, new Float64Array(lf.nChan), AMP, 0, 0, N, SAMPLES[si] || undefined, 5);
    const inv = makeLcmv(gain, C, N, { reg: REGS[ri], weightNorm: norm });
    const p = filterPower(inv, C);
    const vals = new Float32Array(p.length);
    if (norm === 'unit-gain') for (let j = 0; j < p.length; j++) vals[j] = p[j];
    else {
      const pn = filterPower(inv, N);
      for (let j = 0; j < p.length; j++) vals[j] = 10 * Math.log10(p[j] / pn[j]);
    }
    const k = argmax(vals);
    let lo = Infinity;
    for (let j = 0; j < vals.length; j++) lo = Math.min(lo, vals[j]);
    return { vals, k, lo, max: vals[k], atSrc: vals[v], err: vertexDistance(model.mesh, k, v) };
  }, [model, N, v, si, ri, norm]);

  const markers = useMemo(() => (v === null ? [] : [{ vertex: v, color: 'var(--fig-accent)', label: 'source', ghost: true }]), [v]);
  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<Norm>
          label="Weight normalization"
          value={norm}
          onChange={setNorm}
          options={[
            { value: 'unit-noise-gain', label: 'Unit-noise-gain' },
            { value: 'unit-gain', label: 'Unit-gain' },
          ]}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Samples in the data covariance" value={si} min={0} max={SAMPLES.length - 1} step={1} format={(i) => (SAMPLES[i] ? String(SAMPLES[i]) : '∞ (exact)')} onChange={setSi} />
        <Slider label="Regularization (fraction of the mean eigenvalue)" value={ri} min={0} max={REGS.length - 1} step={1} format={(i) => String(REGS[i])} onChange={setRi} />
      </div>
    </>
  );
  const code = <CodeBlock title="One source, LCMV with these settings" code={settingsCode(v ?? 0, SAMPLES[si], REGS[ri], norm)} note={SAMPLES[si] ? 'The samples are drawn with NumPy, so the numbers differ slightly from the browser’s.' : undefined} />;
  if (error) return <p className="demo-readout">Could not load the head model: {error}</p>;
  const db = norm === 'unit-noise-gain';
  return (
    <div>
      {controls}
      <BrainView
        mesh={model?.mesh ?? null}
        values={out?.vals ?? null}
        colormap="sequential"
        limits={out ? (db ? [Math.min(0, out.max - 6), Math.max(out.max, 0.5)] : [0, out.max]) : undefined}
        threshold={out ? (db ? out.max - 3 : 0.5 * out.max) : undefined}
        views={['lateral-left', 'medial-left', 'lateral-right', 'ventral']}
        columns={2}
        markers={markers}
        onPick={setSrc}
        colorbar={db ? { label: 'power over noise', unit: 'dB', format: (x) => fmt(x, 1) } : { label: 'filter output power', unit: 'nA²·m²', format: (x) => fmt(x, 3) }}
        ariaLabel="Beamformer power map; click the cortex to move the source"
      />
      {model && out && v !== null ? (
        <div className="demo-readout">
          <span>
            source in the <b>{vertexPlace(model.mesh, v)}</b> (click the cortex to move it)
          </span>
          <span>
            peak in the <b>{vertexPlace(model.mesh, out.k)}</b>, <b>{fmt(100 * out.err, 2)} cm</b> from the source
          </span>
          <span>
            at the source <b>{db ? `${fmt(out.atSrc, 2)} dB` : `${fmt(out.atSrc, 3)} nA²·m²`}</b>, peak {db ? `${fmt(out.max, 2)} dB` : `${fmt(out.max, 3)} nA²·m²`}
          </span>
        </div>
      ) : (
        <p className="demo-readout">Computing…</p>
      )}
      {code}
    </div>
  );
}
