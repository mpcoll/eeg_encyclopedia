/**
 * One simulated source, localized with the minimum-norm family on the fsaverage template
 * (64 electrodes, average reference). Choose the source (presets or click), the method, the
 * regularization (assumed SNR, λ² = 1/SNR²), the depth-weighting exponent and the sensor noise.
 */
import { useMemo, useState } from 'react';
import BrainView, { type BrainMarker, type ViewName } from '../../source/BrainView';
import { vertexPlace } from '../../../lib/data/sourceModel';
import type { MinNormMethod } from '../../../lib/dsp/inverse';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider } from '../ui';
import { explorerCode } from './code/minimumNorm';
import { METHOD_UNIT, PRESET_LABELS, fmtSig, presetSources, useDebounced, useSourceModel, type PresetKey } from './mnShared';
import { SIM_AMPLITUDE, explorerData, explorerOperator, explorerSummary } from './mnSim';

const METHODS: { value: MinNormMethod; label: string }[] = [
  { value: 'MNE', label: 'MNE' },
  { value: 'dSPM', label: 'dSPM' },
  { value: 'sLORETA', label: 'sLORETA' },
  { value: 'eLORETA', label: 'eLORETA' },
];
type NoiseKey = '0' | '0.2' | '0.6';
const NOISE: { value: NoiseKey; label: string }[] = [
  { value: '0', label: 'None' },
  { value: '0.2', label: '0.2 µV (as assumed)' },
  { value: '0.6', label: '0.6 µV (3× more)' },
];

export default function MNExplorer() {
  const { mesh, lf, error } = useSourceModel('64');
  const [preset, setPreset] = useState<PresetKey | 'picked'>('sulcal');
  const [picked, setPicked] = useState<number | null>(null);
  const [method, setMethod] = useState<MinNormMethod>('MNE');
  const [snrUi, setSnr] = useState(3);
  const [depthUi, setDepth] = useState(0.8);
  const [noise, setNoise] = useState<NoiseKey>('0');
  const snr = useDebounced(snrUi);
  const depth = useDebounced(depthUi);

  const presets = useMemo(() => (mesh && lf ? presetSources(mesh, lf) : null), [mesh, lf]);
  const vertex = preset === 'picked' && picked !== null ? picked : presets ? presets[preset === 'picked' ? 'sulcal' : preset] : null;

  const inv = useMemo(() => (lf ? explorerOperator(lf, method, method === 'eLORETA' ? 0 : depth, snr) : null), [lf, method, depth, snr]);
  const data = useMemo(() => (lf && vertex !== null ? explorerData(lf, vertex, Number(noise)) : null), [lf, vertex, noise]);
  const res = useMemo(() => (mesh && inv && data && vertex !== null ? explorerSummary(mesh, inv, data.x, vertex) : null), [mesh, inv, data, vertex]);

  const values = useMemo(() => (res ? Float32Array.from(res.est, Math.abs) : null), [res]);
  const vmax = values ? Math.max(...values) : 1;
  const markers = useMemo<BrainMarker[]>(() => {
    if (vertex === null || !res) return [];
    return [
      { vertex, color: 'var(--fig-accent)' },
      ...(res.peak !== vertex ? [{ vertex: res.peak, color: 'var(--fig-pos)' }] : []),
    ];
  }, [vertex, res]);
  const hemi = mesh && vertex !== null ? mesh.hemi[vertex] : 0;
  const views: ViewName[] = hemi === 0 ? ['lateral-left', 'medial-left', 'ventral'] : ['lateral-right', 'medial-right', 'ventral'];

  const onPick = (v: number) => {
    setPicked(v);
    setPreset('picked');
  };

  const code =
    lf && vertex !== null && mesh && data ? (
      <CodeBlock
        code={explorerCode({
          channels: lf.channels,
          vertex,
          vertexName: vertexPlace(mesh, vertex),
          method,
          depth: method === 'eLORETA' ? 0 : depth,
          snr,
          noise: noise === '0' ? null : Float64Array.from(data.x, (v, c) => v - lf.G[c * lf.nSrc + vertex] * SIM_AMPLITUDE),
          noiseSd: Number(noise),
        })}
        note="The first run downloads fsaverage (about 240 MB). It prints the peak error and spatial dispersion shown above."
      />
    ) : null;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Source (or click the cortex)"
          options={[...(Object.keys(PRESET_LABELS) as PresetKey[]).map((k) => ({ value: k, label: PRESET_LABELS[k] })), ...(picked !== null ? [{ value: 'picked' as const, label: 'Your pick' }] : [])]}
          value={preset}
          onChange={setPreset}
        />
      </div>
      <div className="demo-controls">
        <Segmented label="Method" options={METHODS} value={method} onChange={setMethod} />
        <Segmented label="Sensor noise in the data" options={NOISE} value={noise} onChange={setNoise} />
      </div>
      <div className="demo-controls">
        <Slider label="Assumed SNR (λ² = 1/SNR²)" value={snrUi} min={1} max={20} step={0.5} format={(v) => `${v} (λ² = ${fmtSig(1 / (v * v), 2)})`} onChange={setSnr} />
        {method === 'eLORETA' ? (
          <p className="demo-note" style={{ alignSelf: 'center', margin: 0 }}>
            eLORETA finds its own weights for every source: no depth exponent.
          </p>
        ) : (
          <Slider label="Depth-weighting exponent" value={depthUi} min={0} max={1} step={0.05} format={(v) => (v === 0 ? '0 (none)' : v.toFixed(2))} onChange={setDepth} />
        )}
      </div>
      {error ? (
        <p className="demo-readout">Could not load the template: {error}</p>
      ) : (
        <BrainView
          mesh={mesh}
          values={values}
          colormap="sequential"
          limits={[0, vmax]}
          threshold={0.2 * vmax}
          views={views}
          markers={markers}
          onPick={onPick}
          colorbar={{ label: METHOD_UNIT[method] === 'nA·m' ? `|${method}|, nA·m` : `|${method}|`, format: (v) => fmtSig(v, 2) }}
          ariaLabel="Estimated source activity on the template cortex, with the true source and the estimated peak marked"
        />
      )}
      <p className="demo-note" style={{ marginTop: '0.3rem' }}>
        <span style={{ color: 'var(--fig-accent)' }}>●</span> true source{'  '}
        <span style={{ color: 'var(--fig-pos)' }}>●</span> peak of the estimate (faded where the cortex hides it). Shown above 20% of the peak.
      </p>
      {res && mesh && vertex !== null && data && (
        <div className="demo-readout">
          <span>
            true source: <b>{vertexPlace(mesh, vertex)}</b> (vertex {vertex})
          </span>
          <span>
            peak: <b>{res.peak === vertex ? 'at the true source' : vertexPlace(mesh, res.peak)}</b>, error <b>{res.pleMm.toFixed(1)} mm</b>
          </span>
          <span>
            spatial dispersion <b>{res.sdMm.toFixed(1)} mm</b>
          </span>
          <span>
            value at the source <b>{fmtSig(res.trueValue)}</b>, at the peak <b>{fmtSig(res.peakValue)}</b> {method === 'MNE' || method === 'eLORETA' ? `nA·m (true: ${SIM_AMPLITUDE})` : ''}
          </span>
          <span>
            scalp signal RMS <b>{data.signalRms.toFixed(2)} µV</b>
            {noise !== '0' && (
              <>
                , noise RMS <b>{data.noiseRms.toFixed(2)} µV</b>
              </>
            )}
          </span>
        </div>
      )}
      {code}
    </div>
  );
}
