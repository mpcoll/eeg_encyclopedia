/**
 * One source, one misplaced cap: data are simulated with the electrodes where they really are and
 * localized with the template positions. Same head model for both (a four-shell sphere fitted to
 * the template), so the only error is the electrode positions.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView, { HeadView, type BrainMarker } from '../../source/BrainView';
import { loadSourceMesh, type SourceMesh } from '../../../lib/data/sourceModel';
import { CAP_ERROR_LABELS, coregModel, displaceElectrodes, estimateWithError, gainColumn, meanElectrodeError, peakIndex, type CapError } from '../../../lib/dsp/coregError';
import type { MinNormMethod } from '../../../lib/dsp/inverse';
import { labelTitle } from '../../../lib/dsp/lowDensity';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { capShiftCode } from './code/coregistration';
import { DEFAULT_MONTAGES } from '../../../lib/data/sourceModel';

const MONTAGE = DEFAULT_MONTAGES['64'];
const START = 843; // left precentral gyrus, 2.3 cm below C3

function dist(pos: Float32Array, a: number, b: number) {
  return Math.hypot(pos[3 * a] - pos[3 * b], pos[3 * a + 1] - pos[3 * b + 1], pos[3 * a + 2] - pos[3 * b + 2]);
}

export default function CRCapShift() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [kind, setKind] = useState<CapError>('backward');
  const [d, setD] = useState(20);
  const [method, setMethod] = useState<MinNormMethod>('sLORETA');
  const [j, setJ] = useState(START);
  useEffect(() => {
    loadSourceMesh().then(setMesh);
  }, []);

  const model = useMemo(() => (mesh ? coregModel(mesh, MONTAGE, method) : null), [mesh, method]);
  const uTrue = useMemo(() => (model ? displaceElectrodes(model.u, kind, d / 1000, model.R) : null), [model, kind, d]);

  const res = useMemo(() => {
    if (!model || !uTrue || !mesh) return null;
    const est0 = model.inv.apply(gainColumn(model.gain, j));
    const est = estimateWithError(model, j, uTrue);
    const p0 = peakIndex(est0);
    const p = peakIndex(est);
    let m = 0;
    const abs = new Float32Array(est.length);
    for (let i = 0; i < est.length; i++) {
      abs[i] = Math.abs(est[i]);
      m = Math.max(m, abs[i]);
    }
    for (let i = 0; i < abs.length; i++) abs[i] /= m;
    return { abs, p0, p, ple0: dist(mesh.pos, p0, j), ple: dist(mesh.pos, p, j), shift: dist(mesh.pos, p, p0), elErr: meanElectrodeError(model.u, uTrue, model.R) };
  }, [model, uTrue, mesh, j]);

  // Electrodes where they really are, on the template scalp (same distance from the centre).
  const scalpMarkers = useMemo<BrainMarker[] | undefined>(() => {
    if (!mesh || !model || !uTrue) return undefined;
    const lower = mesh.electrodes.names.map((n) => n.toLowerCase());
    return MONTAGE.map((name, i) => {
      const e = lower.indexOf(name.toLowerCase());
      const c = model.centre;
      const r = Math.hypot(mesh.electrodes.pos[3 * e] - c[0], mesh.electrodes.pos[3 * e + 1] - c[1], mesh.electrodes.pos[3 * e + 2] - c[2]);
      const v = uTrue[i];
      return { pos: [c[0] + r * v[0], c[1] + r * v[1], c[2] + r * v[2]] as [number, number, number], color: 'var(--fig-pos)', size: 0.0035, ghost: false };
    });
  }, [mesh, model, uTrue]);
  const templateElectrodes = useMemo(() => ({ names: MONTAGE, colors: 'var(--fig-muted)', size: 0.0035 }), []);

  const brainMarkers = useMemo<BrainMarker[]>(() => {
    const out: BrainMarker[] = [{ vertex: j, color: 'var(--fig-ink)', label: 'true source' }];
    if (res && res.p !== j) out.push({ vertex: res.p, color: 'var(--fig-pos)', label: 'peak' });
    return out;
  }, [j, res]);

  const lab = (v: number) => {
    if (!mesh) return '';
    const l = mesh.label[v];
    return `${mesh.hemi[v] ? 'right' : 'left'} ${l < 0 ? 'medial wall' : labelTitle(mesh.labelNames[l])}`;
  };

  return (
    <div>
      <div className="demo-controls">
        <Segmented<CapError>
          label="The cap was…"
          value={kind}
          onChange={setKind}
          options={(Object.keys(CAP_ERROR_LABELS) as CapError[]).map((k) => ({ value: k, label: CAP_ERROR_LABELS[k] }))}
        />
        <Slider
          label={kind === 'jitter' ? 'Error per electrode (SD in each direction)' : kind === 'twist' ? 'Displacement at ear level' : 'Displacement at the vertex'}
          value={d}
          min={0}
          max={20}
          step={1}
          unit="mm"
          onChange={setD}
        />
        <Segmented<MinNormMethod> label="Inverse method" value={method} onChange={setMethod} options={[{ value: 'sLORETA', label: 'sLORETA' }, { value: 'dSPM', label: 'dSPM' }]} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <HeadView mesh={mesh} views={['lateral-left', 'dorsal']} columns={2} electrodes={templateElectrodes} markers={scalpMarkers} showBrain={false} scalpAlpha={0.85} viewAspect={1} ariaLabel="Template electrode positions (grey) and where the electrodes really are (orange)" />
          <p className="demo-note" style={{ marginTop: '0.3rem' }}>Grey: the template positions the analysis assumes. Orange: where the electrodes really are.</p>
        </div>
        <div>
          <BrainView mesh={mesh} values={res?.abs} colormap="sequential" limits={[0, 1]} threshold={0.5} views={['lateral-left', 'dorsal']} columns={2} viewAspect={1} markers={brainMarkers} onPick={setJ} colorbar={{ label: `|${method}| / max` }} ariaLabel="Source estimate with the misplaced cap; click to move the true source" />
          <p className="demo-note" style={{ marginTop: '0.3rem' }}>Click the cortex to move the true source. Estimate above half its maximum.</p>
        </div>
      </div>
      {res && mesh && (
        <div className="demo-readout">
          <span>
            source in the <b>{lab(j)}</b>
          </span>
          <span>
            mean electrode error <b>{(res.elErr * 1e3).toFixed(1)}</b> mm
          </span>
          <span>
            peak error with the right positions <b>{(res.ple0 * 1e3).toFixed(1)}</b> mm
          </span>
          <span>
            with the misplaced cap <b>{(res.ple * 1e3).toFixed(1)}</b> mm (peak in the {lab(res.p)}; moved {(res.shift * 1e3).toFixed(1)} mm)
          </span>
        </div>
      )}
      <CodeBlock
        title="The same simulation in MNE-Python"
        code={capShiftCode(kind, d, method, j)}
        note={kind === 'jitter' ? 'The random displacements are drawn with NumPy, so the numbers differ from the browser’s; the rotations match exactly.' : undefined}
      />
    </div>
  );
}
