/**
 * The whole cortex: one noise-free test source at each of the 1284 ico-3 vertices, localized with
 * the template electrode positions while the electrodes really sit elsewhere. Map of how far the
 * estimate's peak moves, with the same analysis done offline with the template BEM for comparison.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { DEFAULT_MONTAGES, loadSourceMesh, type SourceMesh } from '../../../lib/data/sourceModel';
import { CAP_ERROR_LABELS, coregModel, cortexError, displaceElectrodes, meanElectrodeError, type CapError, type CortexError } from '../../../lib/dsp/coregError';
import type { MinNormMethod } from '../../../lib/dsp/inverse';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { cortexCode } from './code/coregistration';

const MONTAGE = DEFAULT_MONTAGES['64'];
const BASE = import.meta.env.BASE_URL.replace(/\/$/, '');

interface CheckRow { moved_pct: number; shift_mean_mm: number; shift_p90_mm: number; ple_mean_mm: number }
interface Check {
  conditions: { key: string; kind: CapError; d_mm: number; mean_electrode_error_mm: number }[];
  bem: Record<string, Record<string, CheckRow> & { ple0_mean_mm: number }>;
  sphere: Record<string, Record<string, CheckRow> & { ple0_mean_mm: number }>;
}

export default function CRCortex() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [check, setCheck] = useState<Check | null>(null);
  const [kind, setKind] = useState<CapError>('backward');
  const [d, setD] = useState(10);
  const [method, setMethod] = useState<MinNormMethod>('sLORETA');
  const [res, setRes] = useState<{ key: string; r: CortexError } | null>(null);
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    loadSourceMesh().then(setMesh);
    fetch(`${BASE}/data/src_coreg_check.json`).then((r) => r.json()).then(setCheck).catch(() => setCheck(null));
  }, []);

  const key = `${kind}|${d}|${method}`;
  useEffect(() => {
    if (!mesh) return;
    const signal = { aborted: false };
    const t = setTimeout(() => {
      const m = coregModel(mesh, MONTAGE, method);
      const u = displaceElectrodes(m.u, kind, d / 1000, m.R);
      setProgress(0);
      cortexError(m, u, mesh.ico3, { signal, onProgress: setProgress }).then((r) => {
        if (r) setRes({ key, r });
      });
    }, 150);
    return () => {
      signal.aborted = true;
      clearTimeout(t);
    };
  }, [mesh, kind, d, method, key]);

  const elErr = useMemo(() => {
    if (!mesh) return null;
    const m = coregModel(mesh, MONTAGE, method);
    return meanElectrodeError(m.u, displaceElectrodes(m.u, kind, d / 1000, m.R), m.R);
  }, [mesh, kind, d, method]);

  const values = useMemo(() => (res ? Float32Array.from(res.r.shift, (v) => v * 1e3) : null), [res]);
  const stats = useMemo(() => {
    if (!res) return null;
    const s = res.r.shift;
    let moved = 0;
    let sum = 0;
    let ple0 = 0;
    for (let k = 0; k < s.length; k++) {
      if (s[k] > 0) moved++;
      sum += s[k];
      ple0 += res.r.ple0[k];
    }
    const sorted = Float64Array.from(s).sort();
    return { moved: (100 * moved) / s.length, mean: (1e3 * sum) / s.length, p90: 1e3 * sorted[Math.floor(0.9 * (s.length - 1))], ple0: (1e3 * ple0) / s.length };
  }, [res]);

  const bemRows = check ? check.conditions.filter((c) => c.kind === kind) : [];
  const stale = res?.key !== key;

  return (
    <div>
      <div className="demo-controls">
        <Segmented<CapError> label="The cap was…" value={kind} onChange={setKind} options={(Object.keys(CAP_ERROR_LABELS) as CapError[]).map((k) => ({ value: k, label: CAP_ERROR_LABELS[k] }))} />
        <Slider label={kind === 'jitter' ? 'Error per electrode (SD in each direction)' : kind === 'twist' ? 'Displacement at ear level' : 'Displacement at the vertex'} value={d} min={0} max={20} step={1} unit="mm" onChange={setD} />
        <Segmented<MinNormMethod> label="Inverse method" value={method} onChange={setMethod} options={[{ value: 'sLORETA', label: 'sLORETA' }, { value: 'dSPM', label: 'dSPM' }]} />
      </div>
      <div style={{ marginTop: '0.8rem', opacity: stale ? 0.55 : 1, transition: 'opacity 0.2s' }} aria-busy={stale}>
        <BrainView
          mesh={mesh}
          values={values}
          colormap="sequential"
          limits={[0, 25]}
          views={['lateral-left', 'lateral-right', 'dorsal', 'ventral']}
          columns={4}
          viewAspect={1}
          colorbar={{ unit: 'mm', label: 'How far the peak moved' }}
          ariaLabel="Map of how far the estimate's peak moves when the cap is misplaced"
        />
      </div>
      <div className="demo-readout">
        {stale && <span>computing… {Math.round(progress * 100)}%</span>}
        {elErr !== null && (
          <span>
            mean electrode error <b>{(elErr * 1e3).toFixed(1)}</b> mm
          </span>
        )}
        {stats && (
          <>
            <span>
              peak moved for <b>{stats.moved.toFixed(1)}%</b> of 1284 sources
            </span>
            <span>
              mean shift <b>{stats.mean.toFixed(1)}</b> mm, 90th percentile <b>{stats.p90.toFixed(1)}</b> mm
            </span>
            <span>
              error with the right positions: mean <b>{stats.ple0.toFixed(1)}</b> mm
            </span>
          </>
        )}
      </div>
      {check && bemRows.length > 0 && (
        <div style={{ marginTop: '0.6rem', overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
          <table className="demo-table">
            <caption>Offline check with the template’s three-layer BEM instead of the sphere ({method}, MNE-Python)</caption>
            <thead>
              <tr>
                <th>Displacement</th>
                <th>Mean electrode error</th>
                <th>Peak moved (sphere / BEM)</th>
                <th>Mean shift (sphere / BEM)</th>
              </tr>
            </thead>
            <tbody>
              {bemRows.map((c) => {
                const s = check.sphere[method][c.key];
                const b = check.bem[method][c.key];
                return (
                  <tr key={c.key} style={c.d_mm === d ? { fontWeight: 600 } : undefined}>
                    <td>{c.d_mm} mm</td>
                    <td>{c.mean_electrode_error_mm.toFixed(1)} mm</td>
                    <td>
                      {s.moved_pct.toFixed(0)}% / {b.moved_pct.toFixed(0)}%
                    </td>
                    <td>
                      {s.shift_mean_mm.toFixed(1)} / {b.shift_mean_mm.toFixed(1)} mm
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <CodeBlock title="The same analysis in MNE-Python" code={cortexCode(kind, d, method)} note={kind === 'jitter' ? 'The random displacements are drawn with NumPy, so the numbers differ from the browser’s; the rotations match exactly.' : undefined} />
    </div>
  );
}
