/**
 * Real data: ERP CORE N170 grand average (faces, cars; 37 participants, 28 channels) on the
 * fsaverage template, dSPM with the noise covariance of the averages' baselines; ROI time courses
 * of a chosen Desikan–Killiany label with each extraction mode.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { allLabels, extractRoi, labelSignFlip, type RoiMode } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider } from '../ui';
import { roiRealCode } from './code/roiExtraction';
import { useN170, useReady, useTemplate } from './saHooks';
import { applyRows, cachedMinNorm, cachedMontage } from './saShared';
import { RM_MODES } from './REModes';

export const RN_LABELS: { name: string; hemi: 0 | 1 }[] = [
  { name: 'fusiform', hemi: 1 },
  { name: 'fusiform', hemi: 0 },
  { name: 'lateraloccipital', hemi: 1 },
  { name: 'lateraloccipital', hemi: 0 },
  { name: 'inferiortemporal', hemi: 1 },
  { name: 'inferiortemporal', hemi: 0 },
  { name: 'lingual', hemi: 1 },
  { name: 'superiortemporal', hemi: 1 },
];
const COND_COLORS = ['var(--c-pitfall)', 'var(--accent)', 'var(--text)'];

export default function RERealN170() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const { n170 } = useN170();
  const [lab, setLab] = useState<{ name: string; hemi: 0 | 1 }>(RN_LABELS[0]);
  const [mode, setMode] = useState<RoiMode>('mean_flip');
  const [tMs, setTMs] = useState(129);

  const est = useMemo(() => {
    if (!ready || !mesh || !lf || !n170) return null;
    const lfm = cachedMontage(lf, n170.channels, 'erpcore28');
    const op = cachedMinNorm('erpcore28-n170cov', lfm, n170.noiseCov, 'dSPM');
    return { op, labels: allLabels(mesh) };
  }, [ready, mesh, lf, n170]);

  const roi = useMemo(() => {
    if (!est || !n170 || !mesh) return null;
    const L = est.labels.find((l) => l.name === lab.name && l.hemi === lab.hemi);
    if (!L) return null;
    const flip = labelSignFlip(mesh.normals, L.verts);
    const rows = n170.grand.map((g) => applyRows(est.op, L.verts, g));
    const all = RM_MODES.map((m) => rows.map((r) => extractRoi(r, flip, m.mode)));
    return { L, all };
  }, [est, n170, mesh, lab]);

  const ti = n170 ? Math.max(0, Math.min(n170.times.length - 1, Math.round((tMs / 1000 - n170.times[0]) * 256))) : 0;
  const map = useMemo(() => {
    if (!est || !n170) return null;
    const d = n170.grand[0].map((r, c) => r[ti] - n170.grand[1][c][ti]);
    return Float32Array.from(est.op.apply(d));
  }, [est, n170, ti]);
  const highlights = useMemo(() => (roi ? [{ vertices: roi.L.verts, color: 'var(--fig-ink)', mode: 'outline' as const }] : []), [roi]);
  const onPick = (v: number) => mesh && mesh.label[v] >= 0 && setLab({ name: mesh.labelNames[mesh.label[v]], hemi: mesh.hemi[v] as 0 | 1 });

  const mi = RM_MODES.findIndex((m) => m.mode === mode);
  const times = n170 ? Array.from(n170.times, (t) => t * 1000) : [];
  const curves = roi ? [roi.all[mi][0], roi.all[mi][1], roi.all[mi][0].map((v, i) => v - roi.all[mi][1][i])] : null;
  const win = n170?.window ?? [110, 150];
  const peakIn = (x: Float64Array) => {
    let bi = -1;
    for (let i = 0; i < x.length; i++) if (times[i] >= win[0] && times[i] <= win[1] && (bi < 0 || Math.abs(x[i]) > Math.abs(x[bi]))) bi = i;
    return bi;
  };
  const vmax = map ? Math.max(...Array.from(map, Math.abs)) : 1;
  const yAll = curves ? curves.flatMap((c) => Array.from(c, Math.abs)) : [1];
  const yMax = Math.max(0.5, ...yAll);
  const pretty = (l: { name: string; hemi: number }) => `${l.name} (${l.hemi ? 'R' : 'L'})`;

  return (
    <div>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">Label (or click any label)</div>
          <select
            aria-label="Label"
            value={RN_LABELS.findIndex((l) => l.name === lab.name && l.hemi === lab.hemi)}
            onChange={(e) => setLab(RN_LABELS[Number(e.target.value)])}
          >
            {RN_LABELS.findIndex((l) => l.name === lab.name && l.hemi === lab.hemi) < 0 && <option value={-1}>{pretty(lab)}</option>}
            {RN_LABELS.map((l, k) => (
              <option key={k} value={k}>
                {pretty(l)}
              </option>
            ))}
          </select>
        </div>
        <Segmented label="Extraction" options={RM_MODES.map((m) => ({ value: m.mode, label: m.label }))} value={mode} onChange={setMode} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">
            Faces − cars, dSPM at {tMs} ms ({pretty(lab)} outlined)
          </div>
          <BrainView
            mesh={mesh}
            values={map}
            limits={[-vmax, vmax]}
            threshold={0.3 * vmax}
            surface="inflated"
            views={['ventral', 'lateral-right', 'lateral-left', 'medial-right']}
            columns={2}
            highlights={highlights}
            onPick={onPick}
            colorbar={{ label: 'dSPM (faces − cars)' }}
            ariaLabel="dSPM map of the face effect on the inflated template cortex"
          />
          <Slider label="Map time" value={tMs} min={-100} max={500} step={4} unit="ms" onChange={setTMs} />
        </div>
        <div>
          <div className="demo-panel-title">
            {pretty(lab)}, {mode}
          </div>
          {curves ? (
            <>
              <LinePlot
                x={times}
                width={400}
                height={260}
                xDomain={[-100, 500]}
                yDomain={[-yMax * 1.05, yMax * 1.05]}
                xLabel="Time (ms)"
                yLabel="dSPM"
                spans={[{ x0: win[0], x1: win[1], label: 'N170 window' }]}
                vlines={[{ x: tMs }]}
                series={curves.map((c, k) => ({ y: Array.from(c), color: COND_COLORS[k], dashed: k === 2 }))}
              />
              <div className="demo-legend">
                {['faces', 'cars', 'faces − cars'].map((n, k) => (
                  <span key={n} style={{ ['--sw' as string]: COND_COLORS[k] }}>
                    {n}
                  </span>
                ))}
              </div>
            </>
          ) : (
            <p className="demo-note">Loading ERP CORE and the template…</p>
          )}
        </div>
      </div>
      {roi && (
        <>
          <div className="demo-readout">
            {RM_MODES.map((m, k) => {
              const d = roi.all[k][0].map((v, i) => v - roi.all[k][1][i]);
              const i = peakIn(d);
              return (
                <span key={m.mode}>
                  {m.label}: face effect <b>{(d[i] >= 0 ? '+' : '−') + Math.abs(d[i]).toFixed(2)}</b> at {Math.round(times[i])} ms
                </span>
              );
            })}
          </div>
          <p className="demo-note">
            The face effect is the largest difference between the faces and cars time courses in the authors’ N170 window ({win[0]}–{win[1]} ms). {roi.L.verts.length} vertices in
            the label. The sign of the ROI time courses is set by the label’s average normal (mean_flip, pca_flip) or lost (max), so compare conditions within a mode, not
            polarities across modes.
          </p>
        </>
      )}
      <CodeBlock code={roiRealCode(lab.name, lab.hemi, mode, tMs)} title="MNE-Python: the same analysis" />
    </div>
  );
}
