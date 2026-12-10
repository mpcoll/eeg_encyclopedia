/**
 * Simulated: one cortical area (a whole Desikan–Killiany label, or a 1 cm patch inside it) is
 * active along the cortical normals with a Gaussian time course peaking at 150 ms. Scalp data
 * (64 channels, white noise, amplitude SNR 3) → dSPM → the label's time course extracted four
 * ways, as MNE's extract_label_time_course does.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { simulateScalp, type SourceMesh } from '../../../lib/data/sourceModel';
import { allLabels, extractRoi, labelSignFlip, type RoiMode } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented } from '../ui';
import { roiModesCode } from './code/roiExtraction';
import { useReady, useTemplate } from './saHooks';
import { applyRows, bump, cachedMinNorm, cachedMontage, identityCov, patchAround } from './saShared';

export const RM_LABELS: { name: string; hemi: 0 | 1; title: string }[] = [
  { name: 'precentral', hemi: 0, title: 'Precentral (L)' },
  { name: 'superiortemporal', hemi: 0, title: 'Superior temporal (L)' },
  { name: 'postcentral', hemi: 0, title: 'Postcentral (L)' },
  { name: 'supramarginal', hemi: 1, title: 'Supramarginal (R)' },
  { name: 'fusiform', hemi: 1, title: 'Fusiform (R)' },
  { name: 'lateraloccipital', hemi: 1, title: 'Lateral occipital (R)' },
  { name: 'insula', hemi: 0, title: 'Insula (L)' },
];
export const RM_MODES: { mode: RoiMode; label: string; color: string }[] = [
  { mode: 'mean', label: 'mean', color: 'var(--c-pitfall)' },
  { mode: 'mean_flip', label: 'mean_flip', color: 'var(--accent)' },
  { mode: 'pca_flip', label: 'pca_flip', color: 'var(--c-decide)' },
  { mode: 'max', label: 'max', color: 'var(--c-math)' },
];
export const RM_TIMES = Float64Array.from({ length: 200 }, (_, i) => -0.1 + i / 250);
export const RM_PEAK = 0.15;
const PEAK_IDX = Math.round((RM_PEAK + 0.1) * 250) - 1; // 0.148 s, the sample nearest the peak
export const RM_TOTAL_NAM = 50; // total source strength spread over the active area (nA·m)

/** Vertex of a label nearest to the label's centroid (source positions). */
export function labelCentre(mesh: SourceMesh, verts: number[]): number {
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (const v of verts) {
    cx += mesh.pos[3 * v];
    cy += mesh.pos[3 * v + 1];
    cz += mesh.pos[3 * v + 2];
  }
  cx /= verts.length;
  cy /= verts.length;
  cz /= verts.length;
  let best = verts[0];
  let bd = Infinity;
  for (const v of verts) {
    const d = (mesh.pos[3 * v] - cx) ** 2 + (mesh.pos[3 * v + 1] - cy) ** 2 + (mesh.pos[3 * v + 2] - cz) ** 2;
    if (d < bd) {
      bd = d;
      best = v;
    }
  }
  return best;
}

function corr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return aa > 0 && bb > 0 ? ab / Math.sqrt(aa * bb) : 0;
}

export default function REModes() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const [choice, setChoice] = useState(0);
  const [area, setArea] = useState<'label' | 'patch'>('label');
  const [clicked, setClicked] = useState<number | null>(null);

  const labels = useMemo(() => (mesh ? allLabels(mesh) : null), [mesh]);
  const target = RM_LABELS[choice];
  const lab = useMemo(() => labels?.find((l) => l.name === target.name && l.hemi === target.hemi) ?? null, [labels, target]);
  const centre = useMemo(() => (mesh && lab ? (clicked !== null && lab.verts.includes(clicked) ? clicked : labelCentre(mesh, lab.verts)) : null), [mesh, lab, clicked]);

  const res = useMemo(() => {
    if (!ready || !mesh || !lf || !lab || centre === null) return null;
    const lf64 = cachedMontage(lf, '64');
    const op = cachedMinNorm('64-white', lf64, identityCov(lf64.nChan), 'dSPM');
    const active = area === 'label' ? lab.verts : patchAround(mesh.pos, mesh.hemi, centre, 0.01).filter((v) => mesh.label[v] === mesh.label[centre]);
    const tc = bump(RM_TIMES, RM_PEAK, 0.025, RM_TOTAL_NAM / active.length);
    const { data } = simulateScalp(lf64, active.map((v) => ({ index: v, amplitude: tc })), { snr: 3, seed: 2 });
    const rows = applyRows(op, lab.verts, data);
    const flip = labelSignFlip(mesh.normals, lab.verts);
    const curves = RM_MODES.map(({ mode }) => extractRoi(rows, flip, mode));
    const truth = bump(RM_TIMES, RM_PEAK, 0.025, 1);
    const map = new Float32Array(mesh.nVertices);
    const peakRow = op.apply(data.map((r) => r[PEAK_IDX]));
    for (let v = 0; v < mesh.nVertices; v++) map[v] = peakRow[v];
    const nPos = lab.verts.filter((_, k) => rows[k][PEAK_IDX] > 0).length;
    return { active, curves, truth, flip, map, nPos };
  }, [ready, mesh, lf, lab, centre, area]);

  const highlights = useMemo(() => (lab ? [{ vertices: lab.verts, color: 'var(--fig-ink)', mode: 'outline' as const }] : []), [lab]);
  const markers = useMemo(() => (centre !== null && area === 'patch' ? [{ vertex: centre, color: 'var(--fig-accent)', label: 'patch centre' }] : []), [centre, area]);
  const hemiName = target.hemi ? 'right' : 'left';
  const views = useMemo(() => [`lateral-${hemiName}`, `medial-${hemiName}`, 'ventral'] as ('lateral-left' | 'lateral-right' | 'medial-left' | 'medial-right' | 'ventral')[], [hemiName]);
  const onPick = (v: number) => {
    if (!mesh) return;
    const name = mesh.labelNames[mesh.label[v]];
    const k = RM_LABELS.findIndex((l) => l.name === name && l.hemi === mesh.hemi[v]);
    if (k >= 0) {
      setChoice(k);
      setClicked(v);
    }
  };

  const vmax = res ? Math.max(...Array.from(res.map, Math.abs)) : 1;
  const yMax = res ? Math.max(1, ...res.curves.flatMap((c) => Array.from(c, Math.abs))) : 1;
  const nFlip = res ? Array.from(res.flip).filter((f) => f < 0).length : 0;

  return (
    <div>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">Label (or click one of these on the brain)</div>
          <select value={choice} onChange={(e) => (setChoice(Number(e.target.value)), setClicked(null))} aria-label="Label">
            {RM_LABELS.map((l, k) => (
              <option key={k} value={k}>
                {l.title}
              </option>
            ))}
          </select>
        </div>
        <Segmented
          label="Active area"
          options={[
            { value: 'label', label: 'whole label' },
            { value: 'patch', label: '1 cm patch' },
          ]}
          value={area}
          onChange={setArea}
        />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">dSPM at 148 ms (label outlined, inflated surface)</div>
          <BrainView
            mesh={mesh}
            values={res?.map ?? null}
            limits={[-vmax, vmax]}
            threshold={0.15 * vmax}
            surface="inflated"
            views={views}
            columns={3}
            highlights={highlights}
            markers={markers}
            onPick={onPick}
            colorbar={{ label: 'dSPM' }}
            ariaLabel="Signed dSPM estimate on the inflated cortex, with the chosen label outlined"
          />
        </div>
        <div>
          <div className="demo-panel-title">The label’s time course, four ways</div>
          {res ? (
            <>
              <LinePlot
                x={Array.from(RM_TIMES, (t) => t * 1000)}
                width={400}
                height={250}
                yDomain={[-yMax * 1.05, yMax * 1.05]}
                xLabel="Time (ms)"
                yLabel="dSPM"
                series={[
                  ...RM_MODES.map((m, k) => ({ y: Array.from(res.curves[k]), color: m.color, label: m.label })),
                  { y: Array.from(res.truth, (v) => v * yMax), color: 'var(--text-muted)', label: 'true shape', dashed: true },
                ]}
              />
              <div className="demo-legend">
                {RM_MODES.map((m) => (
                  <span key={m.mode} style={{ ['--sw' as string]: m.color }}>
                    {m.label}
                  </span>
                ))}
                <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>true time course (shape only)</span>
              </div>
            </>
          ) : (
            <p className="demo-note">Loading the template…</p>
          )}
        </div>
      </div>
      {res && lab && (
        <>
          <div className="demo-readout">
            {RM_MODES.map((m, k) => (
              <span key={m.mode}>
                {m.label}: <b>{(res.curves[k][PEAK_IDX] >= 0 ? '+' : '−') + Math.abs(res.curves[k][PEAK_IDX]).toFixed(2)}</b> at 148 ms, r = {corr(res.curves[k], res.truth).toFixed(2)}
              </span>
            ))}
          </div>
          <p className="demo-note">
            {lab.verts.length} vertices in the label; the sign flip turns {nFlip} of them ({Math.round((100 * nFlip) / lab.verts.length)}%) around, and at 148 ms the
            estimate is positive at {res.nPos} and negative at {lab.verts.length - res.nPos}. Active: {res.active.length} vertices, {RM_TOTAL_NAM} nA·m in total. r is the
            correlation of each extracted time course with the true one (−1 = right shape, wrong sign).
          </p>
        </>
      )}
      <CodeBlock code={roiModesCode(target.name, target.hemi, area, centre)} title="MNE-Python: the same simulation" />
    </div>
  );
}
