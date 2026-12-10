/**
 * Simulated, noise-free: one Desikan–Killiany label is active as a whole (unit current along the
 * cortical normals). Its estimate is extracted from every label with mean_flip, and each label is
 * painted with its value relative to the active label's own: how far one region leaks into the
 * others. The summary repeats this for all 68 labels (Farahibozorg et al., 2018, did this with
 * cross-talk functions to find how many parcels EEG/MEG can tell apart).
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { MONTAGE_LABELS, type Leadfield, type MontageName } from '../../../lib/data/sourceModel';
import type { LinearInverse, MinNormMethod } from '../../../lib/dsp/inverse';
import { allLabels, labelSignFlip } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { Segmented } from '../ui';
import { leakageCode } from './code/roiExtraction';
import { useReady, useTemplate } from './saHooks';
import { cachedMinNorm, cachedMontage, identityCov } from './saShared';

export const LK_MONTAGES: MontageName[] = ['19', 'erpcore', '64', 'all'];
export const LK_METHODS: MinNormMethod[] = ['MNE', 'dSPM', 'sLORETA', 'eLORETA'];
type Lab = { name: string; hemi: 0 | 1; verts: number[]; flip: Float64Array };

/** |mean_flip| of the estimate in every label when label `src` is active as a whole. */
export function leakageRow(lf: Leadfield, op: LinearInverse, labs: Lab[], src: number): Float64Array {
  const x = new Float64Array(lf.nChan);
  for (const v of labs[src].verts) for (let c = 0; c < lf.nChan; c++) x[c] += lf.G[c * lf.nSrc + v];
  const e = op.apply(x);
  return Float64Array.from(labs, (l) => {
    let s = 0;
    l.verts.forEach((v, k) => (s += l.flip[k] * e[v]));
    return Math.abs(s / l.verts.length);
  });
}

export default function RELeakage() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const [montage, setMontage] = useState<MontageName>('64');
  const [method, setMethod] = useState<MinNormMethod>('dSPM');
  const [src, setSrc] = useState<{ name: string; hemi: 0 | 1 }>({ name: 'superiorparietal', hemi: 0 });

  const labs = useMemo<Lab[] | null>(() => (mesh ? allLabels(mesh).filter((l) => l.verts.length > 0).map((l) => ({ ...l, flip: labelSignFlip(mesh.normals, l.verts) })) : null), [mesh]);
  const model = useMemo(() => {
    if (!ready || !lf || !labs) return null;
    const lfm = cachedMontage(lf, montage);
    const op = cachedMinNorm(`${montage}-white`, lfm, identityCov(lfm.nChan), method);
    // all 68 rows: is each label's own ROI the largest?
    let correct = 0;
    let n50 = 0;
    const rows = labs.map((_, k) => {
      const r = leakageRow(lfm, op, labs, k);
      const self = r[k];
      if (r.every((v) => v <= self)) correct++;
      n50 += r.filter((v, j) => j !== k && v >= 0.5 * self).length;
      return r;
    });
    return { rows, correct, meanN50: n50 / labs.length };
  }, [ready, lf, labs, montage, method]);

  const si = labs ? labs.findIndex((l) => l.name === src.name && l.hemi === src.hemi) : -1;
  const view = useMemo(() => {
    if (!mesh || !labs || !model || si < 0) return null;
    const row = model.rows[si];
    const self = row[si];
    const values = new Float32Array(mesh.nVertices);
    labs.forEach((l, k) => l.verts.forEach((v) => (values[v] = Math.min(1.5, row[k] / self))));
    const ranked = labs.map((l, k) => ({ l, k, r: row[k] / self })).sort((a, b) => b.r - a.r);
    return { values, ranked, n50: ranked.filter((x) => x.k !== si && x.r >= 0.5).length };
  }, [mesh, labs, model, si]);
  const highlights = useMemo(() => (si >= 0 && labs ? [{ vertices: labs[si].verts, color: 'var(--fig-ink)', mode: 'outline' as const }] : []), [labs, si]);
  const onPick = (v: number) => {
    if (!mesh || mesh.label[v] < 0) return;
    setSrc({ name: mesh.labelNames[mesh.label[v]], hemi: mesh.hemi[v] as 0 | 1 });
  };
  const pretty = (l: { name: string; hemi: number }) => `${l.name} (${l.hemi ? 'R' : 'L'})`;

  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Electrodes" options={LK_MONTAGES.map((m) => ({ value: m, label: MONTAGE_LABELS[m] }))} value={montage} onChange={setMontage} />
        <Segmented label="Inverse" options={LK_METHODS.map((m) => ({ value: m, label: m }))} value={method} onChange={setMethod} />
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        Active label: {pretty(src)} (outlined). Each label shows its ROI value relative to the active label’s. Click any label to make it the active one.
      </div>
      <BrainView
        mesh={mesh}
        values={view?.values ?? null}
        colormap="sequential"
        limits={[0, 1]}
        threshold={0.25}
        surface="inflated"
        views={['lateral-left', 'lateral-right', 'medial-left', 'medial-right']}
        columns={2}
        highlights={highlights}
        onPick={onPick}
        colorbar={{ label: 'ROI value / active label’s value', format: (v) => `${Math.round(v * 100)}%` }}
        ariaLabel="Leakage of one active label into every other label"
      />
      {view && model && labs ? (
        <>
          <div className="demo-readout">
            <span>
              largest ROI: <b>{pretty(view.ranked[0].l)}</b>
              {view.ranked[0].k === si ? ' (the active label)' : ` (${Math.round(view.ranked[0].r * 100)}% of the active label’s value)`}
            </span>
            <span>
              other labels at ≥ 50%: <b>{view.n50}</b>
            </span>
            <span>
              over all {labs.length} labels: own ROI largest for <b>{model.correct}</b>; on average <b>{model.meanN50.toFixed(1)}</b> other labels at ≥ 50%
            </span>
          </div>
          <p className="demo-note">
            Next largest: {view.ranked.filter((x) => x.k !== si).slice(0, 4).map((x) => `${pretty(x.l)} ${Math.round(x.r * 100)}%`).join(', ')}. Simulated without noise, so
            this is the resolution of the inverse itself; values above 150% are shown as 150%. Labels below 25% are grey.
          </p>
        </>
      ) : (
        <p className="demo-note">{ready ? 'Computing 68 label estimates…' : 'Loading…'}</p>
      )}
      <CodeBlock code={leakageCode(src.name, src.hemi, montage, method)} title="MNE-Python: the same simulation" />
    </div>
  );
}
