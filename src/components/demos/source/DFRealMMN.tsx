/**
 * Real data: the ERP CORE mismatch negativity (deviants − standards, grand average of 39
 * participants, 28 channels) fitted with one dipole, a mirror-symmetric pair or two free dipoles on
 * the fsaverage template. Bootstrapping participants shows how far the fit moves; the GOF profile
 * of symmetric pairs against their distance from the midline shows how little the data constrain it.
 */
import { useEffect, useMemo, useState } from 'react';
import ScalpMap from '../../source/ScalpMap';
import GlassBrain, { type GlassDipole } from './dfGlass';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { pickVolumeMontage, type VolumeLeadfield } from '../../../lib/data/sourceVolume';
import { fitAt, fitMulti, fitSingle, momentDir, momentNorm, scanSymmetric, sumSq, toMatrix, type DipoleFit } from '../../../lib/dsp/dipoleFit';
import { gridColumns } from '../../../lib/data/sourceVolume';
import { rng } from '../../../lib/dsp/random';
import { labelVertex, mm, nearestLabel, pct, useTemplate, vpos } from './dfShared';
import { mmnFitCode } from './code/dipoleFitting';

type Model = 'one' | 'symmetric' | 'two';
type Win = 'erpcore' | 'peak';
const WINDOWS: Record<Win, [number, number]> = { erpcore: [0.125, 0.225], peak: [0.17, 0.21] };
const COLORS = ['var(--fig-pos)', 'var(--fig-neg)'];

/** Mean map over a window for a set of participants (with repetition), average-referenced. */
function windowMap(avg: ErpcoreAverages, subs: number[], win: [number, number], signs?: number[]): Float64Array {
  const nc = avg.meta.channels.length;
  const idx: number[] = [];
  avg.times.forEach((t, i) => t >= win[0] - 1e-9 && t <= win[1] + 1e-9 && idx.push(i));
  const y = new Float64Array(nc);
  subs.forEach((s, k) => {
    const sg = signs ? signs[k] : 1;
    for (let c = 0; c < nc; c++) {
      const d = avg.data[0][s][c];
      const st = avg.data[1][s][c];
      let acc = 0;
      for (const i of idx) acc += d[i] - st[i];
      y[c] += (sg * acc) / idx.length / subs.length;
    }
  });
  let m = 0;
  for (let c = 0; c < nc; c++) m += y[c] / nc;
  return y.map((v) => v - m);
}

function fitModel(vol: VolumeLeadfield, y: Float64Array, model: Model, refineIt = true): DipoleFit {
  const { Y, nT } = toMatrix(y);
  if (model === 'one') return fitSingle(vol, Y, nT, { refine: refineIt });
  if (model === 'two') return fitMulti(vol, Y, nT, 2, { refine: refineIt });
  const s = scanSymmetric(vol, Y, nT);
  const [a, b] = s.pairs[s.best];
  const f = fitAt([gridColumns(vol, a), gridColumns(vol, b)], Y, vol.nChan, nT);
  const p = (q: number) => [vol.pos[3 * q], vol.pos[3 * q + 1], vol.pos[3 * q + 2]] as [number, number, number];
  return { pos: [p(a), p(b)], moments: f.moments, gof: f.gof, rss: f.rss };
}

export default function DFRealMMN() {
  const { tpl, error } = useTemplate({ vol: true });
  const [avg, setAvg] = useState<ErpcoreAverages | null>(null);
  const [model, setModel] = useState<Model>('one');
  const [win, setWin] = useState<Win>('erpcore');
  const [boot, setBoot] = useState<{ key: string; pts: [number, number, number][] } | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    loadErpcoreAverages('mmn').then(setAvg);
  }, []);

  const vol = useMemo(() => (tpl?.vol && avg ? pickVolumeMontage(tpl.vol, avg.meta.channels_mne) : null), [tpl, avg]);
  const all = useMemo(() => (avg ? avg.meta.subjects.map((_, i) => i) : []), [avg]);
  const y = useMemo(() => (avg ? windowMap(avg, all, WINDOWS[win]) : null), [avg, all, win]);
  const key = `${model}|${win}`;

  const res = useMemo(() => {
    if (!vol || !y || !avg) return null;
    const fit = fitModel(vol, y, model);
    const { Y, nT } = toMatrix(y);
    const scan = model === 'one' ? fitSingle(vol, Y, nT, { refine: false }).scan : null;
    // symmetric-pair GOF profile against distance from the midline
    const s = scanSymmetric(vol, Y, nT);
    const prof = new Map<number, number>();
    s.pairs.forEach(([a], i) => {
      const x = Math.round(-vol.pos[3 * a] * 1000);
      prof.set(x, Math.max(prof.get(x) ?? -Infinity, s.gof[i]));
    });
    const xs = [...prof.keys()].sort((a, b) => a - b);
    // ± average: flip the sign of every other participant to estimate the noise left in the average
    const signs = all.map((_, i) => (i === all.length - 1 && all.length % 2 ? 0 : i % 2 ? -1 : 1));
    const noise = windowMap(avg, all, WINDOWS[win], signs);
    const ceiling = 1 - sumSq(noise) / sumSq(y);
    return { fit, scan, xs, prof: xs.map((x) => prof.get(x)!), ceiling, symBest: s.gof[s.best] };
  }, [vol, y, avg, model, all]);

  const heschl = useMemo(() => (tpl ? Math.abs(vpos(tpl.mesh, labelVertex(tpl.mesh, 'transversetemporal', 'lh'))[0]) * 1000 : 45), [tpl]);
  const dipoles = useMemo<GlassDipole[]>(() => (res ? res.fit.pos.map((p, i) => ({ pos: p, dir: momentDir(res.fit.moments[i], 1), color: COLORS[i] })) : []), [res]);
  const top = res?.scan ? Math.max(...res.scan) : 1;
  const cloud = useMemo(() => (boot && boot.key === key ? boot.pts.map((p) => ({ pos: p })) : undefined), [boot, key]);

  const runBoot = () => {
    if (!avg || !vol) return;
    setBusy(true);
    setTimeout(() => {
      const r = rng(17);
      const pts: [number, number, number][] = [];
      const n = model === 'one' ? 60 : 30;
      for (let b = 0; b < n; b++) {
        const subs = all.map(() => Math.floor(r() * all.length));
        const f = fitModel(vol, windowMap(avg, subs, WINDOWS[win]), model, model === 'one');
        pts.push(...f.pos);
      }
      setBoot({ key, pts });
      setBusy(false);
    }, 20);
  };

  if (error) return <p className="demo-note">Could not load the template: {error}</p>;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Model"
          options={[
            { value: 'one', label: 'One dipole' },
            { value: 'symmetric', label: 'Symmetric pair' },
            { value: 'two', label: 'Two free dipoles' },
          ]}
          value={model}
          onChange={setModel}
        />
        <Segmented
          label="Window"
          options={[
            { value: 'erpcore', label: '125–225 ms (ERP CORE)' },
            { value: 'peak', label: '170–210 ms (peak)' },
          ]}
          value={win}
          onChange={setWin}
        />
      </div>
      <div>
        <div className="demo-panel-title">Fitted dipoles{cloud ? ' and bootstrap fits (dots)' : ''}</div>
        <GlassBrain
          mesh={tpl?.mesh ?? null}
          vol={vol}
          values={res?.scan}
          range={[Math.max(0, top - 0.05), top]}
          valueLabel="GOF of one dipole"
          formatValue={(v) => pct(v)}
          dipoles={dipoles}
          cloud={cloud}
        />
      </div>
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">MMN, deviants − standards (µV, average reference)</div>
          {tpl && avg && y && <ScalpMap mesh={tpl.mesh} channels={avg.meta.channels_mne} values={y} unit="µV" />}
        </div>
        <div>
        {res && (
          <div className="demo-readout">
            <span>
              GOF <b>{pct(res.fit.gof)}</b> (noise ceiling from the ± average: {pct(res.ceiling)})
            </span>
            {res.fit.pos.map((p, i) => (
              <span key={i}>
                Dipole {res.fit.pos.length > 1 ? i + 1 : ''} at <b>{p.map((v) => mm(v)).join(', ')} mm</b>, {momentNorm(res.fit.moments[i], 1).toFixed(1)} nA·m: {tpl ? nearestLabel(tpl.mesh, p) : ''}
              </span>
            ))}
          </div>
        )}
        <div className="demo-controls" style={{ marginTop: '0.4rem' }}>
          <button type="button" className="demo-button" onClick={runBoot} disabled={busy || !res}>
            {busy ? 'Resampling…' : `Bootstrap the participants (${model === 'one' ? 60 : 30} resamples)`}
          </button>
        </div>
        </div>
      </div>
      {res && (
        <LinePlot
          x={res.xs}
          series={[{ y: res.prof.map((g) => 100 * g), label: 'best symmetric pair' }]}
          vlines={[{ x: heschl, label: 'Heschl’s gyrus' }]}
          xLabel="Distance of each dipole from the midline (mm)"
          yLabel="GOF (%)"
          height={200}
          title="How well a mirror-symmetric pair fits, by distance from the midline"
        />
      )}
      {avg && (
        <CodeBlock
          code={mmnFitCode({ lo: WINDOWS[win][0], hi: WINDOWS[win][1], model, subjects: avg.meta.subjects, channels: avg.meta.channels_mne })}
          title="MNE-Python: the same fits from the authors’ files"
          note="Downloads the 39 participants’ epochs from OSF (about 8 MB each). fit_dipole searches continuously on the BEM; the browser refines a 10 mm grid with an interpolated leadfield (0.8 mm apart for the default single dipole)."
        />
      )}
    </div>
  );
}
