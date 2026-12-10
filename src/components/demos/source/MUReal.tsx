/**
 * Real data: the signal subspace of ERP CORE difference waves (grand averages, 28 channels) in the
 * authors' measurement windows, and RAP-MUSIC on the fsaverage template. One topography carries
 * almost all of the variance, so the data support one source configuration per window, and the
 * scan's best single source on a 28-channel cap is a deep medial position.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreAverages, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { pickMontage } from '../../../lib/data/sourceModel';
import { toMatrix } from '../../../lib/dsp/dipoleFit';
import { prepareMusic, rapMusic } from '../../../lib/dsp/music';
import { nearestLabel, pct, useTemplate, vpos } from './dfShared';
import { musicRealCode } from './code/music';

type Par = 'n170' | 'mmn' | 'p3' | 'n400';
const PARS: { value: Par; label: string }[] = [
  { value: 'n170', label: 'N170' },
  { value: 'mmn', label: 'MMN' },
  { value: 'p3', label: 'P3' },
  { value: 'n400', label: 'N400' },
];

export default function MUReal() {
  const { tpl, error } = useTemplate({ free: true });
  const [par, setPar] = useState<Par>('n170');
  const [nDip, setNDip] = useState(2);
  const [data, setData] = useState<Partial<Record<Par, ErpcoreAverages>>>({});
  useEffect(() => {
    if (data[par]) return;
    loadErpcoreAverages(par as ErpcoreParadigm).then((a) => setData((d) => ({ ...d, [par]: a })));
  }, [par]);
  const avg = data[par];

  const res = useMemo(() => {
    if (!tpl?.free || !avg) return null;
    const [lo, hi] = avg.meta.measurement.window_ms.map((v) => v / 1000);
    const idx: number[] = [];
    avg.times.forEach((t, i) => t >= lo - 1e-9 && t <= hi + 1e-9 && idx.push(i));
    const ns = avg.meta.subjects.length;
    const rows = avg.meta.channels.map((_, c) =>
      Float64Array.from(idx, (t) => {
        let s = 0;
        for (let k = 0; k < ns; k++) s += avg.data[0][k][c][t] - avg.data[1][k][c][t];
        return s / ns;
      }),
    );
    const meanMap = rows.map((r) => r.reduce((a, b) => a + b, 0) / r.length);
    const mm0 = meanMap.reduce((a, b) => a + b, 0) / meanMap.length;
    const lfF = pickMontage(tpl.free, avg.meta.channels_mne, { mesh: tpl.mesh });
    const { Y, nT } = toMatrix(rows);
    const prep = prepareMusic({ G: lfF.G, nChan: lfF.nChan, nSrc: lfF.nSrc }, Y, nT);
    const rap = rapMusic(prep, nDip);
    const total = Array.from(prep.eig).reduce((a, b) => a + b, 0);
    return { rap, eig: Array.from(prep.eig.slice(0, 6)).map((e) => e / total), map: meanMap.map((v) => v - mm0), window: [lo, hi], nT };
  }, [tpl, avg, nDip]);

  const markers = useMemo(
    () => (tpl && res ? res.rap.steps.map((s, i) => ({ vertex: tpl.mesh.ico3[s.source], color: i === 0 ? 'var(--fig-pos)' : 'var(--fig-neg)', size: 0.004 })) : []),
    [tpl, res],
  );
  if (error) return <p className="demo-note">Could not load the template: {error}</p>;
  const meas = avg?.meta.measurement;

  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Component" options={PARS} value={par} onChange={setPar} />
        <Segmented label="Dipoles" options={[1, 2, 3].map((n) => ({ value: String(n), label: String(n) }))} value={String(nDip)} onChange={(v) => setNDip(Number(v))} />
      </div>
      <div>
        <div>
          <div className="demo-panel-title">First RAP-MUSIC scan (orange: first pick, blue: later picks)</div>
          <BrainView
            mesh={tpl?.mesh ?? null}
            values={res?.rap.steps[0].corr}
            colormap="sequential"
            limits={[0.8, 1]}
            threshold={0.8}
            views={['lateral-left', 'medial-left', 'lateral-right']}
            columns={3}
            viewAspect={1}
            markers={markers}
            colorbar={{ label: 'Subspace correlation', format: (v) => v.toFixed(2) }}
            ariaLabel="RAP-MUSIC scan of a real ERP on the template cortex"
          />
        </div>
      </div>
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">
            {meas ? `${meas.difference}, mean ${meas.window_ms[0]}–${meas.window_ms[1]} ms (µV)` : 'Loading…'}
          </div>
          {tpl && avg && res && <ScalpMap mesh={tpl.mesh} channels={avg.meta.channels_mne} values={res.map} unit="µV" />}
        </div>
        <div>
      {res && tpl && (
        <div className="demo-readout">
          <span>
            First component: <b>{pct(res.eig[0])}</b> of the variance in the window; second <b>{pct(res.eig[1])}</b>
          </span>
          {res.rap.steps.map((s, i) => (
            <span key={i}>
              Pick {i + 1}: correlation <b>{s.peak.toFixed(3)}</b>, {nearestLabel(tpl.mesh, vpos(tpl.mesh, tpl.mesh.ico3[s.source]))}
            </span>
          ))}
          <span>
            GOF <b>{pct(res.rap.gof)}</b>
          </span>
        </div>
      )}
        </div>
      </div>
      {res && (
        <LinePlot
          x={res.eig.map((_, i) => i + 1)}
          series={[{ y: res.eig.map((e) => 100 * e), label: 'share of the variance' }]}
          dots={res.eig.map((e, i) => ({ x: i + 1, y: 100 * e, color: i < nDip ? 'var(--fig-pos)' : 'var(--fig-muted)' }))}
          xLabel="Component"
          yLabel="% of variance"
          height={170}
          title="Eigenvalues of the grand-average difference wave in the window"
        />
      )}
      {avg && meas && (
        <CodeBlock
          code={musicRealCode({ paradigm: par, subjects: avg.meta.subjects, channels: avg.meta.channels_mne, window: meas.window_ms, nDipoles: nDip })}
          title="MNE-Python: rap_music on the grand average"
          note="Downloads each participant’s epochs from OSF (about 8 MB each)."
        />
      )}
    </div>
  );
}
