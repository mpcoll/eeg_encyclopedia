/**
 * Simulated: two sources with time courses of adjustable correlation. MUSIC estimates the signal
 * subspace from the data and scans every cortical position (free orientation, 1284 ico-3 sources)
 * for how well its leadfield fits into that subspace. Correlated sources shrink the subspace; at
 * a correlation of 1 there is one topography for two sources and the scan fails.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { pickMontage, simulateScalp } from '../../../lib/data/sourceModel';
import { dist, toMatrix } from '../../../lib/dsp/dipoleFit';
import { musicScan, prepareMusic } from '../../../lib/dsp/music';
import { labelVertex, mm, nearestLabel, useTemplate, vpos } from './dfShared';
import { pickPeaks, sourceTimeCourses } from './muShared';
import { musicScanCode } from './code/music';

type Config = 'far' | 'near';
const RHOS = [0, 0.5, 0.9, 0.99, 0.999, 1];
const N_TIMES = 200;

export default function MUScan() {
  const { tpl, error } = useTemplate({ free: true });
  const [config, setConfig] = useState<Config>('far');
  const [rhoIdx, setRhoIdx] = useState(0);
  const [snr, setSnr] = useState(5);
  const [rank, setRank] = useState(2);
  const rho = RHOS[rhoIdx];

  const sources = useMemo(() => {
    if (!tpl) return null;
    const m = tpl.mesh;
    return config === 'far'
      ? [labelVertex(m, 'superiortemporal', 'lh'), labelVertex(m, 'inferiorparietal', 'rh', 'crown')]
      : [labelVertex(m, 'precentral', 'lh', 'crown'), labelVertex(m, 'supramarginal', 'lh', 'crown')];
  }, [tpl, config]);

  const res = useMemo(() => {
    if (!tpl?.free || !sources) return null;
    const lf = pickMontage(tpl.fixed, '64', { mesh: tpl.mesh });
    const lfF = pickMontage(tpl.free, '64', { mesh: tpl.mesh });
    const tc = sourceTimeCourses(rho, N_TIMES);
    const { data } = simulateScalp(lf, [{ index: sources[0], amplitude: tc[0] }, { index: sources[1], amplitude: tc[1] }], { snr, seed: 2 });
    const { Y } = toMatrix(data);
    const prep = prepareMusic({ G: lfF.G, nChan: lfF.nChan, nSrc: lfF.nSrc }, Y, N_TIMES);
    const sc = musicScan(prep, rank);
    const peaks = pickPeaks(tpl.mesh, sc.corr, 2);
    return { corr: sc.corr, eig: prep.eig, peaks };
  }, [tpl, sources, rho, snr, rank]);

  const markers = useMemo(() => {
    if (!tpl || !sources || !res) return [];
    return [
      ...sources.map((v, i) => ({ vertex: v, color: 'var(--fig-ink)', size: 0.004, label: i === 0 ? 'true' : undefined })),
      ...res.peaks.map((j) => ({ vertex: tpl.mesh.ico3[j], color: 'var(--fig-pos)', size: 0.003 })),
    ];
  }, [tpl, sources, res]);
  const errs = useMemo(() => {
    if (!tpl || !sources || !res) return null;
    return sources.map((v) => Math.min(...res.peaks.map((j) => dist(vpos(tpl.mesh, tpl.mesh.ico3[j]), vpos(tpl.mesh, v)))));
  }, [tpl, sources, res]);
  const lo = 0.7;

  if (error) return <p className="demo-note">Could not load the template: {error}</p>;
  const eigShown = res ? Array.from(res.eig.slice(0, 8)) : [];
  const total = res ? Array.from(res.eig).reduce((a, b) => a + b, 0) : 1;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Sources"
          options={[
            { value: 'far', label: 'Far apart' },
            { value: 'near', label: '3 cm apart' },
          ]}
          value={config}
          onChange={setConfig}
        />
        <Slider label="Correlation of the two time courses" value={rhoIdx} min={0} max={RHOS.length - 1} step={1} format={(i) => String(RHOS[i])} onChange={setRhoIdx} />
      </div>
      <div className="demo-controls">
        <Slider label="SNR (amplitude)" value={snr} min={1} max={20} step={1} onChange={setSnr} />
        <Segmented label="Signal subspace dimension" options={[1, 2, 3, 4].map((r) => ({ value: String(r), label: String(r) }))} value={String(rank)} onChange={(v) => setRank(Number(v))} />
      </div>
      <BrainView
        mesh={tpl?.mesh ?? null}
        values={res?.corr}
        colormap="sequential"
        limits={[lo, 1]}
        threshold={lo}
        views={['lateral-left', 'dorsal', 'lateral-right']}
        columns={3}
        viewAspect={1.1}
        markers={markers}
        colorbar={{ label: 'Subspace correlation', format: (v) => v.toFixed(2) }}
        ariaLabel="MUSIC subspace correlation on the cortex"
      />
      <p className="demo-note">Black: the true sources. Orange: the two highest peaks of the scan (at least 2.5 cm apart).</p>
      {res && errs && tpl && (
        <div className="demo-readout">
          <span>
            Peak correlations <b>{res.peaks.map((j) => res.corr[j].toFixed(3)).join(' and ')}</b>
          </span>
          <span>
            Distance from each true source to the nearest peak <b>{errs.map((e) => mm(e) + ' mm').join(' and ')}</b>
          </span>
          <span>
            Highest peak: <b>{nearestLabel(tpl.mesh, vpos(tpl.mesh, tpl.mesh.ico3[res.peaks[0]]))}</b>
          </span>
        </div>
      )}
      {res && (
        <LinePlot
          x={eigShown.map((_, i) => i + 1)}
          series={[{ y: eigShown.map((e) => (100 * e) / total), label: 'share of the data' }]}
          dots={eigShown.map((e, i) => ({ x: i + 1, y: (100 * e) / total, color: i < rank ? 'var(--fig-pos)' : 'var(--fig-muted)' }))}
          xLabel="Component (eigenvalue of the data covariance)"
          yLabel="% of variance"
          height={180}
          title="Eigenvalues: the coloured ones span the signal subspace"
        />
      )}
      {tpl && sources && (
        <CodeBlock
          code={musicScanCode({ vertices: sources, fsVertno: tpl.mesh.meta.fs_vertno, nLh: tpl.mesh.nLh, rho, snr, rank, montage: tpl.mesh.montages['64'] })}
          title="MNE-Python: the same scan on the ico-3 source space"
          note="MNE has no plain MUSIC scan (rap_music and trap_music return dipoles), so the code computes the scan in numpy with MNE's forward model, as the browser does. Noise differs (different random generators)."
        />
      )}
    </div>
  );
}
