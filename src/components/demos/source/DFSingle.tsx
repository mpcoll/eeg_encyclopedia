/**
 * Simulated: a source (a single vertex or a patch of cortex) on fsaverage produces a scalp map
 * through the BEM leadfield; one rotating dipole is fitted to it by a grid scan over the brain
 * volume and a simplex refinement. Shows goodness of fit, localization error, depth and the fitted
 * moment, which for a patch is the vector sum of its currents, not their total.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import GlassBrain from './dfGlass';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { pickMontage, simulateScalp, type MontageName } from '../../../lib/data/sourceModel';
import { pickVolumeMontage } from '../../../lib/data/sourceVolume';
import { dist, fitSingle, momentDir, momentNorm, toMatrix } from '../../../lib/dsp/dipoleFit';
import { depthBelowScalp, labelVertex, mm, nearestLabel, patchSummary, patchVertices, pct, useTemplate } from './dfShared';
import { singleFitCode } from './code/dipoleFitting';

type Preset = 'crown' | 'sulcus' | 'auditory' | 'cingulate' | 'occipital' | 'picked';
const PRESETS: { value: Exclude<Preset, 'picked'>; label: string }[] = [
  { value: 'crown', label: 'Gyral crown' },
  { value: 'sulcus', label: 'Sulcal wall' },
  { value: 'auditory', label: 'Auditory cortex' },
  { value: 'cingulate', label: 'Cingulate (deep)' },
  { value: 'occipital', label: 'Occipital' },
];
const MONTAGES: MontageName[] = ['19', '32', '64', 'all'];
const MONTAGE_SHORT: Record<string, string> = { '19': '19', '32': '32', '64': '64', all: '86' };
const TOTAL = 20; // nA·m spread over the patch

export default function DFSingle() {
  const { tpl, error } = useTemplate({ vol: true });
  const [preset, setPreset] = useState<Preset>('crown');
  const [picked, setPicked] = useState<number | null>(null);
  const [radius, setRadius] = useState(0);
  const [snr, setSnr] = useState(Infinity);
  const [seed, setSeed] = useState(1);
  const [montage, setMontage] = useState<MontageName>('64');

  const centre = useMemo(() => {
    if (!tpl) return null;
    const m = tpl.mesh;
    if (preset === 'picked' && picked !== null) return picked;
    switch (preset) {
      case 'sulcus':
        return labelVertex(m, 'precentral', 'lh', 'sulcus');
      case 'auditory':
        return labelVertex(m, 'transversetemporal', 'lh');
      case 'cingulate':
        return labelVertex(m, 'posteriorcingulate', 'lh');
      case 'occipital':
        return labelVertex(m, 'lateraloccipital', 'rh', 'crown');
      default:
        return labelVertex(m, 'superiorfrontal', 'lh', 'crown');
    }
  }, [tpl, preset, picked]);

  const lf = useMemo(() => (tpl ? pickMontage(tpl.fixed, montage, { mesh: tpl.mesh }) : null), [tpl, montage]);
  const vol = useMemo(() => (tpl?.vol ? pickVolumeMontage(tpl.vol, montage, { mesh: tpl.mesh }) : null), [tpl, montage]);

  const result = useMemo(() => {
    if (!tpl || !lf || !vol || centre === null) return null;
    const verts = patchVertices(tpl.mesh, centre, radius / 1000);
    const per = TOTAL / verts.length;
    const sim = simulateScalp(lf, verts.map((v) => ({ index: v, amplitude: per })), { snr, seed });
    const y = sim.data.map((r) => r[0]);
    const { Y, nT } = toMatrix(y);
    const fit = fitSingle(vol, Y, nT);
    const sum = patchSummary(tpl.mesh, verts, per);
    let ps = 0;
    let pn = 0;
    for (let c = 0; c < lf.nChan; c++) {
      ps += sim.signal[c][0] ** 2;
      pn += sim.noise[c][0] ** 2;
    }
    const q = fit.moments[0];
    const top = Math.max(...fit.scan);
    return {
      verts,
      sum,
      y,
      fit,
      q: momentNorm(q, 1),
      dir: momentDir(q, 1),
      err: dist(fit.pos[0], sum.centroid),
      depthTrue: depthBelowScalp(tpl.mesh, sum.centroid),
      depthFit: depthBelowScalp(tpl.mesh, fit.pos[0]),
      ceiling: ps / (ps + pn),
      top,
      label: nearestLabel(tpl.mesh, fit.pos[0]),
    };
  }, [tpl, lf, vol, centre, radius, snr, seed]);

  const highlights = useMemo(() => (result ? [{ vertices: result.verts, color: 'var(--fig-accent)', mode: 'fill' as const }] : []), [result]);
  const markers = useMemo(() => (centre !== null && result ? [{ vertex: centre, color: 'var(--fig-accent)', size: 0.003 }] : []), [centre, result]);
  const glassRange = useMemo<[number, number]>(() => (result ? [Math.max(0, result.top - 0.1), result.top] : [0, 1]), [result]);

  if (error) return <p className="demo-note">Could not load the template: {error}</p>;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="True source"
          options={[...PRESETS, ...(picked !== null ? [{ value: 'picked' as const, label: 'Clicked' }] : [])]}
          value={preset}
          onChange={setPreset}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Patch radius" value={radius} min={0} max={30} step={5} unit="mm" format={(v) => (v === 0 ? '0 (one vertex)' : String(v))} onChange={setRadius} />
        <Slider
          label="SNR (amplitude)"
          value={Number.isFinite(snr) ? snr : 41}
          min={1}
          max={41}
          step={1}
          format={(v) => (v > 40 ? '∞ (no noise)' : String(v))}
          onChange={(v) => setSnr(v > 40 ? Infinity : v)}
        />
        <Segmented label="Electrodes" options={MONTAGES.map((m) => ({ value: m, label: MONTAGE_SHORT[m] }))} value={montage} onChange={setMontage} />
        {Number.isFinite(snr) && (
          <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>
            New noise
          </button>
        )}
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">The true source (click the cortex to move it)</div>
          <BrainView
            mesh={tpl?.mesh ?? null}
            views={['lateral-left', 'lateral-right', 'medial-left']}
            columns={3}
            viewAspect={1.1}
            highlights={highlights}
            markers={markers}
            onPick={(v) => {
              setPicked(v);
              setPreset('picked');
            }}
            ariaLabel="Cortex with the simulated source patch"
          />
        </div>
        <div>
          <div className="demo-panel-title">Scalp map (µV, average reference)</div>
          {tpl && lf && result && <ScalpMap mesh={tpl.mesh} channels={lf.channels} values={result.y} unit="µV" />}
        </div>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        The fitted dipole (arrow) and the true patch centre (dashed ring)
      </div>
      <GlassBrain
        mesh={tpl?.mesh ?? null}
        vol={vol}
        values={result?.fit.scan}
        range={glassRange}
        valueLabel="GOF of a dipole at each grid point"
        formatValue={(v) => pct(v)}
        dipoles={result ? [{ pos: result.fit.pos[0], dir: result.dir, label: 'fit' }] : []}
        truth={result ? [{ pos: result.sum.centroid }] : []}
      />
      {result && (
        <div className="demo-readout">
          <span>
            GOF <b>{pct(result.fit.gof)}</b>
            {Number.isFinite(snr) && <> (the noise caps it at {pct(result.ceiling)})</>}
          </span>
          <span>
            Error <b>{mm(result.err, 1)} mm</b> from the patch centre
          </span>
          <span>
            Depth below the scalp: true <b>{mm(result.depthTrue)} mm</b>, fitted <b>{mm(result.depthFit)} mm</b>
          </span>
          <span>
            Moment <b>{result.q.toFixed(1)} nA·m</b> (patch: {TOTAL} nA·m in total, {result.sum.netNorm.toFixed(1)} nA·m net over {result.verts.length} {result.verts.length === 1 ? 'source' : 'sources'})
          </span>
          <span>
            Nearest cortex to the fit: <b>{result.label}</b>
          </span>
        </div>
      )}
      <p className="demo-note">
        The source is simulated with the cortical leadfield (5124 sources, current along the cortical normal) and fitted with a separate 10 mm grid of
        1821 positions filling the inner skull, with free orientation. Both come from the same three-layer BEM of fsaverage.
      </p>
      {tpl && centre !== null && (
        <CodeBlock
          code={singleFitCode({ centreVertex: centre, fsVertno: tpl.mesh.meta.fs_vertno, nLh: tpl.mesh.nLh, radiusMm: radius, total: TOTAL, montage: tpl.mesh.montages[montage], snr })}
          title="MNE-Python: simulate the patch and fit one dipole"
          note="MNE computes the BEM field at every step of its simplex search; the browser interpolates the 10 mm grid. Without noise the two fits agree to within a few millimetres; with noise the numbers differ because the random noise differs."
        />
      )}
    </div>
  );
}
