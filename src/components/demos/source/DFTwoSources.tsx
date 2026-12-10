/**
 * Simulated: two simultaneously active sources (default: left and right Heschl's gyrus, as for an
 * auditory N1) fitted with one, two or three dipoles. One dipole lands between them, deep near the
 * midline, with a respectable goodness of fit; two recover them; a third barely improves the fit.
 * Random starting points show that the two-dipole fit has local minima.
 */
import { useEffect, useMemo, useState } from 'react';
import ScalpMap from '../../source/ScalpMap';
import GlassBrain, { type GlassDipole } from './dfGlass';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { pickMontage, simulateScalp, type MontageName } from '../../../lib/data/sourceModel';
import { pickVolumeMontage } from '../../../lib/data/sourceVolume';
import { dist, fitMulti, fitSingle, momentDir, multiStart, toMatrix, type DipoleFit } from '../../../lib/dsp/dipoleFit';
import { labelVertex, mm, nearestLabel, pct, useTemplate, vpos } from './dfShared';
import { twoFitCode } from './code/dipoleFitting';

type Config = 'auditory' | 'nearby';
const COLORS = ['var(--fig-pos)', 'var(--fig-neg)', 'var(--fig-accent)'];

export default function DFTwoSources() {
  const { tpl, error } = useTemplate({ vol: true });
  const [config, setConfig] = useState<Config>('auditory');
  const [montage, setMontage] = useState<MontageName>('erpcore');
  const [snr, setSnr] = useState(10);
  const [k, setK] = useState<1 | 2 | 3>(1);
  const [fits, setFits] = useState<{ key: string; byK: DipoleFit[]; scan: Float64Array; ceiling: number; y: Float64Array } | null>(null);
  const [starts, setStarts] = useState<{ key: string; list: DipoleFit[] } | null>(null);

  const sources = useMemo(() => {
    if (!tpl) return null;
    const m = tpl.mesh;
    return config === 'auditory'
      ? [labelVertex(m, 'transversetemporal', 'lh'), labelVertex(m, 'transversetemporal', 'rh')]
      : [labelVertex(m, 'precentral', 'lh', 'crown'), labelVertex(m, 'supramarginal', 'lh', 'crown')];
  }, [tpl, config]);
  const key = `${config}|${montage}|${snr}`;

  useEffect(() => {
    if (!tpl?.vol || !sources) return;
    const id = setTimeout(() => {
      const lf = pickMontage(tpl.fixed, montage, { mesh: tpl.mesh });
      const vol = pickVolumeMontage(tpl.vol!, montage, { mesh: tpl.mesh });
      const sim = simulateScalp(lf, sources.map((v) => ({ index: v, amplitude: 20 })), { snr, seed: 3 });
      const y = Float64Array.from(sim.data.map((r) => r[0]));
      const { Y, nT } = toMatrix(y);
      const one = fitSingle(vol, Y, nT);
      const byK: DipoleFit[] = [one, fitMulti(vol, Y, nT, 2), fitMulti(vol, Y, nT, 3)];
      let ps = 0;
      let pn = 0;
      for (let c = 0; c < lf.nChan; c++) {
        ps += sim.signal[c][0] ** 2;
        pn += sim.noise[c][0] ** 2;
      }
      setFits({ key, byK, scan: one.scan, ceiling: ps / (ps + pn), y });
    }, 30);
    return () => clearTimeout(id);
  }, [tpl, sources, montage, snr, key]);

  const runStarts = () => {
    if (!tpl?.vol || !fits) return;
    const vol = pickVolumeMontage(tpl.vol, montage, { mesh: tpl.mesh });
    const { Y, nT } = toMatrix(fits.y);
    setStarts({ key, list: multiStart(vol, Y, nT, 2, 12, 5) });
  };

  const vol = useMemo(() => (tpl?.vol ? pickVolumeMontage(tpl.vol, montage, { mesh: tpl.mesh }) : null), [tpl, montage]);
  const current = fits && fits.key === key ? fits : null;
  const fit = current?.byK[k - 1];
  const dipoles = useMemo<GlassDipole[]>(() => (fit ? fit.pos.map((p, i) => ({ pos: p, dir: momentDir(fit.moments[i], 1), color: COLORS[i] })) : []), [fit]);
  const truth = useMemo(() => (tpl && sources ? sources.map((v) => ({ pos: vpos(tpl.mesh, v) })) : []), [tpl, sources]);
  const top = current ? Math.max(...current.scan) : 1;
  const errs = useMemo(() => {
    if (!fit || !tpl || !sources) return null;
    // each true source: distance to the nearest fitted dipole
    return sources.map((v) => Math.min(...fit.pos.map((p) => dist(p, vpos(tpl.mesh, v)))));
  }, [fit, tpl, sources]);
  const startList = starts && starts.key === key ? starts.list : null;
  const distinct = useMemo(() => {
    if (!startList) return null;
    const out: { fit: DipoleFit; n: number }[] = [];
    for (const f of startList) {
      const same = out.find((o) => {
        const a = o.fit.pos;
        const b = f.pos;
        const d1 = Math.max(dist(a[0], b[0]), dist(a[1], b[1]));
        const d2 = Math.max(dist(a[0], b[1]), dist(a[1], b[0]));
        return Math.min(d1, d2) < 0.003;
      });
      if (same) same.n++;
      else out.push({ fit: f, n: 1 });
    }
    return out.sort((a, b) => b.fit.gof - a.fit.gof);
  }, [startList]);

  if (error) return <p className="demo-note">Could not load the template: {error}</p>;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Sources"
          options={[
            { value: 'auditory', label: 'Left + right auditory cortex' },
            { value: 'nearby', label: 'Two in one hemisphere' },
          ]}
          value={config}
          onChange={setConfig}
        />
        <Segmented
          label="Electrodes"
          options={[
            { value: 'erpcore' as MontageName, label: '30 (ERP CORE)' },
            { value: '64' as MontageName, label: '64' },
            { value: 'all' as MontageName, label: '86' },
          ]}
          value={montage}
          onChange={setMontage}
        />
      </div>
      <div className="demo-controls">
        <Segmented
          label="Dipoles fitted"
          options={[
            { value: '1', label: '1' },
            { value: '2', label: '2' },
            { value: '3', label: '3' },
          ]}
          value={String(k) as '1' | '2' | '3'}
          onChange={(v) => setK(Number(v) as 1 | 2 | 3)}
        />
        <Slider
          label="SNR (amplitude)"
          value={Number.isFinite(snr) ? snr : 41}
          min={2}
          max={41}
          step={1}
          format={(v) => (v > 40 ? '∞ (no noise)' : String(v))}
          onChange={(v) => setSnr(v > 40 ? Infinity : v)}
        />
      </div>
      <div>
          <div className="demo-panel-title">
            {k === 1 ? 'One dipole, and the GOF of a single dipole at each position' : `${k} dipoles fitted together`}
          </div>
          <GlassBrain
            mesh={tpl?.mesh ?? null}
            vol={vol}
            values={k === 1 ? current?.scan : null}
            range={[Math.max(0, top - 0.1), top]}
            valueLabel="GOF of one dipole"
            formatValue={(v) => pct(v)}
            dipoles={dipoles}
            truth={truth}
          />
      </div>
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">Scalp map (µV)</div>
          {tpl && current && <ScalpMap mesh={tpl.mesh} channels={tpl.mesh.montages[montage]} values={current.y} unit="µV" />}
        </div>
        <div>
        {!current && <p className="demo-note">Fitting…</p>}
        {current && fit && errs && (
          <div className="demo-readout">
            <span>
              GOF with 1, 2, 3 dipoles: <b>{current.byK.map((f) => pct(f.gof)).join(', ')}</b>
              {Number.isFinite(snr) && <> (noise ceiling {pct(current.ceiling)})</>}
            </span>
            <span>
              {k} dipole{k > 1 ? 's' : ''}: distance from each true source to the nearest dipole <b>{errs.map((e) => mm(e) + ' mm').join(' and ')}</b>
            </span>
            {k === 1 && (
              <span>
                The single dipole sits at <b>{fit.pos[0].map((v) => mm(v)).join(', ')} mm</b> (x, y, z): {nearestLabel(tpl!.mesh, fit.pos[0])}
              </span>
            )}
          </div>
        )}
        </div>
      </div>
      {current && (
        <div className="demo-controls" style={{ marginTop: '0.4rem' }}>
          <button type="button" className="demo-button" onClick={runStarts}>
            Fit two dipoles from 12 random starts
          </button>
        </div>
      )}
      {distinct && (
        <table className="demo-table">
          <thead>
            <tr>
              <th>Solution</th>
              <th>Starts that ended here</th>
              <th>GOF</th>
              <th>Dipole positions (mm, x y z)</th>
            </tr>
          </thead>
          <tbody>
            {distinct.map((d, i) => (
              <tr key={i}>
                <td>{i === 0 ? 'Best' : `Local minimum ${i}`}</td>
                <td>{d.n}</td>
                <td>{pct(d.fit.gof)}</td>
                <td style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem' }}>{d.fit.pos.map((p) => p.map((v) => mm(v)).join(' ')).join(' / ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {tpl && sources && (
        <CodeBlock
          code={twoFitCode({ montage: tpl.mesh.montages[montage], vertices: sources, fsVertno: tpl.mesh.meta.fs_vertno, nLh: tpl.mesh.nLh, snr, nDipoles: k })}
          title="MNE-Python: the same simulation, one dipole with fit_dipole, several on a grid"
          note="The browser refines grid solutions with a simplex on an interpolated leadfield; the grid-only answer in this code is within one grid step (10 mm) of it. Noise differs between the two (different random generators)."
        />
      )}
    </div>
  );
}
