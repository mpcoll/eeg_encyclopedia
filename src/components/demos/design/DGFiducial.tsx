/**
 * Which ear point? The preauricular points are digitized d mm away from where they were marked on
 * the MRI; the coregistration then moves every (exactly measured) electrode.
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg } from './designPlots';
import { TopView, SideView, type Mark } from './digPlots';
import { loadDigHead, type LoadedHead } from '../../../lib/data/digHead';
import { applyT, type V3 } from '../../../lib/dsp/digitization';
import { fiducialSim, type EarDir, type FitMode } from '../../../lib/dsp/digSim';
import { fiducialCode } from './code/digitization';

const GAIN = 2; // arrows drawn 2× longer than the error

export default function DGFiducial() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [head, setHead] = useState<LoadedHead | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (ready) loadDigHead().then(setHead, (e) => setError(String(e?.message ?? e)));
  }, [ready]);

  const [d, setD] = useState(10);
  const [dir, setDir] = useState<EarDir>('down');
  const [ears, setEars] = useState<'both' | 'left'>('both');
  const [fit, setFit] = useState<FitMode>('fid');
  const [face, setFace] = useState(false);
  const params = { d, dir, ears, fit, face, hspNoise: 1, seed: 1 };

  const res = useMemo(() => (head ? fiducialSim(head, head.grid, params) : null), [head, d, dir, ears, fit, face]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Ear points digitized away from the MRI marks" value={d} min={0} max={20} step={1} unit=" mm" onChange={setD} />
      <WrapSeg<EarDir>
        label="Direction"
        options={[
          { value: 'down', label: 'Below (e.g. ear canal vs. top of the tragus)' },
          { value: 'back', label: 'Behind (e.g. tragus vs. in front of it)' },
        ]}
        value={dir}
        onChange={setDir}
      />
      <WrapSeg<'both' | 'left'>
        label="Which ears"
        options={[
          { value: 'both', label: 'Both' },
          { value: 'left', label: 'Left only' },
        ]}
        value={ears}
        onChange={setEars}
      />
      <WrapSeg<FitMode>
        label="Coregistration"
        options={[
          { value: 'fid', label: 'Fiducials only' },
          { value: 'icp', label: 'Fiducials + head-shape points (ICP)' },
          { value: 'icpNoFid', label: 'Head-shape points only (ICP)' },
        ]}
        value={fit}
        onChange={setFit}
      />
      {fit !== 'fid' && <Checkbox label="Add 40 head-shape points on the face (forehead, nose, cheeks)" checked={face} onChange={setFace} />}
    </div>
  );

  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!head || !res) return <div>{controls}<p className="demo-readout">Loading the template head…</p></div>;

  const exaggerate = (p: V3): V3 => {
    const q = applyT(res.T, p);
    return [p[0] + GAIN * (q[0] - p[0]), p[1] + GAIN * (q[1] - p[1]), p[2] + GAIN * (q[2] - p[2])];
  };
  const maxE = Math.max(res.max, 1e-9);
  const elMarks = (keep: (p: V3) => boolean): Mark[] =>
    head.pos
      .map((p, i) => ({ p, i }))
      .filter(({ p }) => keep(p))
      .map(({ p, i }) => ({
        p,
        q: exaggerate(p),
        r: 2.4,
        color: res.errors[i] > 0.5 * maxE && res.max > 2 ? 'var(--c-pitfall)' : 'var(--accent)',
        label: i === res.worst && res.max > 1 ? head.names[i] : undefined,
      }));
  const f = head.fiducials;
  const fidMarks = (side: boolean): Mark[] => {
    const list: Mark[] = [];
    (['lpa', 'nasion', 'rpa'] as const).forEach((k) => {
      if (side && k === 'rpa') return;
      list.push({ p: f[k], hollow: true, r: 5, color: 'var(--text)' });
      const dg = res.digFid[k];
      if (Math.hypot(dg[0] - f[k][0], dg[1] - f[k][1], dg[2] - f[k][2]) > 0.01) list.push({ p: dg, cross: true, r: 4, color: 'var(--c-decide)' });
    });
    return list;
  };
  const hspMarks: Mark[] = fit === 'fid' ? [] : res.hsp.map((p) => ({ p, r: 1.6, color: 'var(--c-math)' }));

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">From above</div>
          <TopView head={head} marks={[...hspMarks, ...elMarks(() => true), ...fidMarks(false)]} ariaLabel="Top view of the electrodes and how coregistration moves them" />
        </div>
        <div>
          <div className="demo-panel-title">From the left (left half of the head)</div>
          <SideView
            head={head}
            marks={[...hspMarks.filter((m) => m.p[0] <= 0), ...elMarks((p) => p[0] <= 5), ...fidMarks(true)]}
            ariaLabel="Left view of the electrodes and how coregistration moves them"
          />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>electrode; arrow = where coregistration puts it (drawn 2× longer)</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>moved by more than half the maximum</span>
        <span style={{ ['--sw' as string]: 'var(--text)' }}>fiducials as marked on the MRI (circles)</span>
        <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>ear points as digitized (crosses)</span>
        {fit !== 'fid' && <span style={{ ['--sw' as string]: 'var(--c-math)' }}>head-shape points</span>}
      </div>
      <p className="demo-readout">
        <span>
          rotation <b>{res.angle.toFixed(1)}°</b>
        </span>
        <span>
          translation <b>{res.shift.toFixed(1)} mm</b>
        </span>
        <span>
          electrode error: mean <b>{res.mean.toFixed(1)} mm</b>, max <b>{res.max.toFixed(1)} mm</b>
          {res.max > 0.05 && Math.max(...res.errors) - Math.min(...res.errors) > 0.05 ? ` (${head.names[res.worst]})` : ''}
        </span>
      </p>
      <p className="demo-note">
        Model: the 86 template electrodes on the fsaverage scalp are measured exactly, and the MRI’s fiducials are the template’s, so the right
        coregistration is no transform at all and every millimetre an electrode moves is error. Only the ear points differ: they are digitized{' '}
        {d} mm {dir === 'down' ? 'below' : 'behind'} the points marked on the MRI. ‘Fiducials only’ is MNE’s fit_fiducials (weights LPA 1,
        nasion 10, RPA 1); ICP repeats the fit 20 times, pairing each head-shape point (40 spread over the scalp, optionally 40 more on the face, all
        with 1 mm of random error) with the nearest scalp point. Real head-shape points are noisier (hair, cap) than these.
      </p>
      <CodeBlock title="Repeat this simulation with mne.transforms.fit_matched_points" code={fiducialCode(params)} />
    </div>
  );
}
