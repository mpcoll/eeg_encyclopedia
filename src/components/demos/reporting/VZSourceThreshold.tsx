/**
 * The threshold of a source map decides how focal it looks. Real data: dSPM estimate of the
 * ERP CORE N170 effect on fsaverage; compared with the point-spread function of a single source
 * at the estimate's peak, which a thresholded map makes look just as tidy.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { afterPaint, loadModel, regionName, type Model } from '../source/resShared';
import { loadErpcoreAverages } from '../../../lib/data/erpcore';
import { erpInverseInputs } from '../../../lib/dsp/inverseCompare';
import { makeMinNorm, psf } from '../../../lib/dsp/inverse';
import { Checkbox, Slider } from '../ui';
import { VZControls, VZSeg } from './vzUi';
import CodeBlock from '../CodeBlock';
import { sourceThresholdCode } from './code/visualization';

type Shown = 'n170' | 'psf';

interface Maps {
  n170: Float64Array;
  psf: Float64Array;
  peak: number;
}

const norm = (e: Float64Array) => {
  let mx = 0;
  for (const v of e) mx = Math.max(mx, Math.abs(v));
  return e.map((v) => Math.abs(v) / (mx || 1));
};

export default function VZSourceThreshold() {
  const [model, setModel] = useState<Model | null>(null);
  const [maps, setMaps] = useState<Maps | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [shown, setShown] = useState<Shown>('n170');
  const [thr, setThr] = useState(80);
  const [inflated, setInflated] = useState(false);
  useEffect(() => {
    let cancel = () => {};
    loadErpcoreAverages('n170').then(
      async (avg) => {
        const m = await loadModel(avg.meta.channels);
        setModel(m);
        cancel = afterPaint(() => {
          const diff = avg.data[0].map((subj, s) => subj.map((x, c) => x.map((v, t) => v - avg.data[1][s][c][t])));
          const inp = erpInverseInputs(diff, avg.times, [110, 150], [-200, 0], [0, 500]);
          const inv = makeMinNorm(m.gain, inp.noiseCov, 'dSPM');
          const est = norm(inv.apply(inp.x));
          let peak = 0;
          for (let i = 1; i < est.length; i++) if (est[i] > est[peak]) peak = i;
          setMaps({ n170: est, psf: norm(psf(inv, m.gain, peak)), peak });
        });
      },
      (e: Error) => setError(e.message),
    );
    return () => cancel();
  }, []);

  const values = maps ? maps[shown] : null;
  const above = useMemo(() => (values ? values.reduce((s, v) => s + (v >= thr / 100 ? 1 : 0), 0) : 0), [values, thr]);
  const both = useMemo(() => {
    if (!maps) return null;
    const count = (e: Float64Array) => e.reduce((s, v) => s + (v >= thr / 100 ? 1 : 0), 0);
    return { n170: count(maps.n170), psf: count(maps.psf) };
  }, [maps, thr]);

  if (error) return <p className="demo-note">Could not load the data: {error}</p>;
  return (
    <div>
      <VZControls>
        <VZSeg label="Map" options={[{ value: 'n170', label: 'N170 effect (dSPM)' }, { value: 'psf', label: 'One point source' }]} value={shown} onChange={setShown} />
        <Slider label="Threshold" value={thr} min={0} max={95} step={5} unit="% of the maximum" onChange={setThr} />
        <Checkbox label="Inflated surface" checked={inflated} onChange={setInflated} />
      </VZControls>
      <BrainView
        mesh={model?.mesh ?? null}
        values={values}
        colormap="sequential"
        limits={[0, 1]}
        threshold={thr / 100}
        views={['lateral-right', 'ventral', 'lateral-left']}
        columns={3}
        surface={inflated ? 'inflated' : 'pial'}
        colorbar={{ label: '|estimate| / maximum' }}
        ariaLabel="Thresholded source estimate"
      />
      <div className="demo-readout">
        {maps && model && both ? (
          <span>
            Peak: {regionName(model.mesh, maps.peak)} · above {thr}% of the maximum: {above} of {model.mesh.nVertices} sources ({((100 * above) / model.mesh.nVertices).toFixed(1)}%) ·
            N170 map {both.n170}, single point source {both.psf}
          </span>
        ) : (
          <span>Loading the ERP CORE N170 and computing the estimate…</span>
        )}
      </div>
      <p className="demo-note">
        Real data: the ERP CORE N170 effect (faces − cars, grand average of 37 participants, 110–150 ms, 28 electrodes, average reference) localized with dSPM (λ² = 1/9,
        depth 0.8) on the fsaverage template with template electrode positions; noise covariance from the baseline of the participants’ difference waves. The point
        source is a single dipole at the peak of the estimate, normal to the cortex, passed through the same inverse operator: its map is the point-spread function,
        the blur that the method adds to one active place.
      </p>
      <CodeBlock code={sourceThresholdCode({ thr, inflated })} title="MNE-Python: plotting a thresholded estimate" />
    </div>
  );
}
