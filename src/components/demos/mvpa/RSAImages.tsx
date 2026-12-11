/**
 * Real data, in the spirit of Cichy et al. (2014): image-by-image (160 × 160) crossnobis RDMs of the
 * ERP CORE N170 task, computed offline for 37 participants. Shows the group RDM in four time windows,
 * the time course of exemplar and category information, and the fit of four category models with
 * their noise ceiling.
 */
import { useEffect, useMemo, useState } from 'react';
import { fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg, Legend } from '../glm/glmShared';
import { loadRsaImages, type RsaImages } from '../../../lib/data/rsaN170';
import { groupStats } from '../../../lib/dsp/rsa';
import { BandPlot, RdmMatrix } from './rsaPlots';
import { rsaImagesCode } from './code/rsa';

const MODEL_COLORS = ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)', 'var(--c-math)'];

function percentile(v: ArrayLike<number>, q: number): number {
  const s = Float64Array.from(v).filter(Number.isFinite).sort();
  return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
}

export default function RSAImages() {
  const [data, setData] = useState<RsaImages | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadRsaImages().then(setData, (e) => setError(String(e)));
  }, []);
  const [win, setWin] = useState('2');

  const view = useMemo(() => {
    if (!data) return null;
    const S = data.exemplar.length;
    const T = data.times.length;
    const series = (rows: Float32Array[]) => {
      const st = Array.from({ length: T }, (_, t) => groupStats(Float64Array.from({ length: S }, (_, s) => rows[s][t])));
      return { y: st.map((s) => s.mean), err: st.map((s) => s.sem) };
    };
    const models = data.meta.models.map((_, m) => {
      const st = Array.from({ length: T }, (_, t) => groupStats(Float64Array.from({ length: S }, (_, s) => data.modelTau[s][t][m])));
      let k = 0;
      st.forEach((s, t) => {
        if (s.mean > st[k].mean) k = t;
      });
      return { y: st.map((s) => s.mean), err: st.map((s) => s.sem), peak: { time: data.times[k], mean: st[k].mean, t: st[k].t, ceil: data.ceiling[k] } };
    });
    const ex = series(data.exemplar);
    const cat = series(data.category);
    let kc = 0;
    cat.y.forEach((v, t) => {
      if (v > cat.y[kc]) kc = t;
    });
    let ke = 0;
    ex.y.forEach((v, t) => {
      if (v > ex.y[ke]) ke = t;
    });
    return { ex, cat, models, catPeak: { time: data.times[kc], v: cat.y[kc], sem: cat.err[kc] }, exPeak: { time: data.times[ke], v: ex.y[ke], sem: ex.err[ke] } };
  }, [data]);

  const matrix = useMemo(() => {
    if (!data) return null;
    const v = data.groupRdm[Number(win)];
    return { v, lo: percentile(v, 0.02), hi: percentile(v, 0.98) };
  }, [data, win]);

  const controls = data ? (
    <div className="demo-controls">
      <WrapSeg<string>
        label="Time window of the group RDM"
        options={data.meta.windows_ms.map(([a, b], i) => ({ value: String(i), label: `${a} to ${b} ms` }))}
        value={win}
        onChange={setWin}
      />
    </div>
  ) : null;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !view || !matrix) return <p className="demo-readout">Loading the image-level RDMs…</p>;
  const x = data.times.map((t) => Math.round(t * 10000) / 10);
  const nImg = data.meta.n_images;
  const minImg = Math.min(...nImg);
  const maxImg = Math.max(...nImg);
  const [w0, w1] = data.meta.windows_ms[Number(win)];
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">
            160 × 160 crossnobis RDM, {w0} to {w1} ms, mean of {nImg.length} participants
          </div>
          <RdmMatrix
            n={160}
            values={matrix.v}
            groups={[
              { label: 'F', size: 40 },
              { label: 'C', size: 40 },
              { label: 'SF', size: 40 },
              { label: 'SC', size: 40 },
            ]}
            vmin={matrix.lo}
            vmax={matrix.hi}
            colorbarLabel="crossnobis (2nd–98th percentile)"
            size={260}
          />
        </div>
        <div>
          <div className="demo-panel-title">Exemplar and category information (mean ± standard error)</div>
          <BandPlot
            x={x}
            height={300}
            width={460}
            xLabel="Time from image onset (ms)"
            yLabel="crossnobis distance"
            spans={[{ x0: w0, x1: w1 }]}
            series={[
              { y: view.cat.y, err: view.cat.err, color: 'var(--c-pitfall)' },
              { y: view.ex.y, err: view.ex.err, color: 'var(--accent)' },
            ]}
          />
          <Legend
            items={[
              { label: 'category: between-category minus within-category distance', color: 'var(--c-pitfall)' },
              { label: 'exemplar: distance between two images of the same category', color: 'var(--accent)' },
            ]}
          />
        </div>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Fit of four category models to each participant’s 160 × 160 RDM (Kendall τa, mean ± standard error); grey band: noise ceiling
      </div>
      <BandPlot
        x={x}
        height={260}
        xLabel="Time from image onset (ms)"
        yLabel="Kendall τa"
        bands={[{ lo: data.ceiling.map((c) => c[0]), hi: data.ceiling.map((c) => c[1]), color: 'var(--text-muted)', opacity: 0.3 }]}
        series={view.models.map((m, i) => ({ y: m.y, err: m.err, color: MODEL_COLORS[i] }))}
      />
      <Legend items={[...data.meta.models.map((m, i) => ({ label: m, color: MODEL_COLORS[i] })), { label: 'noise ceiling', color: 'var(--text-muted)' }]} />
      <div className="demo-readout">
        <span>
          category information peaks at <b>{Math.round(view.catPeak.time * 1000)}</b> ms (<b>{fmt(view.catPeak.v, 3)}</b> ± {fmt(view.catPeak.sem, 2)}); exemplar
          information peaks at <b>{fmt(view.exPeak.v, 2)}</b> ± {fmt(view.exPeak.sem, 2)}
        </span>
        {view.models.map((m, i) => (
          <span key={i}>
            {data.meta.models[i]}: peak τa <b>{fmt(m.peak.mean, 3)}</b> at <b>{Math.round(m.peak.time * 1000)}</b> ms; ceiling there <b>{fmt(m.peak.ceil[0], 3)}</b>–
            <b>{fmt(m.peak.ceil[1], 3)}</b>
          </span>
        ))}
      </div>
      <p className="demo-note">
        Real data: ERP CORE N170 task, computed offline with numpy from the same epochs as the demos above (the pipeline is in the code panel). Each
        of the 160 images was shown twice; the crossnobis distance between two images multiplies their difference at the first showing by their
        difference at the second, after whitening with the participant’s noise covariance. Only images with both showings artifact-free enter (
        {minImg} to {maxImg} of 160 per participant); cells missing for some participants are averaged over the others. Category models: 1 for pairs of
        images the model puts in different groups, 0 otherwise. The noise ceiling uses the same rule as the demo above.
      </p>
      <CodeBlock title="MNE-Python + numpy: image-level crossnobis RDMs for one participant" code={rsaImagesCode()} />
    </div>
  );
}
