/**
 * Real data: comparing the N170 category RDMs with three model RDMs over time, with a choice of
 * distance and of comparison statistic, and the noise ceiling.
 */
import { useEffect, useMemo, useState } from 'react';
import { fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg, Legend } from '../glm/glmShared';
import { loadRsaN170, type RsaN170 } from '../../../lib/data/rsaN170';
import { groupStats, type Distance, type RdmCompare } from '../../../lib/dsp/rsa';
import { CAT_SHORT, MODELS, allRdms, ceilings, modelFits, windowMean } from './rsaReal';
import { BandPlot, RdmMatrix } from './rsaPlots';
import { DIST_OPTIONS } from './RSABuild';
import { rsaModelsCode } from './code/rsa';

const MODEL_COLORS = ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)'];
const METHOD_OPTIONS: { value: RdmCompare; label: string }[] = [
  { value: 'pearson', label: 'Pearson r' },
  { value: 'spearman', label: 'Spearman ρ' },
  { value: 'tau-a', label: 'Kendall τa' },
];
const METHOD_LABEL: Record<RdmCompare, string> = { pearson: 'Pearson r', spearman: 'Spearman ρ', 'tau-a': 'Kendall τa' };

export default function RSAModels() {
  const [data, setData] = useState<RsaN170 | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadRsaN170().then(setData, (e) => setError(String(e)));
  }, []);
  const [distance, setDistance] = useState<Distance>('crossnobis');
  const [method, setMethod] = useState<RdmCompare>('spearman');

  const rdms = useMemo(() => (data ? allRdms(data, distance) : null), [data, distance]);
  const view = useMemo(() => {
    if (!data || !rdms) return null;
    const fits = modelFits(rdms, method);
    const stats = fits.map((perT) => perT.map((v) => groupStats(v)));
    const ceil = ceilings(rdms, method);
    const peaks = stats.map((st) => {
      let k = 0;
      st.forEach((s, t) => {
        if (s.mean > st[k].mean) k = t;
      });
      return { time: data.times[k], mean: st[k].mean, tval: st[k].t, ceil: ceil[k] };
    });
    const base = stats.map((st) => windowMean(data.times, st.map((s) => s.mean), -0.1, 0));
    return { stats, ceil, peaks, base };
  }, [data, rdms, method]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg<Distance> label="Distance used for the data RDMs" options={DIST_OPTIONS} value={distance} onChange={setDistance} />
      <WrapSeg<RdmCompare> label="Comparison between the data RDM and each model" options={METHOD_OPTIONS} value={method} onChange={setMethod} />
    </div>
  );
  const code = <CodeBlock title="rsatoolbox: model comparison and noise ceiling for all 37 participants" code={rsaModelsCode(distance, method)} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!data || !view)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the ERP CORE N170 category averages…</p>
      </div>
    );
  const x = data.times.map((t) => Math.round(t * 10000) / 10);
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Model RDMs (1 = predicted to differ, 0 = predicted to be alike)
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem 1.2rem' }}>
        {MODELS.map((m, i) => (
          <div key={m.key} style={{ flex: '1 1 150px', maxWidth: 210 }}>
            <div className="demo-sub" style={{ color: MODEL_COLORS[i], fontWeight: 600 }}>
              {m.label}
            </div>
            <RdmMatrix n={4} values={m.rdm} labels={CAT_SHORT} vmin={0} vmax={1} digits={0} size={120} />
          </div>
        ))}
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Fit of each model ({METHOD_LABEL[method]}, mean ± standard error over {data.subjects.length} participants); grey: noise ceiling
      </div>
      <BandPlot
        x={x}
        height={280}
        xLabel="Time from image onset (ms)"
        yLabel={METHOD_LABEL[method]}
        bands={[{ lo: view.ceil.map((c) => c.lower), hi: view.ceil.map((c) => c.upper), color: 'var(--text-muted)', opacity: 0.35 }]}
        series={[
          { y: view.ceil.map((c) => c.lower), color: 'var(--text-muted)', width: 1.1 },
          { y: view.ceil.map((c) => c.upper), color: 'var(--text-muted)', width: 1.1, dashed: true },
          ...view.stats.map((st, i) => ({ y: st.map((s) => s.mean), err: st.map((s) => s.sem), color: MODEL_COLORS[i] })),
        ]}
      />
      <Legend items={[...MODELS.map((m, i) => ({ label: m.label, color: MODEL_COLORS[i] })), { label: 'noise ceiling: lower bound', color: 'var(--text-muted)' }, { label: 'upper bound', color: 'var(--text-muted)', dashed: true }]} />
      <div className="demo-readout">
        {MODELS.map((m, i) => {
          const p = view.peaks[i];
          return (
            <span key={m.key}>
              {m.label}: peak <b>{fmt(p.mean, 3)}</b> at <b>{Math.round(p.time * 1000)}</b> ms (t({data.subjects.length - 1}) = <b>{fmt(p.tval, 3)}</b>), baseline <b>{fmt(view.base[i], 2)}</b>; ceiling there <b>{fmt(p.ceil.lower, 3)}</b>–<b>{fmt(p.ceil.upper, 3)}</b>
            </span>
          );
        })}
      </div>
      <p className="demo-note">
        Real data: the RDMs of the demo above, compared with each model separately for every participant and time point. The noise ceiling follows
        rsatoolbox: the upper bound is the mean fit of each participant’s RDM to the group RDM (z-scored and averaged for Pearson, ranked and averaged
        otherwise), the lower bound the same with that participant left out. With only six pairs and models that predict ties, the coefficients
        are coarse: τa for a model with three 1s and three 0s cannot exceed 9/15 = 0.6, and the two ceiling bounds nearly coincide.
      </p>
      {code}
    </div>
  );
}
