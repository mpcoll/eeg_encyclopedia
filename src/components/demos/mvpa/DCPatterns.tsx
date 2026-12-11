/**
 * Weights are not patterns (Haufe et al., 2014), on real data: at one time point, the ERP
 * difference (faces − cars), the weights of a decoder fitted on all trials, and the activation
 * pattern A = Σx·w / (wᵀΣx·w). Also the group means over all 37 participants.
 */
import { useEffect, useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadMap, { gridPoints } from '../foundations/HeadMap';
import { interpolate, splineMatrix } from '../erp/ecTopo';
import { unitOf } from '../preproc/rfSim';
import { featuresAtTime, haufePattern, type LinearModel } from '../../../lib/dsp/decoding';
import { loadDecodingGroup, loadN170Live, type DecodingGroup, type N170Live } from '../../../lib/data/mvDecoding';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { WrapSeg } from './mvShared';
import { makeClf } from './DCLive';
import { patternsCode, type ClfKey } from './code/decoding';

const GRID = gridPoints();

function maskedSpline(u: Vec3[]) {
  const maxAng = Math.max(...u.map((e) => Math.acos(e[2] / Math.hypot(e[0], e[1], e[2]))));
  const lim = Math.cos(Math.min(Math.PI, maxAng + (10 * Math.PI) / 180));
  return splineMatrix(u, GRID.map((g) => (g && g[2] >= lim ? g : null)));
}

const absMax = (v: ArrayLike<number>) => Math.max(...Array.from(v, Math.abs)) || 1;

export default function DCPatterns() {
  const [live, setLive] = useState<N170Live | null>(null);
  const [group, setGroup] = useState<DecodingGroup | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    Promise.all([loadN170Live(), loadDecodingGroup()]).then(([l, g]) => {
      setLive(l);
      setGroup(g);
    }, (e) => setError(String(e)));
  }, []);
  const [who, setWho] = useState('0');
  const [clfKey, setClf] = useState<ClfKey>('lda');
  const [ti, setTi] = useState(12); // ≈ 141 ms, the group decoding peak

  const channels = live?.channels ?? [];
  const S = useMemo(() => (channels.length ? maskedSpline(channels.map((c) => unitOf(c))) : null), [channels]);
  const electrodes = useMemo(
    () => channels.map((name) => ({ u: unitOf(name), name, highlight: name === 'PO8' || name === 'P8' })),
    [channels],
  );

  const maps = useMemo(() => {
    if (!live || !group) return null;
    const nChan = live.channels.length;
    if (who === 'group') {
      const g = group.N170;
      const w = g.weights!.slice(ti * nChan, (ti + 1) * nChan);
      const a = g.patterns!.slice(ti * nChan, (ti + 1) * nChan);
      return { erp: null, w: Float64Array.from(w), a: Float64Array.from(a) };
    }
    const s = live.subjects[Number(who)];
    const X = featuresAtTime(s.ep, ti);
    const m: LinearModel = makeClf(clfKey)(X, s.y);
    const wn = Math.hypot(...m.coef);
    const w = Float64Array.from(m.coef, (v) => v / wn);
    const a = haufePattern(X, m.coef);
    // mean(faces) − mean(cars)
    const m1 = new Float64Array(nChan);
    const m0 = new Float64Array(nChan);
    let n1 = 0;
    X.forEach((x, i) => {
      if (s.y[i]) n1++;
      for (let c = 0; c < nChan; c++) (s.y[i] ? m1 : m0)[c] += x[c];
    });
    const n0 = X.length - n1;
    const erp = Float64Array.from(m1, (v, c) => v / n1 - m0[c] / n0);
    return { erp, w, a };
  }, [live, group, who, clfKey, ti]);

  const controls = (
    <div className="demo-controls">
      <WrapSeg
        label="Data"
        options={[
          ...(live?.subjects ?? [{ subject: 36 }, { subject: 39 }]).map((s, i) => ({ value: String(i), label: `Participant ${s.subject}` })),
          { value: 'group', label: 'Mean of 37' },
        ]}
        value={who}
        onChange={setWho}
      />
      {who !== 'group' && (
        <WrapSeg<ClfKey>
          label="Decoder"
          options={[
            { value: 'lda', label: 'Shrinkage LDA' },
            { value: 'lda0', label: 'LDA, no shrinkage' },
            { value: 'logreg', label: 'Logistic' },
          ]}
          value={clfKey}
          onChange={setClf}
        />
      )}
      <Slider label={`Time: ${live ? Math.round(live.timesMs[ti]) : 141} ms`} value={ti} min={0} max={(live?.timesMs.length ?? 36) - 1} step={1} onChange={setTi} />
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!live || !maps || !S)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading…</p>
      </div>
    );
  const iPO8 = live.channels.indexOf('PO8');
  const wRank = [...maps.w].map((v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]);
  const topW = wRank.slice(0, 3).map(([, i]) => live.channels[i]);
  const aMax = absMax(maps.a);
  return (
    <div>
      {controls}
      <div className="demo-row">
        {maps.erp && <HeadMap values={interpolate(S, maps.erp)} vmax={absMax(maps.erp)} unit="µV" electrodes={electrodes} title="ERP difference, faces − cars" />}
        <HeadMap values={interpolate(S, maps.w)} vmax={absMax(maps.w)} unit="a.u." electrodes={electrodes} title={who === 'group' ? 'Decoder weights (mean)' : 'Decoder weights'} />
        <HeadMap values={interpolate(S, maps.a)} vmax={aMax} unit="µV" electrodes={electrodes} title={who === 'group' ? 'Activation pattern (mean)' : 'Activation pattern'} />
      </div>
      <p className="demo-readout">
        At {Math.round(live.timesMs[ti])} ms the largest weights are at {topW.join(', ')}; the pattern at PO8 is {fmt(maps.a[iPO8], 2)} µV
        {maps.erp ? ` (ERP difference ${fmt(maps.erp[iPO8], 2)} µV)` : ''}. The weights combine channels to cancel what the classes share, so
        they can be large where there is little effect, with mixed signs; the pattern is where the decoded signal is in the data, and for two
        classes it is the ERP difference scaled (exactly, for LDA without shrinkage).{' '}
        <span className="demo-note">Colour scales are each map’s own maximum. Weights are on the µV data, unit norm.</span>
      </p>
      <CodeBlock title="MNE-Python: weights, pattern and ERP difference at one time point" code={patternsCode({ subject: live.subjects[who === 'group' ? 0 : Number(who)].subject, timeMs: live.timesMs[ti], clf: clfKey })} />
    </div>
  );
}
