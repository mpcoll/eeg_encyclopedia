/**
 * Real data: PREP-style bad-channel detection on 150 s of raw ERP CORE recording (participant 31,
 * whose F3 and C4 the authors interpolated, or the typical participant 13). Per-channel metrics with
 * adjustable thresholds, the flagged channels on a head map, and the traces.
 */
import { useEffect, useState } from 'react';
import { useWorkerCall } from '../../../lib/worker/useWorker';
import { Checkbox, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import StackedTraces from './bcStackedTraces';
import HeadDots from './bcHeadDots';
import MetricBars from './bcMetricBars';
import { CORR_FRACTION, PRED_FRACTION, flagsOf, type RefMode, type Thresholds } from './bcReal';
import type { BcRequest, DetMetrics, DetTraces, Who } from './bcCompute';
import { bcDetectorCode } from './code/badChannels';

const WHO_SUBJECT: Record<Who, number> = { badchan: 31, typical: 13 };
const REF_LABEL: Record<RefMode, string> = { p9p10: 'mean of P9 and P10', average: 'average of the 30 channels', none: 'as recorded (CMS/DRL)' };
const WIN = 2; // s of traces shown
const mneName = (n: string) => n.replace('FP', 'Fp');

export default function BCDetector() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [who, setWho] = useState<Who>('badchan');
  const [ref, setRef] = useState<RefMode>('p9p10');
  const [devThr, setDevThr] = useState(5);
  const [hfThr, setHfThr] = useState(5);
  const [corrThr, setCorrThr] = useState(0.4);
  const [usePred, setUsePred] = useState(false);
  const [t0, setT0] = useState(100);
  const [error, setError] = useState<string | null>(null);
  // Filtering 150 s of 30 channels and the metrics take seconds on a phone: they run in a Web Worker
  // (bcCompute.ts), which keeps the data and intermediate results. While new settings are computed,
  // the previous results stay (dimmed).
  const call = useWorkerCall<BcRequest, unknown>(() => new Worker(new URL('./bc.worker.ts', import.meta.url), { type: 'module' }), 'bc');
  const mKey = `${who}/${ref}/${corrThr}`;
  const [met, setMet] = useState<{ key: string; who: Who; ref: RefMode; v: DetMetrics } | null>(null);
  useEffect(() => {
    if (!ready) return;
    let alive = true;
    call({ kind: 'det-metrics', who, ref, corrThr }).then(
      (v) => alive && setMet({ key: mKey, who, ref, v: v as DetMetrics }),
      (e) => alive && setError(String(e?.message ?? e)),
    );
    return () => {
      alive = false;
    };
  }, [ready, mKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const metrics = met?.v.metrics ?? null;
  const thresholds: Thresholds = { deviation: devThr, hf: hfThr, corr: corrThr, pred: 0.75 };
  // Predictability excludes, as predictors, the channels already flagged by the other criteria (as pyprep).
  const otherFlags = metrics ? flagsOf({ ...metrics, predFrac: null }, thresholds).any : null;
  const otherKey = otherFlags ? otherFlags.map((b) => (b ? 1 : 0)).join('') : '';
  const pKey = `${met?.key}/${otherKey}`;
  const [pred, setPred] = useState<{ key: string; v: number[] } | null>(null);
  useEffect(() => {
    if (!usePred || !met || !otherFlags) return;
    let alive = true;
    call({ kind: 'det-pred', who: met.who, ref: met.ref, exclude: otherFlags }).then((v) => alive && setPred({ key: pKey, v: v as number[] }));
    return () => {
      alive = false;
    };
  }, [usePred, pKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const predFrac = usePred && pred?.key === pKey ? pred.v : null;

  const fs = met?.v.fs ?? 256;
  const i0 = Math.round(t0 * fs);
  const i1 = i0 + Math.round(WIN * fs);
  const tKey = `${met?.who}/${met?.ref}/${i0}`;
  const [traces, setTraces] = useState<{ key: string; v: DetTraces } | null>(null);
  useEffect(() => {
    if (!met) return;
    let alive = true;
    call({ kind: 'det-traces', who: met.who, ref: met.ref, i0, i1 }).then((v) => alive && setTraces({ key: tKey, v: v as DetTraces }));
    return () => {
      alive = false;
    };
  }, [tKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const busy = (!!met && met.key !== mKey) || (usePred && !predFrac) || (!!traces && traces.key !== tKey);

  const controls = (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Recording"
          options={[
            { value: 'badchan', label: 'Participant 31' },
            { value: 'typical', label: 'Participant 13' },
          ]}
          value={who}
          onChange={setWho}
        />
        <Segmented
          label="Reference"
          options={[
            { value: 'p9p10', label: 'P9/P10' },
            { value: 'average', label: 'Average' },
            { value: 'none', label: 'As recorded' },
          ]}
          value={ref}
          onChange={setRef}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Deviation |z| above" value={devThr} min={2} max={10} step={0.5} format={(v) => v.toFixed(1)} onChange={setDevThr} />
        <Slider label="HF noise z above" value={hfThr} min={2} max={20} step={0.5} format={(v) => v.toFixed(1)} onChange={setHfThr} />
        <Slider label="Correlation below" value={corrThr} min={0.1} max={0.9} step={0.05} format={(v) => v.toFixed(2)} onChange={setCorrThr} />
      </div>
      <Checkbox label="Predictability from the other channels (RANSAC-like)" checked={usePred} onChange={setUsePred} />
    </div>
  );
  const code = (
    <CodeBlock
      code={bcDetectorCode({ subject: WHO_SUBJECT[who], ref, deviation: devThr, hf: hfThr, corr: corrThr, ransac: usePred })}
      note="Uses pyprep (pip install pyprep), whose RANSAC predicts each channel from random subsets of the others; the demo predicts it from all the others instead, so its fractions differ."
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!met || !metrics || !traces)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading 150 s of raw data and computing the metrics…</p>
        {code}
      </div>
    );

  const s = met.v;
  const m = { ...metrics, predFrac };
  const f = flagsOf(m, thresholds);
  const authors = met.v.authors.map(mneName);
  const flagged = s.names.filter((_, i) => f.any[i]);
  const why = (i: number) =>
    [f.deviation[i] && 'deviation', f.hf[i] && 'HF noise', f.corr[i] && 'correlation', f.pred[i] && 'predictability'].filter(Boolean).join(', ');

  const times = traces.v.times;

  return (
    <div>
      {controls}
      <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
        <div className="demo-pair">
          <MetricBars names={s.names} values={m.devZ} flagged={f.deviation} thresholds={[devThr, -devThr]} yDomain={[-8, 8]} title="Deviation: robust z of amplitude" width={360} />
          <MetricBars names={s.names} values={m.hfZ} flagged={f.hf} thresholds={[hfThr]} yDomain={[-5, 30]} title="HF noise: robust z of HF/LF ratio" width={360} />
          <MetricBars
            names={s.names}
            values={m.corrFrac.map((v) => 100 * v)}
            flagged={f.corr}
            thresholds={[100 * CORR_FRACTION]}
            yDomain={[0, 40]}
            title={`Correlation: % of 1 s windows, max |r| < ${corrThr.toFixed(2)}`}
            yLabel="%"
            width={360}
          />
          {predFrac ? (
            <MetricBars
              names={s.names}
              values={predFrac.map((v) => 100 * v)}
              flagged={f.pred}
              thresholds={[100 * PRED_FRACTION]}
              yDomain={[0, 100]}
              title="Predictability: % of 5 s windows, r < 0.75"
              yLabel="%"
              width={360}
            />
          ) : (
            <p className="demo-note">Predictability not computed.</p>
          )}
        </div>
        <div className="demo-pair" style={{ alignItems: 'center' }}>
          <div>
            <HeadDots
              title="Flagged channels"
              dots={s.names.map((n, i) => ({
                name: n,
                u: s.u[i],
                fill: f.any[i] ? 'var(--c-pitfall)' : 'var(--bg-elev)',
                emphasis: f.any[i],
                ring: authors.includes(n) ? 'var(--c-decide)' : undefined,
              }))}
            />
            <div className="demo-legend">
              <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>flagged here</span>
              <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>ring: interpolated by the authors</span>
            </div>
          </div>
          <p className="demo-readout"><span>
            Flagged ({REF_LABEL[met.ref]}):{' '}
            {flagged.length ? (
              flagged.map((n, k) => (
                <span key={n}>
                  <b>{n}</b> ({why(s.names.indexOf(n))}){k < flagged.length - 1 ? '; ' : ''}
                </span>
              ))
            ) : (
              <b>none</b>
            )}
            . Interpolated by the ERP CORE authors: <b>{authors.length ? authors.join(', ') : 'none'}</b>.
            Dashed lines: thresholds (correlation: flag above 1% of windows; predictability: above 40%).
          </span></p>
        </div>
        <Slider label="Traces from (s)" value={t0} min={0} max={148} step={1} format={(v) => `${v} s`} onChange={setT0} />
        <StackedTraces
          times={times}
          traces={s.names.map((n, c) => ({
            name: n,
            y: traces.v.H[c],
            color: f.any[c] ? 'var(--c-pitfall)' : undefined,
            highlight: f.any[c],
          }))}
          spacing={50}
          rowHeight={13}
          xLabel="Time in the excerpt (s)"
          title={`Participant ${WHO_SUBJECT[met.who]}, 1 Hz high-pass, reference: ${REF_LABEL[met.ref]}`}
        />
      </div>
      {code}
    </div>
  );
}
