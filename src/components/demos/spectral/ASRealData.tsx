/**
 * Frontal alpha asymmetry, ln(right) − ln(left) alpha power, for the 20 participants of the
 * resting-state data, and how much it depends on analysis choices: eyes open vs eyes closed,
 * first vs second half of the recording, average vs Cz reference.
 */
import { useState } from 'react';
import { useWorkerResult } from '../../../lib/worker/useWorker';
import type { AsRealRequest, AsRealResult } from './asReal';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { asymmetryRealCode, type BandMode, type Cond, type Pair, type Ref } from './code/asymmetry';

export default function ASRealData() {
  const [pair, setPair] = useState<Pair>('F4F3');
  const [ref, setRef] = useState<Ref>('average');
  const [band, setBand] = useState<BandMode>('fixed');
  const [seg, setSeg] = useState(2);
  const [cond, setCond] = useState<Cond>('closed');
  // The spectra of 20 participants under several settings take seconds on a phone: computed in a Web
  // Worker (asReal.ts); the previous result stays (dimmed) while new settings are computed.
  const { result: res, busy, error } = useWorkerResult<AsRealRequest, AsRealResult>(
    () => new Worker(new URL('./asReal.worker.ts', import.meta.url), { type: 'module' }),
    { pair, ref, band, seg, cond },
  );

  const controls = (
    <div className="demo-controls">
      <Segmented<Pair> label="Electrode pair" value={pair} onChange={setPair} options={[{ value: 'F4F3', label: 'F4 − F3' }, { value: 'F8F7', label: 'F8 − F7' }]} />
      <Segmented<Ref> label="Reference" value={ref} onChange={setRef} options={[{ value: 'average', label: 'Average' }, { value: 'Cz', label: 'Cz' }]} />
      <Segmented<BandMode> label="Alpha band" value={band} onChange={setBand} options={[{ value: 'fixed', label: '8 to <13 Hz' }, { value: 'iaf', label: 'IAF ± 2 Hz' }]} />
      <Segmented<string> label="Welch segments" value={String(seg)} onChange={(v) => setSeg(Number(v))} options={[{ value: '1', label: '1 s' }, { value: '2', label: '2 s' }, { value: '4', label: '4 s' }]} />
      <Segmented<Cond> label="Recording (halves, references)" value={cond} onChange={setCond} options={[{ value: 'closed', label: 'Eyes closed' }, { value: 'open', label: 'Eyes open' }]} />
    </div>
  );
  const code = <CodeBlock code={asymmetryRealCode({ pair, ref, band, seg, cond })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res) return <div>{controls}<p className="demo-readout">Loading the data…</p></div>;

  const L = res.lim;
  const ident = { y: [-L, L], color: 'var(--text-muted)', dashed: true };
  const scatter = (title: string, xs: number[], ys: number[], xl: string, yl: string, color: string) => (
    <div>
      <div className="demo-panel-title">{title}</div>
      <LinePlot
        x={[-L, L]}
        width={300}
        height={290}
        xDomain={[-L, L]}
        yDomain={[-L, L]}
        xLabel={xl}
        yLabel={yl}
        series={[ident]}
        dots={xs.map((x, i) => ({ x, y: ys[i], color }))}
      />
    </div>
  );
  // labels of the result shown (while new settings are computed, the previous result stays)
  const [R, Lc] = res.q.pair === 'F4F3' ? ['F4', 'F3'] : ['F8', 'F7'];
  const condLabel = res.q.cond === 'closed' ? 'eyes closed' : 'eyes open';
  return (
    <div>
      {controls}
      <div style={{ opacity: busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={busy}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(185px, 1fr))', gap: '0.5rem 1rem' }}>
          {scatter('Open vs closed', res.open, res.closed, 'eyes open', 'eyes closed', 'var(--accent)')}
          {scatter('First vs second half', res.first, res.second, 'first 30 s', 'last 30 s', 'var(--c-pitfall)')}
          {scatter('Average vs Cz', res.avg, res.cz, 'average reference', 'Cz reference', 'var(--c-choose)')}
        </div>
        <div className="demo-readout">
          <span>score ln({R}) − ln({Lc}), {condLabel}: mean <b>{res.mean.toFixed(2)}</b>, SD across participants <b>{res.sd.toFixed(2)}</b></span>
          <span>eyes open vs closed: r = <b>{res.rStates.toFixed(2)}</b></span>
          <span>split-half r = <b>{res.rHalf.toFixed(2)}</b> (Spearman–Brown reliability of 60 s: <b>{res.sb.toFixed(2)}</b>)</span>
          <span>average vs Cz: r = <b>{res.rRef.toFixed(2)}</b>; sign differs for <b>{res.flips}</b> of {res.n} participants</span>
        </div>
      </div>
      {code}
    </div>
  );
}
