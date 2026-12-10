/**
 * Milliseconds vs seconds: two brief events, Δt apart, as EEG records them (each evokes the same
 * short response) and as the BOLD signal would, by convolving the neural events with a haemodynamic
 * response function (the double-gamma canonical HRF of SPM: Γ(6,1) − Γ(16,1)/6).
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';

const GAPS = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 4, 8];
const TR = 2;

/** A simulated evoked response: a negative peak at 100 ms and a positive one at 200 ms (µV). */
function erp(t: number): number {
  if (t < 0) return 0;
  return -4 * Math.exp(-(((t - 0.1) / 0.02) ** 2) / 2) + 3 * Math.exp(-(((t - 0.2) / 0.04) ** 2) / 2);
}

function gammaPdf(t: number, k: number): number {
  if (t <= 0) return 0;
  let lg = 0;
  for (let i = 2; i < k; i++) lg += Math.log(i);
  return Math.exp((k - 1) * Math.log(t) - t - lg);
}
/** SPM canonical HRF (unit peak). */
const hrfRaw = (t: number) => gammaPdf(t, 6) - gammaPdf(t, 16) / 6;
const HRF_PEAK = (() => {
  let m = 0;
  for (let t = 0; t < 30; t += 0.01) m = Math.max(m, hrfRaw(t));
  return m;
})();
const hrf = (t: number) => hrfRaw(t) / HRF_PEAK;

/** Local minima below −1 µV (the negative peaks) of a sampled signal. */
function troughs(t: number[], y: number[]): number[] {
  const out: number[] = [];
  for (let i = 1; i < y.length - 1; i++) if (y[i] < -1 && y[i] <= y[i - 1] && y[i] < y[i + 1]) out.push(t[i]);
  return out;
}

export default function WSTiming() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [gi, setGi] = useState(1);
  const gap = GAPS[gi];

  const res = useMemo(() => {
    if (!ready) return null;
    const tEnd = Math.max(0.8, gap + 0.6);
    const dt = 0.001;
    const tE = Array.from({ length: Math.round((tEnd + 0.1) / dt) + 1 }, (_, i) => -0.1 + i * dt);
    const two = tE.map((t) => erp(t) + erp(t - gap));
    const one = tE.map((t) => erp(t));
    const tr = troughs(tE, two);
    const tB = Array.from({ length: 401 }, (_, i) => i * 0.1);
    const boldTwo = tB.map((t) => hrf(t) + hrf(t - gap));
    const boldOne = tB.map((t) => 2 * hrf(t));
    let pk = 0;
    let diff = 0;
    boldTwo.forEach((v, i) => {
      if (v > boldTwo[pk]) pk = i;
      diff = Math.max(diff, Math.abs(v - boldOne[i]));
    });
    const samples = tB.map((t, i) => ({ x: t, y: boldTwo[i] })).filter((p) => Math.abs(p.x / TR - Math.round(p.x / TR)) < 1e-6);
    return { tE, two, one, tr, tB, boldTwo, boldOne, peakT: tB[pk], diff: diff / Math.max(...boldOne), samples };
  }, [ready, gap]);

  const gapTxt = (g: number) => (g < 1 ? `${Math.round(g * 1000)} ms` : `${g} s`);
  const controls = (
    <div className="demo-controls">
      <Slider label="Time between the two events" value={gi} min={0} max={GAPS.length - 1} step={1} format={(i) => gapTxt(GAPS[i])} onChange={setGi} />
    </div>
  );
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
      </div>
    );

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">EEG: the electrical response</div>
          <LinePlot
            x={res.tE}
            series={[
              { y: res.two, color: 'var(--accent)', label: 'two events' },
              { y: res.one, color: 'var(--text-muted)', dashed: true, label: 'first event alone' },
            ]}
            vlines={[
              { x: 0, label: '1' },
              { x: gap, label: '2' },
            ]}
            xLabel="Time (s)"
            yLabel="µV"
            yDomain={[-6, 7]}
            height={230}
            width={400}
          />
          <div className="demo-readout">
            <span>
              {res.tr.length >= 2 ? (
                <>
                  <b>two</b> negative peaks, {Math.round((res.tr[1] - res.tr[0]) * 1000)} ms apart
                </>
              ) : (
                <>
                  <b>one</b> negative peak
                </>
              )}
            </span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">BOLD: the haemodynamic response</div>
          <LinePlot
            x={res.tB}
            series={[
              { y: res.boldTwo, color: 'var(--c-pitfall)', label: 'two events' },
              { y: res.boldOne, color: 'var(--text-muted)', dashed: true, label: 'one event, twice as strong' },
            ]}
            dots={res.samples.map((p) => ({ ...p, color: 'var(--c-pitfall)' }))}
            vlines={[
              { x: 0, label: '1' },
              { x: gap, label: gap >= 1 ? '2' : undefined },
            ]}
            xLabel="Time (s)"
            yLabel="BOLD (a.u.)"
            height={230}
            width={400}
          />
          <div className="demo-readout">
            <span>
              peak at <b>{fmt(res.peakT, 2)}</b> s
            </span>
            <span>
              differs from one double event by <b>{fmt(res.diff * 100, 2)}</b>% of the peak
            </span>
          </div>
        </div>
      </div>
      <p className="demo-note">
        Left: the same simulated evoked response (negative at 100 ms, positive at 200 ms) to each event. Right: the two events convolved with SPM’s canonical haemodynamic
        response function; dots are samples every {TR} s, a common repetition time. Dashed: a single event of twice the size at time 0.
      </p>
    </div>
  );
}
