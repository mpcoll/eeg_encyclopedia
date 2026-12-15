/**
 * Kappenman & Luck (2010) in miniature: high electrode impedance adds low-frequency (skin-potential)
 * noise, more so in a warm room; how many trials that costs for a P3 mean-amplitude measure, and
 * what a high-pass filter recovers and destroys. A model calibrated to their result, not their data.
 */
import { useMemo, useState } from 'react';
import { LinePlot, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { WrapSeg } from './designPlots';
import { LogLogPlot, Legend } from './hwPlots';
import { filteredP3, highPassResponse, noisePsd, SKIN_K, trialCost, type SkinCondition } from '../../../lib/dsp/hardware';
import { skinNoiseCode } from './code/hardware';

const CONDS: { value: SkinCondition; label: string; color: string }[] = [
  { value: 'low', label: 'Low impedance', color: 'var(--accent)' },
  { value: 'highCool', label: 'High, cool room', color: 'var(--c-decide)' },
  { value: 'highWarm', label: 'High, warm room', color: 'var(--c-pitfall)' },
];
const FCS = [0, 0.01, 0.05, 0.1, 0.5, 1];
const fcLabel = (fc: number) => (fc === 0 ? 'none' : `${fc} Hz`);

const FREQ = (() => {
  const out: number[] = [];
  for (let i = 0; i <= 300; i++) out.push(10 ** (-3 + (i / 300) * 5));
  return out;
})();

export default function HWSkinNoise() {
  const [cond, setCond] = useState<SkinCondition>('highWarm');
  const [fc, setFc] = useState(0);

  const table = useMemo(() => CONDS.map((c) => FCS.map((f) => trialCost(c.value, f))), []);
  const wave = useMemo(() => filteredP3(fc), [fc]);
  const asd = useMemo(
    () =>
      CONDS.map((c) => ({
        raw: FREQ.map((f) => Math.sqrt(noisePsd(f, c.value))),
        filt: FREQ.map((f) => Math.sqrt(noisePsd(f, c.value)) * highPassResponse(f, fc)),
      })),
    [fc],
  );
  const ci = CONDS.findIndex((c) => c.value === cond);
  const cur = table[ci][FCS.indexOf(fc)];

  return (
    <div>
      <WrapSeg label="Electrodes and room" options={CONDS.map(({ value, label }) => ({ value, label }))} value={cond} onChange={setCond} />
      <WrapSeg
        label="High-pass filter (half amplitude, −24 dB/octave, zero-phase)"
        options={FCS.map((f) => ({ value: String(f), label: fcLabel(f) }))}
        value={String(fc)}
        onChange={(v) => setFc(Number(v))}
      />
      <div className="demo-row">
        <div>
          <p className="demo-sub">Noise spectrum of single trials (model)</p>
          <LogLogPlot
            x={FREQ}
            series={CONDS.flatMap((c, i) => [
              ...(fc > 0 && i === ci ? [{ y: asd[i].raw, color: c.color, dashed: true, width: 1.2 }] : []),
              { y: fc > 0 ? asd[i].filt : asd[i].raw, color: c.color, width: i === ci ? 2.6 : 1.2 },
            ])}
            xDomain={[0.001, 100]}
            yDomain={[0.1, 1e4]}
            xLabel="frequency (Hz)"
            yLabel="µV/√Hz"
            width={420}
            height={280}
            vlines={fc > 0 ? [{ x: fc, label: fcLabel(fc) }] : []}
          />
          <Legend items={CONDS.map((c) => ({ label: c.label, color: c.color }))} />
        </div>
        <div>
          <p className="demo-sub">The simulated P3 (target minus standard) before and after the filter</p>
          <LinePlot
            x={wave.t.map((t) => t * 1000)}
            series={[
              { y: wave.raw, color: 'var(--text-muted)', dashed: true },
              { y: wave.filtered, color: 'var(--accent)' },
            ]}
            spans={[
              { x0: -400, x1: 0, label: 'baseline', color: 'var(--text-muted)' },
              { x0: 350, x1: 650, label: 'measure' },
            ]}
            yDomain={[-3, 10]}
            xLabel="time (ms)"
            yLabel="µV"
            width={420}
            height={280}
          />
          <Legend
            items={[
              { label: 'unfiltered', color: 'var(--text-muted)' },
              { label: `filtered (${fcLabel(fc)})`, color: 'var(--accent)' },
            ]}
          />
        </div>
      </div>
      <p className="demo-readout">
        <span>single-trial noise SD <b>{fmt(cur.noiseSd, 2)} µV</b></span>
        <span>measured P3 <b>{fmt(cur.effect, 2)} µV</b></span>
        <span>trials needed, relative to low impedance and no filter <b>×{fmt(cur.trialRatio, 2)}</b></span>
      </p>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th scope="col">Trials needed (relative)</th>
              {FCS.map((f) => (
                <th key={f} scope="col">{fcLabel(f)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {CONDS.map((c, i) => (
              <tr key={c.value}>
                <th scope="row" style={{ color: c.color, textAlign: 'left' }}>{c.label}</th>
                {FCS.map((f, j) => {
                  const on = i === ci && f === fc;
                  return (
                    <td key={f} style={{ fontFamily: 'var(--font-mono)', fontWeight: on ? 700 : 400, background: on ? 'var(--accent-soft)' : undefined }}>
                      {fmt(table[i][j].trialRatio, 1)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <CodeBlock title="The noise of the measure with NumPy (the model above)" code={skinNoiseCode({ k: SKIN_K[cond], fc })} />
    </div>
  );
}
