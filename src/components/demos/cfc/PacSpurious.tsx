/**
 * Spurious PAC from a non-sinusoidal rhythm (Kramer et al., 2008): a 6 Hz rhythm made
 * progressively sawtooth-like, with NO coupling between rhythms. Its harmonics are locked to its
 * phase, so the amplitude of any band containing two of them follows the slow phase.
 */
import { useEffect, useMemo, useState } from 'react';
import { ampBand, pacSignals, pacStat, phaseBand, preparePac, simulatePac, surrogateShifts } from '../../../lib/dsp/pac';
import { welch } from '../../../lib/dsp/spectrum';
import CodeBlock from '../CodeBlock';
import { LinePlot, Slider, fmt } from '../ui';
import PacComodPlot from './PacComodPlot';
import { comodAsync } from './comod';
import { pacSpuriousCode } from './code/pac';

const SFREQ = 512;
const N = 16384;
const EDGE = 512;
const SEED = 3;
const PF = Array.from({ length: 13 }, (_, i) => 2 + i);
const AF = Array.from({ length: 14 }, (_, i) => 20 + 10 * i);
const width = (fp: number) => 2 * (fp + 1);

export default function PacSpurious() {
  const [sharpness, setSharpness] = useState(0.9);

  const sim = useMemo(
    () =>
      simulatePac({ sfreq: SFREQ, n: N, fSlow: 6, slowAmp: 1, fFast: 80, fastHalfWidth: 10, fastAmp: 0.15, coupling: 0, sharpness, noise: 1, seed: SEED }),
    [sharpness],
  );

  const res = useMemo(() => {
    const t0 = 8 * SFREQ;
    const len = SFREQ;
    const t = Array.from({ length: len }, (_, k) => k / SFREQ);
    const raw = Array.from(sim.x.slice(t0, t0 + len));
    const slow = Array.from(sim.slow.slice(t0, t0 + len));
    const psd = welch(sim.x, SFREQ, { nFft: 2048, nOverlap: 1024, window: 'hann', fmin: 1, fmax: 100 });
    const db = Array.from(psd.psd, (v) => 10 * Math.log10(v));
    const shifts = surrogateShifts(N - 2 * EDGE, 200, SFREQ, 7);
    const stats = [30, 80].map((fa) => {
      const p = preparePac(pacSignals(sim.x, SFREQ, phaseBand(6), ampBand(fa, 14), EDGE));
      return { fa, mi: pacStat(p, 'mi', shifts), mvl: pacStat(p, 'mvl', shifts) };
    });
    return { t, raw, slow, freqs: Array.from(psd.freqs), db, stats };
  }, [sim]);

  const [comod, setComod] = useState<Float64Array[] | null>(null);
  const [busy, setBusy] = useState(true);
  useEffect(() => {
    setBusy(true);
    let job: ReturnType<typeof comodAsync> | null = null;
    const t = setTimeout(() => {
      job = comodAsync(sim.x, SFREQ, PF, AF, width, EDGE, (_, partial) => setComod(partial.map((r) => r.slice())));
      job.done.then((out) => out && setBusy(false));
    }, 200);
    return () => {
      clearTimeout(t);
      job?.cancel();
    };
  }, [sim]);

  const comodScaled = comod?.map((r) => Array.from(r, (v) => v * 1000));
  let cmax = 1;
  comodScaled?.forEach((r) => r.forEach((v) => Number.isFinite(v) && (cmax = Math.max(cmax, v))));
  const harmonics = [12, 18, 24, 30, 36, 42, 48].map((f) => ({ x: f, color: 'var(--border)' }));

  return (
    <div>
      <div className="demo-row">
        <LinePlot
          title="1 s of signal (grey) and its 6 Hz rhythm (blue)"
          x={res.t}
          series={[
            { y: res.raw, color: 'var(--border)' },
            { y: res.slow, color: 'var(--accent)' },
          ]}
          yDomain={[-4.5, 4.5]}
          xLabel="Time (s)"
          height={220}
          width={420}
        />
        <LinePlot
          title="Power spectrum"
          x={res.freqs}
          series={[{ y: res.db, color: 'var(--accent)' }]}
          vlines={harmonics}
          xLabel="Frequency (Hz)"
          yLabel="Power (dB)"
          height={220}
          width={420}
        />
      </div>
      <div className="demo-row">
        <PacComodPlot
          data={comodScaled ?? AF.map(() => PF.map(() => NaN))}
          phaseFreqs={PF}
          ampFreqs={AF}
          vmin={0}
          vmax={cmax}
          colorbarLabel="Modulation index (×10⁻³)"
          title="Comodulogram (no true coupling anywhere)"
          busy={busy}
        />
        <div>
          <table className="demo-table">
            <thead>
              <tr>
                <th style={{ textAlign: 'left' }}>6 Hz phase with</th>
                <th>MI, z</th>
                <th>MVL, z</th>
              </tr>
            </thead>
            <tbody>
              {res.stats.map((s) => (
                <tr key={s.fa}>
                  <td>
                    {s.fa} Hz amplitude ({s.fa - 7}–{s.fa + 7} Hz)
                  </td>
                  <td style={{ fontFamily: 'var(--font-mono)', textAlign: 'right', color: s.mi.p < 0.05 ? 'var(--c-pitfall)' : undefined }}>{s.mi.z.toFixed(1)}</td>
                  <td style={{ fontFamily: 'var(--font-mono)', textAlign: 'right', color: s.mvl.p < 0.05 ? 'var(--c-pitfall)' : undefined }}>{s.mvl.z.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="demo-note">z-scores against 200 time-shifted surrogates; orange: p &lt; 0.05, a false positive, since nothing is coupled.</p>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Sharpness of the 6 Hz rhythm (0 = sinusoid, 1 = sawtooth)" min={0} max={1} step={0.05} value={sharpness} format={(v) => fmt(v, 2)} onChange={setSharpness} />
      </div>
      <CodeBlock code={pacSpuriousCode({ seed: SEED, sharpness })} title="Python (MNE filters, numpy estimators): the same signal and analysis" note="The printed z-scores match the table." />
    </div>
  );
}
