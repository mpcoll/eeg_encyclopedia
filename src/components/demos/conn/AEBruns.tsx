/**
 * Classic result (Bruns et al. 2000): two signals whose amplitudes rise and fall together while
 * their phases are unrelated, in the same band or in different bands. Envelope correlation sees
 * the coupling; coherence does not.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { BR_SFREQ, shiftNull, simulateBruns } from './aeSim';
import { aecMatrix, bandAnalytic } from '../../../lib/dsp/envelope';
import { multitaperCoefs, spectralConnectivity } from '../../../lib/dsp/connectivity';
import { aeBrunsCode } from './code/envelopeCorrelation';

export const BR_X: [number, number] = [35, 45];
export const BR_Y: Record<'same' | 'other', [number, number]> = { same: [35, 45], other: [15, 25] };
export const BR_DURATION = 60;
export const BR_EPOCH = 2; // s, for the coherence spectrum
export const BR_BANDWIDTH = 4; // Hz, multitaper

export default function AEBruns() {
  const [yBand, setYBand] = useState<'same' | 'other'>('same');
  const [rho, setRho] = useState(0.7);
  const [seed, setSeed] = useState(1);
  const sim = useMemo(() => simulateBruns(BR_DURATION, rho, BR_X, BR_Y[yBand], seed), [rho, yBand, seed]);
  const res = useMemo(() => {
    const X = bandAnalytic(sim.x, BR_SFREQ, BR_X[0], BR_X[1]);
    const Y = bandAnalytic(sim.y, BR_SFREQ, BR_Y[yBand][0], BR_Y[yBand][1]);
    const aec = aecMatrix([X, Y])[1];
    const nul = shiftNull(X, Y);
    const L = BR_EPOCH * BR_SFREQ;
    const epochs = Array.from({ length: Math.floor(sim.x.length / L) }, (_, e) => [sim.x.subarray(e * L, (e + 1) * L), sim.y.subarray(e * L, (e + 1) * L)]);
    const coefs = multitaperCoefs(epochs, BR_SFREQ, { fmin: 2.5, fmax: 100, bandwidth: BR_BANDWIDTH });
    const coh = spectralConnectivity(coefs, ['coh'], [[0, 1]]).coh;
    // Under independence |coherency|² ~ Beta(1, K − 1), K = epochs × tapers (equal weights):
    // 95th percentile at each frequency, and the expected |coherency| √π/2 · Γ(K)/Γ(K + ½).
    const K = coefs.nEpochs * coefs.nTapers;
    const chance = Math.sqrt(1 - Math.pow(0.05, 1 / (K - 1)));
    const expected = (Math.sqrt(Math.PI) / 2 / Math.sqrt(K)) * (1 + 1 / (8 * K));
    const env = (s: { re: Float64Array; im: Float64Array }) => Array.from({ length: 10 * BR_SFREQ }, (_, i) => Math.hypot(s.re[i], s.im[i]));
    return { aec, nul: nul.plain, freqs: coh.freqs, coh: Array.from(coh.values[0]), chance, expected, ex: env(X), ey: env(Y) };
  }, [sim, yBand]);
  const t = Array.from({ length: 10 * BR_SFREQ }, (_, i) => i / BR_SFREQ);
  const bandMean = (b: [number, number]) => {
    const v = res.coh.filter((_, k) => res.freqs[k] >= b[0] && res.freqs[k] <= b[1]);
    return v.reduce((a, c) => a + c, 0) / v.length;
  };
  return (
    <div>
      <div className="demo-row">
        <div>
          <div className="demo-panel-title">Envelopes, first 10 s: X ({BR_X[0]}–{BR_X[1]} Hz) and Y ({BR_Y[yBand][0]}–{BR_Y[yBand][1]} Hz)</div>
          <LinePlot
            x={t}
            series={[
              { y: res.ex, color: 'var(--accent)' },
              { y: res.ey, color: 'var(--c-pitfall)' },
            ]}
            height={250}
            width={420}
            xLabel="Time (s)"
            yLabel="Envelope"
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>X</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>Y</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Coherence between X and Y (2-s epochs, multitaper)</div>
          <LinePlot
            x={res.freqs}
            series={[
              { y: res.coh, color: 'var(--c-choose)' },
              { y: res.freqs.map(() => res.chance), color: 'var(--text-muted)', dashed: true },
            ]}
            spans={[
              { x0: BR_X[0], x1: BR_X[1], color: 'var(--accent)' },
              ...(yBand === 'other' ? [{ x0: BR_Y.other[0], x1: BR_Y.other[1], color: 'var(--c-pitfall)' }] : []),
            ]}
            yDomain={[0, 1]}
            height={250}
            width={420}
            xLabel="Frequency (Hz)"
            yLabel="|coherency|"
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>coherence</span>
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>chance (95%, each frequency)</span>
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Segmented
          label="Band of Y"
          options={[
            { value: 'same', label: `Same as X (${BR_X[0]}–${BR_X[1]} Hz)` },
            { value: 'other', label: `Different (${BR_Y.other[0]}–${BR_Y.other[1]} Hz)` },
          ]}
          value={yBand}
          onChange={setYBand}
        />
        <Slider label="Shared amplitude modulation ρ" value={rho} min={0} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setRho} />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New simulation</button>
        </div>
      </div>
      <div className="demo-readout">
        <span>envelope correlation <b>{fmt(res.aec, 2)}</b> (chance <b>{fmt(res.nul, 2)}</b>)</span>
        <span>mean coherence in {BR_X[0]}–{BR_X[1]} Hz <b>{fmt(bandMean(BR_X), 2)}</b>{yBand === 'other' && <> and in {BR_Y.other[0]}–{BR_Y.other[1]} Hz <b>{fmt(bandMean(BR_Y.other), 2)}</b></>} (expected without any coupling <b>{fmt(res.expected, 2)}</b>)</span>
      </div>
      <p className="demo-note">
        Each signal is band-limited noise whose amplitude follows a slow random fluctuation, part of it shared (ρ), plus a
        little independent broadband noise. In the same band, coherence creeps a little above its no-coupling value as ρ
        grows: a few high-amplitude epochs dominate both sums of the cross-spectrum, which lowers the effective number of
        epochs. It stays far below what a phase relation would give.
      </p>
      <CodeBlock code={aeBrunsCode({ yBand, rho, seed })} title="Python: the same simulation, AEC with mne-connectivity and coherence with spectral_connectivity_epochs" />
    </div>
  );
}
