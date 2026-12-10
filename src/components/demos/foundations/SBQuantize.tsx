/**
 * Quantization and dynamic range: one second of simulated EEG digitized by an ADC with a given
 * number of bits and input range. With DC coupling, the electrode offset reaches the converter and
 * must fit in its range too.
 */
import { useEffect, useMemo, useState } from 'react';
import { lsbSize, quantize, rms, shapedNoise } from '../../../lib/dsp/sampling';
import { gaussian, rng } from '../../../lib/dsp/random';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { quantizeCode } from './code/signalBasics';

const SFREQ = 1000;
const RANGES_MV = [0.2, 0.5, 1, 5, 50, 500];
const Y = 70; // µV, half-height of the trace

/** A voltage in µV with a readable unit. */
function volt(uv: number): string {
  const a = Math.abs(uv);
  if (a >= 1000) return `${fmt(uv / 1000, 3)} mV`;
  if (a >= 1) return `${fmt(uv, 3)} µV`;
  return `${fmt(uv * 1000, 3)} nV`;
}

export default function SBQuantize() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [bits, setBits] = useState(10);
  const [rIdx, setRIdx] = useState(3);
  const [coupling, setCoupling] = useState<'ac' | 'dc'>('ac');
  const [offsetMv, setOffsetMv] = useState(20);
  const rangeMv = RANGES_MV[rIdx];
  const dc = coupling === 'dc';
  const offsetUv = dc ? offsetMv * 1000 : 0;

  const eeg = useMemo(() => {
    if (!ready) return null;
    const randn = gaussian(rng(3));
    // A 10 Hz rhythm plus background activity between 1 and 40 Hz, in µV.
    const bg = shapedNoise(SFREQ, SFREQ, (f) => (f >= 1 && f <= 40 ? 1 / Math.sqrt(f) : 0), 6, randn);
    return Array.from({ length: SFREQ }, (_, i) => 17 * Math.sin(2 * Math.PI * 10 * (i / SFREQ) + 0.5) + bg[i]);
  }, [ready]);

  const res = useMemo(() => {
    if (!eeg) return null;
    const rangeUv = rangeMv * 1000;
    const { y, clipped } = quantize(
      eeg.map((v) => v + offsetUv),
      bits,
      rangeUv,
    );
    const rec = Array.from(y, (v) => v - offsetUv);
    const err = rec.map((v, i) => v - eeg[i]);
    return { rec, err, clipped, lsb: lsbSize(bits, rangeUv), errRms: rms(err), eegRms: rms(eeg) };
  }, [eeg, bits, rangeMv, offsetUv]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Converter resolution" value={bits} min={8} max={24} step={1} unit="bits" onChange={setBits} />
      <Slider label="Input range" value={rIdx} min={0} max={RANGES_MV.length - 1} step={1} format={(i) => `± ${RANGES_MV[i]} mV`} onChange={setRIdx} />
      <Segmented
        label="Amplifier coupling"
        options={[
          { value: 'ac', label: 'AC (offset removed)' },
          { value: 'dc', label: 'DC (offset kept)' },
        ]}
        value={coupling}
        onChange={setCoupling}
      />
      {dc && <Slider label="Electrode offset" value={offsetMv} min={0} max={300} step={5} unit="mV" onChange={setOffsetMv} />}
    </div>
  );
  const code = <CodeBlock code={quantizeCode({ bits, rangeMv, dc, offsetMv })} />;
  if (!res || !eeg)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const t = Array.from({ length: SFREQ }, (_, i) => i / SFREQ);
  const show = 200; // first 200 ms
  const tS = t.slice(0, show);
  const errLim = Math.max(res.lsb, 0.05);
  const sat = res.clipped > 0;
  const sqnr = 20 * Math.log10(res.eegRms / Math.max(res.errRms, 1e-12));

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Recorded values (offset subtracted)</div>
          <LinePlot
            x={tS}
            series={[
              { y: eeg.slice(0, show), color: 'var(--text-muted)' },
              { y: res.rec.slice(0, show), color: sat ? 'var(--c-pitfall)' : 'var(--accent)' },
            ]}
            xLabel="Time (s)"
            yLabel="µV"
            yDomain={[-Y, Y]}
            height={230}
            width={400}
          />
        </div>
        <div>
          <div className="demo-panel-title">Error: recorded minus true</div>
          <LinePlot
            x={tS}
            series={[{ y: res.err.slice(0, show), color: sat ? 'var(--c-pitfall)' : 'var(--accent)' }]}
            spans={[]}
            xLabel="Time (s)"
            yLabel="µV"
            yDomain={sat ? [-Y, Y] : [-errLim, errLim]}
            height={230}
            width={400}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          step (LSB) <b>{volt(res.lsb)}</b>
        </span>
        <span>
          error <b>{sat ? 'saturated' : `${volt(res.errRms)} RMS`}</b>
          {!sat && <> (expected LSB/√12 = {volt(res.lsb / Math.sqrt(12))})</>}
        </span>
        <span>
          EEG <b>{volt(res.eegRms)} RMS</b>
        </span>
        <span>
          signal-to-quantization-noise <b>{sat ? '–' : `${sqnr.toFixed(0)} dB`}</b>
        </span>
        <span>
          dynamic range <b>{(20 * Math.log10(2 ** bits)).toFixed(0)} dB</b>
        </span>
        <span>
          samples saturated <b>{(100 * res.clipped).toFixed(0)}%</b>
        </span>
      </div>
      <p className="demo-note">
        Grey: the true EEG (a 10 Hz rhythm in background activity). Coloured: what the converter stores. The error panel is scaled to ±1 LSB unless the input saturates.
        {sat
          ? dc && Math.abs(offsetMv) >= rangeMv
            ? ` The ${offsetMv} mV offset is larger than the ± ${rangeMv} mV input range: every sample is pinned at the end of the range and the EEG is lost.`
            : ' Part of the signal exceeds the input range and is clipped.'
          : dc
            ? ` The ${offsetMv} mV offset uses ${Math.round((100 * offsetMv) / rangeMv)}% of the range; the EEG rides on top of it.`
            : ''}
      </p>
      {code}
    </div>
  );
}
