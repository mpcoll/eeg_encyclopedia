/**
 * Simulated, in the spirit of Whitham et al. (2007): scalp spectra with and without neuromuscular
 * blockade. The model has a brain component (1/f background plus an alpha peak) and a broadband EMG
 * component above about 20 Hz; paralysis removes the EMG. The EMG levels are chosen so that the
 * ratios fall in the 10- to 200-fold range the study reported above 20 Hz; they are not its data.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { agParalysisCode } from './code/artifactGallery';

type Site = 'cz' | 't7';
const SITES: Record<Site, { label: string; gain: number }> = {
  cz: { label: 'Cz (central)', gain: 2 },
  t7: { label: 'T7 (temporal, over the temporalis muscle)', gain: 6 },
};

export function paralysisModel(gain: number) {
  const f = Array.from({ length: 199 }, (_, i) => 1 + i * 0.5);
  const brain = f.map((v) => 40 / v ** 1.6 + 6 * Math.exp(-0.5 * ((v - 10) / 1.5) ** 2));
  const emg = f.map((v) => (gain * (v / 20) ** 4) / (1 + (v / 20) ** 4) / (1 + (v / 200) ** 2));
  const unpar = brain.map((b, i) => b + emg[i]);
  return { f, brain, unpar, ratio: unpar.map((u, i) => u / brain[i]) };
}

export default function AGClassicParalysis() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [site, setSite] = useState<Site>('t7');
  const m = useMemo(() => paralysisModel(SITES[site].gain), [site]);
  const at = (f0: number) => m.ratio[m.f.indexOf(f0)];
  const db = (y: number[]) => y.map((v) => 10 * Math.log10(v));

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Electrode"
        options={[
          { value: 'cz', label: 'Cz (central)' },
          { value: 't7', label: 'T7 (temporal)' },
        ]}
        value={site}
        onChange={setSite}
      />
    </div>
  );
  const code = <CodeBlock code={agParalysisCode({ site: SITES[site].label, gain: SITES[site].gain })} title="Python version of the model" />;
  if (!ready)
    return (
      <div>
        {controls}
        {code}
      </div>
    );
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Spectra at {site === 'cz' ? 'Cz' : 'T7'} (model)</div>
          <LinePlot
            x={m.f}
            width={400}
            height={230}
            xLog
            xDomain={[1, 100]}
            yDomain={[-15, 25]}
            xLabel="Frequency (Hz)"
            yLabel="dB re 1 µV²/Hz"
            spans={[{ x0: 30, x1: 80, color: 'var(--c-pitfall)', label: 'gamma' }]}
            series={[
              { y: db(m.unpar), color: 'var(--accent)' },
              { y: db(m.brain), color: 'var(--text)', dashed: true },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>awake, not paralysed</span>
            <span style={{ ['--sw' as string]: 'var(--text)' }}>paralysed (dashed)</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">How many times more power without paralysis</div>
          <LinePlot
            x={m.f}
            width={400}
            height={230}
            xLog
            xDomain={[1, 100]}
            yDomain={[0, 25]}
            xLabel="Frequency (Hz)"
            yLabel="Ratio (dB)"
            vlines={[{ x: 20, label: '20 Hz' }]}
            series={[{ y: db(m.ratio), color: 'var(--c-pitfall)' }]}
          />
          <p className="demo-note">10 dB = 10 times, 20 dB = 100 times, 23 dB = 200 times.</p>
        </div>
      </div>
      <p className="demo-readout"><span>
        Ratio at 10 Hz <b>{fmt(at(10), 2)}×</b> · 20 Hz <b>{fmt(at(20), 2)}×</b> · 40 Hz <b>{fmt(at(40), 2)}×</b> · 80 Hz <b>{fmt(at(80), 2)}×</b>
      </span></p>
      {code}
    </div>
  );
}
