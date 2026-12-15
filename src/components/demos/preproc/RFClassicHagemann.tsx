/**
 * Classic result (Hagemann, Naumann & Thayer, 2001), simulated: alpha asymmetry (ln right − ln left
 * power) of the same participants, scored after four references. Posterior asymmetry, where alpha is
 * strong, agrees across references; frontal asymmetry, where alpha is weak and the reference sites pick
 * up alpha from elsewhere, does not.
 */
import { useEffect, useMemo, useState } from 'react';
import { Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { hagemannCode } from './code/referencing';
import { corr, HG_SCHEMES, simulateHagemann } from './rfHagemann';
import { SCHEME_LABEL } from './rfSim';

const FRONTAL = [0.02, 0.05, 0.1, 0.2, 0.5, 1];
const CENTRAL = [0.1, 0.3, 0.5, 1, 2];
export const HG_DEFAULTS = { frontalIdx: 1, centralIdx: 3, nSubjects: 40, seed: 1 };

function cellStyle(r: number) {
  // transparent at r = 0, accent colour at r = 1, red for negative r
  const pct = Math.round(55 * Math.min(1, Math.abs(r)));
  const col = r >= 0 ? 'var(--accent)' : 'var(--c-pitfall)';
  return { background: `color-mix(in srgb, ${col} ${pct}%, transparent)`, textAlign: 'center' as const, minWidth: '3.2rem' };
}

function Matrix(props: { title: string; data: Record<string, number[]>; truth: number[] }) {
  const { title, data, truth } = props;
  return (
    <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
      <div className="demo-panel-title">{title}</div>
      <table className="demo-table" style={{ marginTop: '0.3rem' }}>
        <thead>
          <tr>
            <th />
            {HG_SCHEMES.map((s) => (
              <th key={s} style={{ textAlign: 'center' }}>
                {s === 'mastoids' ? 'Mastoids' : SCHEME_LABEL[s]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {HG_SCHEMES.map((a, i) => (
            <tr key={a}>
              <td>{a === 'mastoids' ? 'Mastoids' : SCHEME_LABEL[a]}</td>
              {HG_SCHEMES.map((b, j) => {
                if (j >= i) return <td key={b} />;
                const r = corr(data[a], data[b]);
                return (
                  <td key={b} style={cellStyle(r)}>
                    {r.toFixed(2)}
                  </td>
                );
              })}
            </tr>
          ))}
          <tr>
            <td>
              <i>truth</i>
            </td>
            {HG_SCHEMES.map((s) => {
              const r = corr(data[s], truth);
              return (
                <td key={s} style={cellStyle(r)}>
                  {r.toFixed(2)}
                </td>
              );
            })}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

export default function RFClassicHagemann() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [fIdx, setFIdx] = useState(HG_DEFAULTS.frontalIdx);
  const [cIdx, setCIdx] = useState(HG_DEFAULTS.centralIdx);
  const [n, setN] = useState(HG_DEFAULTS.nSubjects);
  const [seed, setSeed] = useState(HG_DEFAULTS.seed);
  const params = { frontalRatio: FRONTAL[fIdx], centralRatio: CENTRAL[cIdx], nSubjects: n, seed };
  const res = useMemo(() => (ready ? simulateHagemann(params) : null), [ready, fIdx, cIdx, n, seed]);
  const controls = (
    <div className="demo-controls">
      <Slider label="Frontal alpha power (× posterior)" value={fIdx} min={0} max={FRONTAL.length - 1} step={1} format={(i) => `${FRONTAL[i]}`} onChange={setFIdx} />
      <Slider label="Central (mu) alpha power (× posterior)" value={cIdx} min={0} max={CENTRAL.length - 1} step={1} format={(i) => `${CENTRAL[i]}`} onChange={setCIdx} />
      <Slider label="Participants" value={n} min={20} max={120} step={10} onChange={setN} />
      <Slider label="Sample (random seed)" value={seed} min={1} max={20} step={1} onChange={setSeed} />
    </div>
  );
  const code = <CodeBlock code={hagemannCode(params)} title="MNE-Python: the same simulation" />;
  if (!res)
    return (
      <div>
        {controls}
        {code}
      </div>
    );
  const meanOff = (region: 'frontal' | 'posterior') => {
    let s = 0;
    let k = 0;
    for (let i = 0; i < HG_SCHEMES.length; i++)
      for (let j = 0; j < i; j++) {
        s += corr(res[region][HG_SCHEMES[i]], res[region][HG_SCHEMES[j]]);
        k++;
      }
    return s / k;
  };
  const minOff = (region: 'frontal' | 'posterior') => {
    let m = 1;
    for (let i = 0; i < HG_SCHEMES.length; i++) for (let j = 0; j < i; j++) m = Math.min(m, corr(res[region][HG_SCHEMES[i]], res[region][HG_SCHEMES[j]]));
    return m;
  };
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.6rem', alignItems: 'start' }}>
        <Matrix title="Frontal asymmetry, ln F4 − ln F3" data={res.frontal} truth={res.trueFrontal} />
        <Matrix title="Posterior asymmetry, ln P4 − ln P3" data={res.posterior} truth={res.truePosterior} />
      </div>
      <div className="demo-readout">
        <span>
          agreement between references (mean r): frontal <b>{meanOff('frontal').toFixed(2)}</b> (lowest {minOff('frontal').toFixed(2)}), posterior{' '}
          <b>{meanOff('posterior').toFixed(2)}</b> (lowest {minOff('posterior').toFixed(2)})
        </span>
      </div>
      <p className="demo-note">
        Simulated data: {n} participants, a 32-channel cap recorded against Cz and re-referenced offline to linked mastoids (TP9/TP10, standing in for the averaged ears
        of the original study), the average of the 32 channels, and the CSD. Each participant has alpha sources under PO3/PO4, C3/C4 and F3/F4 (radial dipoles in a
        four-shell sphere) with their own power and their own left-right difference, plus weak background sources and sensor noise. Each cell is the correlation, across
        participants, of the asymmetry scores under two references; the last row correlates each with the true asymmetry of the sources under F3/F4 or PO3/PO4.
      </p>
      {code}
    </div>
  );
}
