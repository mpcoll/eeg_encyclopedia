/**
 * Building the 10-20 system step by step on the template head (MNE's 10-5 positions on fsaverage):
 * the midline and coronal arcs, the circumference, the remaining sites, then the 10-10 extension;
 * click an electrode to decode its name.
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox } from '../ui';
import { WrapSeg } from './designPlots';
import { loadMontage1005, montageNames, type Montage1005 } from '../../../lib/dsp/montageSampling';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { arcPath, slerp, TopFrame, topProject } from './mtTopView';

const W = 440;
const R = 200;
const C = W / 2;
const xy = (u: Vec3): [number, number] => {
  const [x, y] = topProject(u);
  return [C + x * R, C - y * R];
};

const OLD: Record<string, string> = { T7: 'T3', T8: 'T4', P7: 'T5', P8: 'T6' };

interface Step {
  title: string;
  text: string;
  /** Electrodes placed at this step. */
  add: string[];
}

const STEPS: Step[] = [
  {
    title: '1. Midline',
    text: 'Measure the arc from the nasion (the dip at the top of the nose) over the vertex to the inion (the bump at the back of the skull). Fpz sits 10% of that length above the nasion, then Fz, Cz, Pz and Oz follow at steps of 20%, leaving 10% above the inion.',
    add: ['Fpz', 'Fz', 'Cz', 'Pz', 'Oz'],
  },
  {
    title: '2. Ear to ear',
    text: 'Measure the arc between the preauricular points (just in front of each ear) through Cz: T7 sits 10% above the left one, then C3, Cz, C4 and T8 at 20% steps. Cz is at the middle of both arcs.',
    add: ['T7', 'C3', 'C4', 'T8'],
  },
  {
    title: '3. Circumference',
    text: 'Measure the circumference through Fpz, T7, Oz and T8. Each half is divided in 10% steps from Fpz to Oz: Fp1, F7, T7, P7 and O1 on the left, Fp2, F8, T8, P8 and O2 on the right, so Fp1 lies 5% of the full circumference from Fpz.',
    add: ['Fp1', 'F7', 'P7', 'O1', 'Fp2', 'F8', 'P8', 'O2'],
  },
  {
    title: '4. The rest of the 19',
    text: 'F3 and F4 sit halfway between Fz and F7 or F8, and P3 and P4 halfway between Pz and P7 or P8, each also lined up with C3 or C4 front to back. That makes the 19 electrodes of the classic 10-20 system (Fpz and Oz serve as landmarks).',
    add: ['F3', 'F4', 'P3', 'P4'],
  },
  {
    title: '5. The 10-10 system',
    text: 'Halving every step gives the 10-10 system: new rows (AF, FC, CP, PO) between the old ones, and new columns between the old electrodes, numbered from the midline outwards. Rows below the circumference (F9, T9, P9, the I row) cover the lower head. The 10-5 system halves the steps once more.',
    add: [],
  },
];

const REGION: Record<string, string> = {
  Fp: 'frontopolar',
  AF: 'between frontopolar and frontal',
  F: 'frontal',
  FT: 'between frontal and temporal',
  FC: 'between frontal and central',
  C: 'central',
  T: 'temporal',
  TP: 'between temporal and parietal',
  CP: 'between central and parietal',
  P: 'parietal',
  PO: 'between parietal and occipital',
  O: 'occipital',
  I: 'inion (below the occipital row)',
};

function decode(name: string): string {
  const m = /^([A-Za-z]+?)(z|\d+)$/.exec(name);
  if (!m) return name;
  const [, pre, suf] = m;
  const region = REGION[pre] ?? pre;
  if (suf === 'z') return `${name}: ${region}, on the midline (z = zero).`;
  const k = Number(suf);
  const side = k % 2 ? 'left' : 'right';
  return `${name}: ${region}, ${side} hemisphere (odd numbers left, even right); ${k} counts outwards from the midline, so larger numbers lie farther from it.`;
}

export default function MT1020() {
  const [m, setM] = useState<Montage1005 | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [step, setStep] = useState(0);
  const [old, setOld] = useState(false);
  const [picked, setPicked] = useState('C3');
  useEffect(() => {
    loadMontage1005().then(setM, (e) => setErr(String(e)));
  }, []);

  const geo = useMemo(() => {
    if (!m) return null;
    const u = (n: string) => m.u[m.names.indexOf(n)];
    const nz = slerp(u('Fz'), u('Fpz'), 1.5);
    const inion = slerp(u('Pz'), u('Oz'), 1.5);
    const lpa = slerp(u('C3'), u('T7'), 1.5);
    const rpa = slerp(u('C4'), u('T8'), 1.5);
    const midline = [nz, u('Fpz'), u('Fz'), u('Cz'), u('Pz'), u('Oz'), inion];
    const coronal = [lpa, u('T7'), u('C3'), u('Cz'), u('C4'), u('T8'), rpa];
    const ringNames = ['Fpz', 'Fp2', 'F8', 'T8', 'P8', 'O2', 'Oz', 'O1', 'P7', 'T7', 'F7', 'Fp1', 'Fpz'];
    const ring = ringNames.map(u);
    const frontRow = ['F7', 'F3', 'Fz', 'F4', 'F8'].map(u);
    const backRow = ['P7', 'P3', 'Pz', 'P4', 'P8'].map(u);
    return { u, nz, inion, lpa, rpa, midline, coronal, ring, frontRow, backRow, tenTen: montageNames(m, 'all') };
  }, [m]);

  if (err) return <p className="demo-readout">Could not load the electrode positions: {err}</p>;
  if (!m || !geo) return <p className="demo-readout">Loading electrode positions…</p>;

  const placed = new Set(STEPS.slice(0, step + 1).flatMap((s) => s.add));
  const isNew = new Set(STEPS[step].add);
  const label = (n: string) => (old && OLD[n] ? OLD[n] : n);
  const pct = (a: Vec3, b: Vec3, text: string, dx = 10, dy = 4) => {
    const [x, y] = xy(slerp(a, b, 0.5));
    return (
      <text x={x + dx} y={y + dy} className="tick" textAnchor={dx < 0 ? 'end' : dx > 0 ? 'start' : 'middle'} style={{ fill: 'var(--c-decide)', fontWeight: 600, fontSize: 13 }}>
        {text}
      </text>
    );
  };
  const mid = geo.midline;
  const cor = geo.coronal;
  const showTen = step === 4;
  const dots = showTen ? geo.tenTen : [...placed];

  return (
    <div>
      <WrapSeg label="Step" options={STEPS.map((s, i) => ({ value: String(i), label: s.title }))} value={String(step)} onChange={(v) => setStep(Number(v))} />
      <p style={{ fontSize: '0.92rem', margin: '0.5rem 0' }}>{STEPS[step].text}</p>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.8rem 1.2rem', alignItems: 'flex-start' }}>
        <div style={{ flex: '1.7 1 320px', minWidth: 0 }}>
        <TopFrame W={W} R={R} ariaLabel={`Top view of the head, step ${step + 1} of the 10-20 construction`}>
          <path d={arcPath(mid, xy)} fill="none" stroke="var(--c-decide)" strokeWidth={1.6} strokeDasharray={step === 0 ? undefined : '5 4'} />
          {step >= 1 && <path d={arcPath(cor, xy)} fill="none" stroke="var(--c-decide)" strokeWidth={1.6} strokeDasharray={step === 1 ? undefined : '5 4'} />}
          {step >= 2 && <path d={arcPath(geo.ring, xy)} fill="none" stroke="var(--c-decide)" strokeWidth={1.6} strokeDasharray={step === 2 ? undefined : '5 4'} />}
          {step >= 3 && (
            <>
              <path d={arcPath(geo.frontRow, xy)} fill="none" stroke="var(--c-decide)" strokeWidth={1.2} strokeDasharray="5 4" />
              <path d={arcPath(geo.backRow, xy)} fill="none" stroke="var(--c-decide)" strokeWidth={1.2} strokeDasharray="5 4" />
            </>
          )}
          {step === 0 && (
            <>
              {pct(mid[0], mid[1], '10%')}
              {pct(mid[1], mid[2], '20%')}
              {pct(mid[2], mid[3], '20%')}
              {pct(mid[3], mid[4], '20%')}
              {pct(mid[4], mid[5], '20%')}
              {pct(mid[5], mid[6], '10%')}
            </>
          )}
          {step === 1 && (
            <>
              {pct(cor[0], cor[1], '10%', 0, 18)}
              {pct(cor[1], cor[2], '20%', 0, 18)}
              {pct(cor[2], cor[3], '20%', 0, 18)}
              {pct(cor[3], cor[4], '20%', 0, 18)}
              {pct(cor[4], cor[5], '20%', 0, 18)}
              {pct(cor[5], cor[6], '10%', 0, 18)}
            </>
          )}
          {step <= 1 &&
            (
              [
                [geo.nz, 'nasion'],
                [geo.inion, 'inion'],
                ...(step === 1 ? ([[geo.lpa, 'left ear'], [geo.rpa, 'right ear']] as [Vec3, string][]) : []),
              ] as [Vec3, string][]
            ).map(([p, t]) => {
              const [x, y] = xy(p);
              return (
                <g key={t}>
                  <rect x={x - 3.5} y={y - 3.5} width={7} height={7} fill="var(--c-decide)" />
                  {t.endsWith('ear') ? (
                    // The ears sit at the edge of the view: their names go above them on two lines, inwards.
                    <text x={x} y={y - 22} className="tick" textAnchor={t === 'left ear' ? 'start' : 'end'}>
                      <tspan x={x + (t === 'left ear' ? -4 : 4)}>{t.split(' ')[0]}</tspan>
                      <tspan x={x + (t === 'left ear' ? -4 : 4)} dy={12}>ear</tspan>
                    </text>
                  ) : (
                    <text x={x + 8} y={y + (t === 'nasion' ? -6 : 14)} className="tick">
                      {t}
                    </text>
                  )}
                </g>
              );
            })}
          {dots.map((n) => {
            const [x, y] = xy(geo.u(n));
            const classic = placed.has(n);
            const fresh = isNew.has(n);
            const landmark = n === 'Fpz' || n === 'Oz';
            const sel = n === picked;
            return (
              <g key={n} onClick={() => setPicked(n)} style={{ cursor: 'pointer' }}>
                <circle
                  cx={x}
                  cy={y}
                  r={showTen && !classic ? 4 : 6}
                  fill={landmark && step >= 3 ? 'var(--bg-elev)' : fresh ? 'var(--c-pitfall)' : classic ? 'var(--accent)' : 'var(--text-muted)'}
                  stroke={sel ? 'var(--text)' : landmark && step >= 3 ? 'var(--accent)' : 'var(--bg-elev)'}
                  strokeWidth={sel ? 2.2 : 1.4}
                />
                {(!showTen || classic || sel) && (
                  <text x={x} y={y - 9} className="tick" textAnchor="middle" style={{ fill: 'var(--text)', fontWeight: classic ? 600 : 400, fontSize: showTen && !classic ? 10 : 13 }}>
                    {label(n)}
                  </text>
                )}
                <title>{label(n)}</title>
              </g>
            );
          })}
        </TopFrame>
        </div>
        <div style={{ fontSize: '0.9rem', flex: '1 1 200px' }}>
          <Checkbox label="Old names (T3, T4, T5, T6)" checked={old} onChange={setOld} />
          <p className="demo-sub">Click an electrode</p>
          <p style={{ margin: '0.2rem 0 0.8rem' }}>{decode(picked)}</p>
          <p className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>placed at this step</span>
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>placed earlier</span>
            {showTen && <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>10-10 additions</span>}
          </p>
          <p className="demo-readout">
            <span>electrodes <b>{showTen ? geo.tenTen.length : [...placed].filter((n) => step < 3 || (n !== 'Fpz' && n !== 'Oz')).length}</b></span>
          </p>
          {old && (
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
              The 10-10 nomenclature renamed T3, T4, T5 and T6 to T7, T8, P7 and P8 so that every electrode on one
              front-to-back line shares a number.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
