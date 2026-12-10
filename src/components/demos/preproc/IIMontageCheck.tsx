/**
 * Does the montage make sense? Blink and horizontal-saccade topographies of a real ERP CORE
 * recording (participant 13), drawn with the correct electrode positions and with three common
 * errors: left and right swapped, front and back swapped, every channel given its neighbour's
 * position (an off-by-one between channel names and data).
 */
import { useEffect, useMemo, useState } from 'react';
import { loadErpcoreRaw, rereference, eogBipolar, ERPCORE_SCALP, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { roundHalfEven } from '../../../lib/dsp/resample';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { Segmented } from '../ui';
import HeadMap from '../foundations/HeadMap';
import CodeBlock from '../CodeBlock';
import { interpolate, maskedSpline } from './iiShared';
import { montageCode } from './code/importInspection';

export type IIMontage = 'correct' | 'mirror' | 'flip' | 'shift';
type Pattern = 'blink' | 'saccade';

/** Electrode directions under each montage error. */
export function montagePositions(u: Vec3[], m: IIMontage): Vec3[] {
  if (m === 'mirror') return u.map(([x, y, z]) => [-x, y, z]);
  if (m === 'flip') return u.map(([x, y, z]) => [x, -y, z]);
  if (m === 'shift') return u.map((_, i) => u[(i + 1) % u.length]);
  return u;
}

const meanIn = (x: Float64Array, fs: number, t: number, a: number, b: number) => {
  const i0 = roundHalfEven((t + a) * fs);
  const i1 = roundHalfEven((t + b) * fs);
  let s = 0;
  for (let i = i0; i < i1; i++) s += x[i];
  return s / (i1 - i0);
};

export default function IIMontageCheck() {
  const [raw, setRaw] = useState<ErpcoreRaw | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreRaw('typical').then(setRaw, (e) => setError(String(e?.message ?? e)));
  }, []);
  const [pattern, setPattern] = useState<Pattern>('blink');
  const [montage, setMontage] = useState<IIMontage>('correct');

  const maps = useMemo(() => {
    if (!raw || !raw.meta.notable) return null;
    const ch = raw.meta.channels;
    const fs = raw.meta.sfreq;
    const avg = rereference(raw.data, ch, 'average');
    const x = ERPCORE_SCALP.map((c) => avg[ch.indexOf(c)]);
    const { heog } = eogBipolar(raw.data, ch);
    const blinks = raw.meta.notable.blinks_s;
    const saccades = raw.meta.notable.horizontal_saccades.map((s) => s.time_s);
    const blink = x.map((xc) => blinks.reduce((s, t) => s + xc[roundHalfEven(t * fs)] - meanIn(xc, fs, t, -0.5, -0.3), 0) / blinks.length);
    const sacc = x.map((xc) => saccades.reduce((s, t) => s + meanIn(xc, fs, t, 0.05, 0.3) - meanIn(xc, fs, t, -0.3, -0.05), 0) / saccades.length);
    const step = saccades.reduce((s, t) => s + meanIn(heog, fs, t, 0.05, 0.3) - meanIn(heog, fs, t, -0.3, -0.05), 0) / saccades.length;
    return { blink, sacc, step, blinks, saccades };
  }, [raw]);

  const pos = useMemo(() => (raw?.meta.u ? montagePositions(raw.meta.u as Vec3[], montage) : null), [raw, montage]);
  const W = useMemo(() => (pos ? maskedSpline(pos) : null), [pos]);

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Pattern"
        options={[
          { value: 'blink', label: 'Blinks' },
          { value: 'saccade', label: 'Horizontal saccades' },
        ]}
        value={pattern}
        onChange={setPattern}
      />
      <Segmented
        label="Electrode positions"
        options={[
          { value: 'correct', label: 'Correct' },
          { value: 'mirror', label: 'Left–right swapped' },
          { value: 'flip', label: 'Front–back swapped' },
          { value: 'shift', label: 'Off by one' },
        ]}
        value={montage}
        onChange={setMontage}
      />
    </div>
  );
  const code = (
    <CodeBlock
      code={montageCode({ pattern, montage, blinks: maps?.blinks ?? [], saccades: maps?.saccades ?? [] })}
      note="Downloads participant 13’s raw ERP CORE recording from OSF (about 50 MB) and cuts the demo’s excerpt from it."
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!raw || !maps || !pos || !W)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the ERP CORE recording…</p>
      </div>
    );
  const u = raw.meta.u as Vec3[];
  const values = pattern === 'blink' ? maps.blink : maps.sacc;
  const iMax = values.indexOf(Math.max(...values));
  const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  // the correct electrode nearest to where the maximum is drawn
  let drawn = 0;
  u.forEach((e, k) => {
    if (dot(e, pos[iMax]) > dot(u[drawn], pos[iMax])) drawn = k;
  });
  const side = pos[iMax][0] < 0 ? 'left' : 'right';
  const eyes = maps.step > 0 ? 'left' : 'right';
  const vmax = Math.max(...values.map(Math.abs));
  const plausible = pattern === 'blink' ? ['FP1', 'FP2'].includes(ERPCORE_SCALP[drawn]) : side === eyes && pos[iMax][1] > 0;
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <HeadMap
          values={interpolate(W, values)}
          vmax={vmax}
          unit="µV"
          title={pattern === 'blink' ? `Blinks (${maps.blinks.length}), average reference` : `Horizontal saccades (${maps.saccades.length}): after − before`}
          electrodes={ERPCORE_SCALP.map((name, i) => ({ u: pos[i], name, label: true, highlight: i === iMax }))}
        />
      </div>
      <div className="demo-readout">
        <span>
          largest value: <b>{ERPCORE_SCALP[iMax]}</b> ({values[iMax].toFixed(0)} µV), drawn at the position of <b>{ERPCORE_SCALP[drawn]}</b>, on the {side}
        </span>
        {pattern === 'saccade' && (
          <span>
            the bipolar HEOG (left − right) changes by <b>{maps.step.toFixed(0)} µV</b>: the eyes moved {eyes}, so the positive pole should be on the {eyes}, at the
            front
          </span>
        )}
        <span>
          verdict: <b>{plausible ? 'plausible' : 'impossible for this pattern'}</b>
          {pattern === 'blink' ? ' (a blink is largest at FP1 and FP2)' : ''}
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE P3 task, participant 13, 150 s. Blinks: the potential at each blink peak found in the vertical EOG, minus the mean 0.5 to 0.3 s before it.
        Saccades: the mean 50–300 ms after each saccade found in the horizontal EOG minus the mean 300–50 ms before. Labels show where each channel is drawn.
      </p>
      {code}
    </div>
  );
}
