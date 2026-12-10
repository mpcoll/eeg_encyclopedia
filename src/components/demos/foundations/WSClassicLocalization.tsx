/**
 * In the spirit of Cohen et al. (1990): localize one dipole from EEG and from MEG with the default
 * head model (skull 0.004 S/m), while the data come from a head whose skull conductivity may differ.
 * Each fit scans positions in the vertical plane through the source (1 mm grid) with the best
 * moment at each position (least squares), for 20 noise draws. As in mne.fit_dipole, fitted
 * positions must lie at least 5 mm inside the inner skull (r ≤ 7.6 cm).
 */
import { useEffect, useMemo, useState } from 'react';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadSection from './wsHeadSection';
import { ELEC_U, MEG_RADIUS } from './wsMaps';
import { localizationCode } from './code/whatEegSees';
import { FOUR_SHELL, HEAD_RADIUS, spherePotential, type BergParams, type Vec3 } from '../../../lib/dsp/sphereEEG';
import { sphereField } from '../../../lib/dsp/sphereMEG';
import { gaussian, rng } from '../../../lib/dsp/random';

const Q = 10e-9;
const N_DRAWS = 20;
/** Berg-Scherg fits from mne.make_sphere_model(head_radius=0.09, sigmas=(0.33, 1.0, σ_skull, 0.33)). */
const SKULLS: { key: string; sigma: number; label: string; berg: BergParams }[] = [
  { key: '80', sigma: 0.004, label: '1:80 (as assumed)', berg: FOUR_SHELL },
  { key: '50', sigma: 0.0066, label: '1:50', berg: { mu: [0.964558695729706, 0.7385176099700209, -0.1908109928010181], lambda: [0.44472552516080943, 2.314401893677881, -0.08721976484019188] } },
  { key: '30', sigma: 0.011, label: '1:30', berg: { mu: [0.9814314797229199, 0.8010553879233916, -0.07947440853582222], lambda: [0.4635906682946505, 2.5079201730051963, -0.14854607515664509] } },
  { key: '15', sigma: 0.022, label: '1:15', berg: { mu: [0.9999979999999999, 0.8750893510567155, -0.24666579564260552], lambda: [0.4344594685600767, 2.660107046144165, -0.15267122370898514] } },
];
/** Noise levels: SNR (RMS signal / RMS noise per sensor) of a tangential dipole 2.5 cm deep, in the assumed head. */
const SNRS = [2, 5, 10, 20];

const ELEC: Vec3[] = ELEC_U.map((u) => u.map((c) => c * HEAD_RADIUS) as Vec3);
const MEGP: Vec3[] = ELEC_U.map((u) => u.map((c) => c * MEG_RADIUS) as Vec3);
const avgRef = (v: Float64Array) => {
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  return v.map((x) => x - m);
};
const rms = (v: Float64Array) => Math.sqrt(v.reduce((a, b) => a + b * b, 0) / v.length);

interface Lead {
  pos: Vec3[];
  /** Per position: the three unit-dipole topographies and the inverse of their Gram matrix. */
  G: Float64Array[][];
  inv: number[][][];
}

function inv3(A: number[][]): number[][] {
  const [a, b, c] = A[0];
  const [d, e, f] = A[1];
  const [g, h, i] = A[2];
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  return [
    [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
    [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
    [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
  ];
}

let leads: { eeg: Lead; meg: Lead } | null = null;
function getLeads() {
  if (leads) return leads;
  const pos: Vec3[] = [];
  for (let x = -0.045; x <= 0.045 + 1e-9; x += 0.001) for (let z = 0.015; z <= 0.08 + 1e-9; z += 0.001) if (Math.hypot(x, z) <= 0.076 + 1e-9) pos.push([x, 0, z]);
  const build = (f: (p: Vec3, q: Vec3) => Float64Array): Lead => {
    const G = pos.map((p) => [0, 1, 2].map((k) => f(p, [k === 0 ? 1 : 0, k === 1 ? 1 : 0, k === 2 ? 1 : 0])));
    const inv = G.map((g) => {
      const A = [0, 1, 2].map((i) => [0, 1, 2].map((j) => g[i].reduce((s, v, e) => s + v * g[j][e], 0)));
      // Tiny ridge: MEG cannot see the radial component, so its Gram matrix is singular in a sphere.
      const tr = (A[0][0] + A[1][1] + A[2][2]) * 1e-6;
      for (let i = 0; i < 3; i++) A[i][i] += tr;
      return inv3(A);
    });
    return { pos, G, inv };
  };
  leads = {
    eeg: build((p, q) => avgRef(spherePotential(p, q, ELEC, FOUR_SHELL))),
    meg: build((p, q) => sphereField(p, q, MEGP, ELEC_U)),
  };
  return leads;
}

function fit(L: Lead, y: Float64Array): Vec3 {
  let best = Infinity;
  let bi = 0;
  for (let g = 0; g < L.pos.length; g++) {
    const G = L.G[g];
    const b = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      let s = 0;
      const gk = G[k];
      for (let e = 0; e < y.length; e++) s += gk[e] * y[e];
      b[k] = s;
    }
    const I = L.inv[g];
    let explained = 0;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) explained += b[i] * I[i][j] * b[j];
    const res = -explained;
    if (res < best) {
      best = res;
      bi = g;
    }
  }
  return L.pos[bi];
}

export default function WSClassicLocalization() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [skull, setSkull] = useState('30');
  const [depth, setDepth] = useState(3);
  const [ori, setOri] = useState(90);
  const [si, setSi] = useState(1);

  const sk = SKULLS.find((s) => s.key === skull)!;
  const snr = SNRS[si];
  // Fixed noise per modality: set by the reference source (tangential, 2.5 cm deep, assumed head).
  const noise = useMemo(() => {
    const p: Vec3 = [0, 0, 0.065];
    const q: Vec3 = [Q, 0, 0];
    return { eeg: rms(avgRef(spherePotential(p, q, ELEC, FOUR_SHELL))) / snr, meg: rms(sphereField(p, q, MEGP, ELEC_U)) / snr };
  }, [snr]);

  const res = useMemo(() => {
    if (!ready) return null;
    const L = getLeads();
    const t = (ori * Math.PI) / 180;
    const pos: Vec3 = [0, 0, 0.09 - depth / 100];
    const q: Vec3 = [Q * Math.sin(t), 0, Q * Math.cos(t)];
    const te = avgRef(spherePotential(pos, q, ELEC, sk.berg));
    const tm = sphereField(pos, q, MEGP, ELEC_U);
    const g = gaussian(rng(7));
    const fe: Vec3[] = [];
    const fm: Vec3[] = [];
    for (let i = 0; i < N_DRAWS; i++) {
      fe.push(fit(L.eeg, avgRef(te.map((v) => v + noise.eeg * g()))));
      fm.push(fit(L.meg, tm.map((v) => v + noise.meg * g())));
    }
    const err = (f: Vec3[]) => (f.reduce((s, p) => s + Math.hypot(p[0] - pos[0], p[2] - pos[2]), 0) / f.length) * 1000;
    const meanZ = (f: Vec3[]) => (f.reduce((s, p) => s + p[2], 0) / f.length - pos[2]) * 1000;
    return { pos, fe, fm, eErr: err(fe), mErr: err(fm), eDz: meanZ(fe), mDz: meanZ(fm), snrE: rms(te) / noise.eeg, snrM: rms(tm) / noise.meg };
  }, [ready, depth, ori, sk, noise]);

  const t = (ori * Math.PI) / 180;
  const controls = (
    <>
    <div className="demo-controls">
      <Segmented label="Real brain:skull conductivity ratio" value={skull} onChange={setSkull} options={SKULLS.map((s) => ({ value: s.key, label: s.label }))} />
    </div>
    <div className="demo-controls">
      <Slider label="Depth below the scalp" value={depth} min={1.5} max={6} step={0.1} format={(v) => v.toFixed(1)} unit="cm" onChange={setDepth} />
      <Slider label="Orientation (0° = radial, 90° = tangential)" value={ori} min={0} max={90} step={5} format={(v) => `${v}°`} onChange={setOri} />
      <Slider label="Noise (SNR of a tangential source 2.5 cm deep)" value={si} min={0} max={SNRS.length - 1} step={1} format={(i) => `${SNRS[i]}`} onChange={setSi} />
    </div>
    </>
  );
  const code = <CodeBlock code={localizationCode({ skull: sk.sigma, depth, ori, noiseEeg: noise.eeg, noiseMeg: noise.meg })} note="One noise draw, with MNE’s nonlinear dipole fit in three dimensions; the demo scans a 1 mm grid in the plane of the source for 20 draws." />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const sign = (v: number) => (v >= 0 ? `${fmt(v, 2)} mm too shallow` : `${fmt(-v, 2)} mm too deep`);
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <HeadSection
            width={380}
            view={{ x0: -0.05, x1: 0.05, z0: 0.02, z1: 0.095 }}
            arrowLength={22}
            arrows={[{ x: res.pos[0], z: res.pos[2], dx: Math.sin(t), dz: Math.cos(t), color: 'var(--text)' }]}
            dots={[...res.fe.map((p) => ({ x: p[0], z: p[2], color: 'var(--c-pitfall)' })), ...res.fm.map((p) => ({ x: p[0], z: p[2], color: 'var(--accent)' }))]}
          />
          <p className="demo-note" style={{ marginTop: 0 }}>
            Black arrow: the true dipole. Dots: fitted positions for {N_DRAWS} noise draws, <span style={{ color: 'var(--c-pitfall)' }}>EEG</span> and{' '}
            <span style={{ color: 'var(--accent)' }}>MEG</span>.
          </p>
        </div>
        <div>
          <div className="demo-readout">
            <span>
              EEG error <b>{fmt(res.eErr, 2)}</b> mm
            </span>
            <span>{sign(res.eDz)} on average</span>
          </div>
          <div className="demo-readout">
            <span>
              MEG error <b>{fmt(res.mErr, 2)}</b> mm
            </span>
            <span>{sign(res.mDz)} on average</span>
          </div>
          <p className="demo-note">
            SNR of this source: EEG {fmt(res.snrE, 2)}, MEG {fmt(res.snrM, 2)}. Both fits assume a brain:skull conductivity ratio of 1:80 (MNE’s default); the data come
            from a head with a ratio of {sk.label.split(' ')[0]}. Fits stay at least 5 mm inside the skull, as in MNE. 66 sensors each: the electrodes of a 64-channel cap plus two mastoids, and radial magnetometers 2 cm
            above them.
          </p>
        </div>
      </div>
      {code}
    </div>
  );
}
