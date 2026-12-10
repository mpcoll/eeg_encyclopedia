/**
 * Filter designer: MNE's default FIR or a Butterworth IIR, high-pass, low-pass or notch,
 * zero-phase or causal. Shows the magnitude response (as applied: forward-backward IIR filters
 * count twice) and the step response, with MNE's filter length and cutoffs.
 */
import { useEffect, useMemo, useState } from 'react';
import {
  sosResponse,
  sosImpulse,
  sosfiltfiltNoPad,
  estimateRingingSamples,
  mneNotch,
  minimumPhase,
  groupDelay,
  firResponse,
  db,
} from '../../../lib/dsp/filterDesign';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { build, SFREQ, thin, type FilterSpec } from './flShared';
import { designerCode } from './code/filtering';

type Kind = 'highpass' | 'lowpass' | 'notch';
const HP = [0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 5];
const LP = [10, 15, 20, 30, 40, 70];
const TRANS = [0.25, 0.5, 1, 2];

export default function FLDesigner() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [kind, setKind] = useState<Kind>('highpass');
  const [design, setDesign] = useState<'fir' | 'iir'>('fir');
  const [phase, setPhase] = useState<'zero' | 'causal'>('zero');
  const [hpIdx, setHpIdx] = useState(5); // 1 Hz
  const [lpIdx, setLpIdx] = useState(3); // 30 Hz
  const [line, setLine] = useState<'50' | '60'>('60');
  const [trIdx, setTrIdx] = useState(2);
  const [order, setOrder] = useState(4);

  const cutoff = kind === 'highpass' ? HP[hpIdx] : LP[lpIdx];
  // transition-band factors that MNE accepts: a high-pass stop edge cannot go below 0 Hz,
  // a low-pass stop edge cannot exceed Nyquist
  const autoTr = kind === 'highpass' ? Math.min(Math.max(0.25 * cutoff, 2), cutoff) : Math.min(Math.max(0.25 * cutoff, 2), SFREQ / 2 - cutoff);
  const maxTr = kind === 'highpass' ? cutoff : SFREQ / 2 - cutoff;
  const trFactor = TRANS[trIdx];
  const trans = Math.min(autoTr * trFactor, maxTr);

  const spec: FilterSpec = useMemo(
    () => ({
      lFreq: kind === 'highpass' ? cutoff : null,
      hFreq: kind === 'lowpass' ? cutoff : null,
      design,
      phase,
      order,
      lTrans: kind === 'highpass' && trFactor !== 1 ? trans : 'auto',
      hTrans: kind === 'lowpass' && trFactor !== 1 ? trans : 'auto',
    }),
    [kind, cutoff, design, phase, order, trFactor, trans],
  );

  const res = useMemo(() => {
    if (!ready) return null;
    const isFir = design === 'fir' || kind === 'notch';
    let h: Float64Array | undefined;
    let n = 0;
    let firInfo: { lCutoff: number | null; hCutoff: number | null; lStop: number | null; hStop: number | null; passEdges: string } | null = null;
    let sos;
    if (kind === 'notch') {
      const d = mneNotch(SFREQ, [Number(line)]);
      h = phase === 'causal' ? minimumPhase(d.h) : d.h;
      n = d.n;
    } else if (isFir) {
      const b = build(spec);
      h = b.h!;
      n = b.fir!.n;
      firInfo = { lCutoff: b.fir!.lCutoff, hCutoff: b.fir!.hCutoff, lStop: b.fir!.lStop, hStop: b.fir!.hStop, passEdges: '' };
    } else {
      sos = build(spec).sos!;
    }

    // magnitude response on a grid
    const xLog = kind === 'highpass';
    const fmin = kind === 'highpass' ? Math.min(cutoff / 20, 0.01) : kind === 'notch' ? Number(line) - 15 : 0;
    const fmax = kind === 'highpass' ? Math.max(cutoff * 20, 50) : kind === 'notch' ? Number(line) + 15 : SFREQ / 2;
    const grid = Array.from({ length: 600 }, (_, i) =>
      xLog ? fmin * (fmax / fmin) ** (i / 599) : fmin + ((fmax - fmin) * i) / 599,
    );
    let magDb: number[];
    let gd: number[] = [];
    let respAt: (f: number) => number;
    if (h) {
      const r = firResponse(h, grid, SFREQ);
      // zero-phase FIR: one pass, magnitude as designed
      magDb = r.mag.map((m) => db(m, -120));
      gd = phase === 'causal' ? groupDelay(r) : grid.map(() => 0);
      const hh = h;
      respAt = (f) => firResponse(hh, [f], SFREQ).mag[0];
    } else {
      const r = sosResponse(sos!, grid, SFREQ);
      const pow = phase === 'zero' ? 2 : 1; // forward-backward squares the magnitude
      magDb = r.mag.map((m) => db(m ** pow, -120));
      gd = phase === 'causal' ? groupDelay(r) : grid.map(() => 0);
      const s = sos!;
      respAt = (f) => sosResponse(s, [f], SFREQ).mag[0] ** pow;
    }

    // step response of the filter as applied
    let tStep: number[];
    let step: number[];
    if (h) {
      const N = h.length;
      const half = phase === 'zero' ? (N - 1) / 2 : 0;
      const pad = Math.round(N * 0.1) + 5;
      tStep = [];
      step = [];
      let acc = 0;
      for (let i = -pad; i < N + pad; i++) {
        if (i >= 0 && i < N) acc += h[i];
        tStep.push((i - half) / SFREQ);
        step.push(acc);
      }
    } else {
      const tail = Math.min(estimateRingingSamples(sos!), 200000);
      if (phase === 'zero') {
        const L = 2 * tail + 1;
        const x = new Float64Array(L);
        x[tail] = 1;
        const imp = sosfiltfiltNoPad(sos!, x);
        tStep = [];
        step = [];
        let acc = 0;
        for (let i = 0; i < L; i++) {
          acc += imp[i];
          tStep.push((i - tail) / SFREQ);
          step.push(acc);
        }
      } else {
        const pad = Math.round(tail * 0.1) + 5;
        const imp = sosImpulse(sos!, tail);
        tStep = [];
        step = [];
        let acc = 0;
        for (let i = -pad; i < tail; i++) {
          if (i >= 0) acc += imp[i];
          tStep.push(i / SFREQ);
          step.push(acc);
        }
      }
    }
    // how early the output moves before a step at t = 0 (non-causal smearing)
    const finalV = step[step.length - 1];
    const startV = 0;
    const size = 1;
    let early = NaN;
    for (let i = 0; i < tStep.length; i++)
      if (tStep[i] < 0 && Math.abs(step[i] - startV) > 0.01 * size) {
        early = tStep[i];
        break;
      }
    let at0 = 0;
    for (let i = 0; i < tStep.length; i++) if (tStep[i] < 0) at0 = step[i];
    // stop-band attenuation (FIR: worst case in the stop band; IIR: one octave beyond the cutoff)
    let atten: { v: number; label: string };
    if (kind === 'notch') atten = { v: -db(respAt(Number(line))), label: `at ${line} Hz` };
    else if (firInfo && kind === 'highpass' && firInfo.lStop! <= 0) {
      // MNE's auto transition band reaches 0 Hz: the stop band is DC alone, so report a point in the transition band
      atten = { v: -db(respAt(cutoff / 4)), label: `at ${fmt(cutoff / 4, 3)} Hz (the stop band shrinks to 0 Hz)` };
    } else if (firInfo) {
      const stopF: number[] = [];
      if (kind === 'highpass') for (let i = 0; i <= 200; i++) stopF.push((firInfo.lStop! * i) / 200);
      else for (let i = 0; i <= 200; i++) stopF.push(firInfo.hStop! + ((SFREQ / 2 - firInfo.hStop!) * i) / 200);
      const r = firResponse(h!, stopF, SFREQ);
      atten = { v: -db(Math.max(...r.mag)), label: kind === 'highpass' ? `below ${fmt(firInfo.lStop!, 3)} Hz` : `above ${fmt(firInfo.hStop!, 3)} Hz` };
    } else {
      const f = kind === 'highpass' ? cutoff / 2 : Math.min(cutoff * 2, SFREQ / 2 - 0.5);
      atten = { v: -db(respAt(f)), label: `at ${fmt(f, 3)} Hz (one octave)` };
    }
    const fDelay = kind === 'lowpass' ? 5 : kind === 'notch' ? 10 : Math.max(5, cutoff * 4);
    const delayMs = phase === 'zero' ? 0 : (h ? groupDelay(firResponse(h, [fDelay - 0.05, fDelay, fDelay + 0.05], SFREQ))[1] : groupDelay(sosResponse(sos!, [fDelay - 0.05, fDelay, fDelay + 0.05], SFREQ))[1]) * 1000;
    const cutDb = -6;
    return {
      grid,
      magDb,
      gd,
      xLog,
      fmin,
      fmax,
      tStep: thin(tStep, 1600),
      step: thin(step, 1600),
      n,
      firInfo,
      early,
      at0,
      finalV,
      atten,
      fDelay,
      delayMs,
      ringing: sos ? estimateRingingSamples(sos) / SFREQ : NaN,
      cutDb,
    };
  }, [ready, spec, kind, line, phase, cutoff, design]);

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Filter"
        value={kind}
        onChange={(k) => {
          setKind(k);
          setTrIdx(2);
        }}
        options={[
          { value: 'highpass', label: 'High-pass' },
          { value: 'lowpass', label: 'Low-pass' },
          { value: 'notch', label: 'Notch' },
        ]}
      />
      {kind !== 'notch' && (
        <Segmented
          label="Design"
          value={design}
          onChange={setDesign}
          options={[
            { value: 'fir', label: 'FIR (MNE default)' },
            { value: 'iir', label: 'Butterworth (IIR)' },
          ]}
        />
      )}
      <Segmented
        label="Phase"
        value={phase}
        onChange={setPhase}
        options={[
          { value: 'zero', label: 'Zero-phase' },
          { value: 'causal', label: 'Causal' },
        ]}
      />
      {kind === 'highpass' && <Slider label="Cutoff (passband edge)" value={hpIdx} min={0} max={HP.length - 1} format={(i) => `${HP[i]} Hz`} onChange={setHpIdx} />}
      {kind === 'lowpass' && <Slider label="Cutoff (passband edge)" value={lpIdx} min={0} max={LP.length - 1} format={(i) => `${LP[i]} Hz`} onChange={setLpIdx} />}
      {kind === 'notch' && (
        <Segmented
          label="Line frequency"
          value={line}
          onChange={setLine}
          options={[
            { value: '50', label: '50 Hz' },
            { value: '60', label: '60 Hz' },
          ]}
        />
      )}
      {kind !== 'notch' && design === 'fir' && (
        <Slider
          label="Transition bandwidth"
          value={trIdx}
          min={0}
          max={TRANS.length - 1}
          format={(i) => {
            const v = Math.min(autoTr * TRANS[i], maxTr);
            return `${fmt(v, 3)} Hz${TRANS[i] === 1 ? ' (auto)' : v < autoTr * TRANS[i] ? ' (max)' : ''}`;
          }}
          onChange={setTrIdx}
        />
      )}
      {kind !== 'notch' && design === 'iir' && <Slider label="Order (per pass)" value={order} min={1} max={8} onChange={setOrder} />}
    </div>
  );
  const code = <CodeBlock code={designerCode({ kind, spec, notchFreq: Number(line) }, SFREQ)} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const isFir = design === 'fir' || kind === 'notch';
  const vl: { x: number; label?: string }[] = [];
  if (kind === 'notch') vl.push({ x: Number(line), label: `${line} Hz` });
  else vl.push({ x: cutoff, label: 'edge' });
  const minus6 = res.grid.map(() => res.cutDb);
  const tAbs = Math.max(...res.tStep.map(Math.abs));
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Magnitude response, as applied</div>
          <LinePlot
            x={res.grid}
            xLog={res.xLog}
            xDomain={[res.fmin, res.fmax]}
            yDomain={[-80, 5]}
            width={400}
            height={250}
            xLabel="Frequency (Hz)"
            yLabel="Gain (dB)"
            vlines={vl}
            series={[
              { y: res.magDb, color: 'var(--accent)' },
              { y: minus6, color: 'var(--text-muted)', dashed: true },
            ]}
          />
          <p className="demo-note">Dashed: −6 dB, where MNE puts the cutoff of a zero-phase filter.</p>
        </div>
        <div>
          <div className="demo-panel-title">Step response (input steps from 0 to 1 at t = 0)</div>
          <LinePlot
            x={res.tStep}
            xDomain={[res.tStep[0], res.tStep[res.tStep.length - 1]]}
            yDomain={kind === 'lowpass' ? [-0.2, 1.2] : [-0.7, 1.1]}
            width={400}
            height={250}
            xLabel="Time (s)"
            vlines={[{ x: 0 }]}
            series={[{ y: res.step, color: 'var(--c-pitfall)' }]}
          />
          <p className="demo-note">Time axis spans {fmt(tAbs, 3)} s{phase === 'zero' ? ' on each side of the step' : ' after the step'}.</p>
        </div>
      </div>
      <div className="demo-readout">
        {isFir ? (
          <span>
            length <b>{res.n}</b> samples (<b>{fmt(res.n / SFREQ, 3)}</b> s)
          </span>
        ) : (
          <span>
            order <b>{order * (phase === 'zero' ? 2 : 1)}</b>
            {phase === 'zero' ? ' (forward and backward)' : ''}, rings for ≈ <b>{fmt(res.ringing, 2)}</b> s
          </span>
        )}
        {res.firInfo && (
          <span>
            −6 dB at <b>{fmt((res.firInfo.lCutoff ?? res.firInfo.hCutoff)!, 3)}</b> Hz, stop band from <b>{fmt((res.firInfo.lStop ?? res.firInfo.hStop)!, 3)}</b> Hz
          </span>
        )}
        {!isFir && (
          <span>
            {phase === 'zero' ? '−6 dB' : '−3 dB'} at <b>{cutoff}</b> Hz
          </span>
        )}
        <span>
          attenuation <b>{fmt(res.atten.v, 2)}</b> dB {res.atten.label}
        </span>
        <span>
          delay at {fmt(res.fDelay, 3)} Hz: <b>{fmt(res.delayMs, 2)}</b> ms
        </span>
        {phase === 'zero' ? (
          <span>
            output moves <b>{Number.isFinite(res.early) ? fmt(-res.early, 3) : '0'}</b> s before the step; at t = 0⁻ it is at <b>{fmt(100 * res.at0, 2)}</b>%
          </span>
        ) : (
          <span>
            output before the step: <b>0</b>
          </span>
        )}
      </div>
      {code}
    </div>
  );
}
