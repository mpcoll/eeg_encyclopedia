/**
 * Frequency resolution, zero-padding and spectral leakage: the windowed periodogram of a strong
 * sinusoid and a weaker one nearby, for different data lengths, windows and amounts of zero-padding.
 */
import { useMemo, useState } from "react";
import { getWindow } from "../../../lib/dsp/spectrum";
import { paddedPeriodogram } from "../../../lib/dsp/psExtras";
import { LinePlot, Segmented, Slider, fmt } from "../ui";
import CodeBlock from "../CodeBlock";
import { leakageCode } from "./code/powerSpectra";

const SFREQ = 200;
const F1 = 10.3;
const DURS = [0.5, 1, 2, 4];
const PADS = [1, 2, 4, 8];
const FMAX = 25;
type Win = "boxcar" | "hann" | "hamming" | "blackman";

export default function PSLeakage() {
  const [durIdx, setDurIdx] = useState(2);
  const [win, setWin] = useState<Win>("boxcar");
  const [padIdx, setPadIdx] = useState(0);
  const [f2, setF2] = useState(12);
  const [a2db, setA2db] = useState(-40);
  const dur = DURS[durIdx];
  const pad = PADS[padIdx];

  const res = useMemo(() => {
    const n = Math.round(dur * SFREQ);
    const a2 = 10 ** (a2db / 20);
    const t = Array.from({ length: n }, (_, i) => i / SFREQ);
    const x = t.map(
      (s) =>
        Math.sin(2 * Math.PI * F1 * s) + a2 * Math.sin(2 * Math.PI * f2 * s),
    );
    const w = getWindow(win, n);
    const { freqs, psd } = paddedPeriodogram(x, SFREQ, win, n * pad);
    const keep = Array.from(freqs)
      .map((f, i) => (f > 0 && f <= FMAX ? i : -1))
      .filter((i) => i >= 0);
    const peak = Math.max(...keep.map((i) => psd[i]));
    const db = keep.map((i) => 10 * Math.log10(Math.max(psd[i], 1e-30) / peak));
    // The unpadded DFT bins (every 1/T Hz) lie on the padded curve.
    const bins = keep
      .filter((i) => i % pad === 0)
      .map((i) => ({
        x: freqs[i],
        y: 10 * Math.log10(Math.max(psd[i], 1e-30) / peak),
      }));
    // Level of the spectrum at the weak component's frequency, and the deepest dip between the two.
    const near = (f: number) =>
      keep.reduce(
        (b, i) => (Math.abs(freqs[i] - f) < Math.abs(freqs[b] - f) ? i : b),
        keep[0],
      );
    return {
      t,
      xw: x.map((v, i) => v * w[i]),
      x,
      freqs: keep.map((i) => freqs[i]),
      db,
      bins: pad > 1 ? bins : [],
      atF2: 10 * Math.log10(Math.max(psd[near(f2)], 1e-30) / peak),
    };
  }, [dur, win, pad, f2, a2db]);

  const A = "var(--accent)";
  return (
    <div>
      <div className="demo-controls">
        <Slider
          label="Data length T"
          value={durIdx}
          min={0}
          max={DURS.length - 1}
          step={1}
          format={(i) => `${DURS[i]} s`}
          onChange={setDurIdx}
        />
        <Slider
          label="Zero-padding"
          value={padIdx}
          min={0}
          max={PADS.length - 1}
          step={1}
          format={(i) => `× ${PADS[i]}`}
          onChange={setPadIdx}
        />
      </div>
      <div className="demo-controls">
        <Segmented<Win>
          label="Window"
          value={win}
          onChange={setWin}
          options={[
            { value: "boxcar", label: "Rectangular" },
            { value: "hann", label: "Hann" },
            { value: "hamming", label: "Hamming" },
            { value: "blackman", label: "Blackman" },
          ]}
        />
      </div>
      <div className="demo-controls">
        <Slider
          label="Second sinusoid frequency"
          value={f2}
          min={10.5}
          max={20}
          step={0.1}
          unit="Hz"
          onChange={setF2}
        />
        <Slider
          label="Second sinusoid amplitude"
          value={a2db}
          min={-80}
          max={0}
          step={5}
          unit="dB"
          onChange={setA2db}
        />
      </div>
      <div className="demo-panel-title">The data, multiplied by the window</div>
      <LinePlot
        x={res.t}
        height={130}
        xLabel="Time (s)"
        yDomain={[
          -1.15 * (1 + 10 ** (a2db / 20)),
          1.15 * (1 + 10 ** (a2db / 20)),
        ]}
        series={[
          { y: res.x, color: "var(--border)" },
          { y: res.xw, color: A },
        ]}
      />
      <div className="demo-panel-title">
        Periodogram (dB re the peak): f₁ = {F1} Hz at amplitude 1, f₂ ={" "}
        {fmt(f2, 2)} Hz at {a2db} dB
      </div>
      <LinePlot
        x={res.freqs}
        xDomain={[0, FMAX]}
        height={260}
        xLabel="Frequency (Hz)"
        yLabel="dB"
        yDomain={[-100, 5]}
        vlines={[
          { x: F1, label: "f₁" },
          { x: f2, label: "f₂", color: "var(--c-pitfall)" },
        ]}
        series={[{ y: res.db, color: A }]}
        dots={res.bins.map((b) => ({ ...b, color: "var(--text-muted)" }))}
      />
      <div className="demo-readout">
        <span>
          resolution 1/T <b>{fmt(1 / dur, 2)}</b> Hz
        </span>
        <span>
          bin spacing <b>{fmt(1 / (dur * pad), 2)}</b> Hz
        </span>
        <span>
          spectrum at {fmt(f2, 2)} Hz <b>{Math.round(res.atF2)}</b> dB (the
          sinusoid alone: {a2db} dB)
        </span>
      </div>
      {pad > 1 && (
        <p className="demo-note">
          Grey dots: the bins without zero-padding, every 1/T Hz. Padding adds
          points between them, on the same curve.
        </p>
      )}
      <CodeBlock
        code={leakageCode({ dur, window: win, pad, f2, a2db }, SFREQ, F1)}
      />
    </div>
  );
}
