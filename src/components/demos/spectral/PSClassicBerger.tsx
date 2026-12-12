/**
 * Berger's alpha blocking in modern data: raw occipital EEG with eyes closed and open, the group
 * spectra (Welch) and each participant's change in alpha power. Real data: resting-state runs of the
 * PhysioNet EEG Motor Movement/Imagery dataset, 20 participants. Not Berger's recordings.
 */
import { useMemo, useState } from "react";
import { welch } from "../../../lib/dsp/spectrum";
import { bandMeanHalfOpen } from "../../../lib/dsp/psExtras";
import { type RestCondition } from "../../../lib/data/eegbciRest";
import { useEegbciRest } from "../../../lib/data/useEegbciRest";
import { LinePlot, Segmented, Slider, fmt } from "../ui";
import CodeBlock from "../CodeBlock";
import { bergerCode } from "./code/powerSpectra";

const ALPHA: [number, number] = [8, 13]; // COBIDAS MEEG alpha: 8 to <13 Hz
const TRACE: [number, number] = [10, 14]; // s shown of the raw recordings
const CONDS: RestCondition[] = ["closed", "open"];

export default function PSClassicBerger() {
  const [subject, setSubject] = useState(1);
  const [channel, setChannel] = useState("O1");

  // Only the files of the electrodes shown are fetched: O1 and O2 for the spectra, and the chosen
  // electrode for the raw traces (while another loads, the last one stays, dimmed).
  const occ = useEegbciRest(["O1", "O2"]);
  const raw = useEegbciRest([channel]);
  const error = occ.error ?? raw.error;
  const shownCh = raw.channels?.[0] ?? channel;

  // Group spectra and alpha ratios (mean of O1 and O2), computed once.
  const group = useMemo(() => {
    const data = occ.data;
    if (!data) return null;
    const sfreq = data.meta.sfreq;
    const n = Math.round(2 * sfreq);
    const opts = {
      nFft: n,
      nPerSeg: n,
      nOverlap: n / 2,
      window: "hann" as const,
      fmin: 1,
      fmax: 40,
    };
    let freqs: number[] = [];
    const grand: Record<RestCondition, number[]> = { open: [], closed: [] };
    const ratios: number[] = [];
    data.meta.subjects.forEach((_, s) => {
      const alpha: Record<string, number> = {};
      for (const cond of CONDS) {
        const a = welch(data.data[cond][s].O1, sfreq, opts);
        const b = welch(data.data[cond][s].O2, sfreq, opts);
        const p = Array.from(a.psd, (v, k) => (v + b.psd[k]) / 2);
        freqs = Array.from(a.freqs);
        if (!grand[cond].length) grand[cond] = p.map(() => 0);
        p.forEach((v, k) => (grand[cond][k] += v / data.meta.subjects.length));
        alpha[cond] = bandMeanHalfOpen(freqs, p, ALPHA);
      }
      ratios.push(alpha.closed / alpha.open);
    });
    const sorted = [...ratios].sort((a, b) => a - b);
    const median = (sorted[9] + sorted[10]) / 2;
    return {
      freqs,
      grand,
      ratios,
      median,
      nUp: ratios.filter((r) => r > 1).length,
    };
  }, [occ.data]);

  const trace = useMemo(() => {
    const data = raw.data;
    if (!data) return null;
    const sfreq = data.meta.sfreq;
    const i0 = Math.round(TRACE[0] * sfreq);
    const i1 = Math.round(TRACE[1] * sfreq);
    const t = Array.from({ length: i1 - i0 }, (_, i) => TRACE[0] + i / sfreq);
    const get = (c: RestCondition) =>
      Array.from(data.data[c][subject - 1][shownCh].slice(i0, i1));
    const closed = get("closed");
    const open = get("open");
    const lim =
      Math.ceil(Math.max(...closed.map(Math.abs), ...open.map(Math.abs)) / 10) *
      10;
    return { t, closed, open, lim };
  }, [raw.data, subject, shownCh]);

  const code = <CodeBlock code={bergerCode({ subject, channel })} />;
  if (error)
    return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!group || !trace)
    return (
      <div>
        <p className="demo-readout">Loading the data…</p>
        {code}
      </div>
    );

  const O = "var(--accent)";
  const C = "var(--c-pitfall)";
  const db = (v: number[]) => v.map((p) => 10 * Math.log10(p));
  const ratioDb = group.ratios.map((r) => 10 * Math.log10(r));
  const sel = group.ratios[subject - 1];
  return (
    <div>
      <div className="demo-controls">
        <Slider
          label="Participant"
          value={subject}
          min={1}
          max={20}
          step={1}
          onChange={setSubject}
        />
        <Segmented<string>
          label="Electrode (raw traces)"
          value={channel}
          onChange={setChannel}
          options={["O1", "O2", "Pz", "Cz", "F3", "F4"].map((c) => ({
            value: c,
            label: c,
          }))}
        />
      </div>
      <div style={{ opacity: raw.busy ? 0.6 : 1, transition: "opacity 0.15s" }} aria-busy={raw.busy}>
        <div className="demo-panel-title">
          Four seconds of raw EEG at {shownCh}, participant {subject}
        </div>
        <LinePlot
          x={trace.t}
          height={120}
          yLabel="µV"
          yDomain={[-trace.lim, trace.lim]}
          series={[{ y: trace.closed, color: C }]}
          title="Eyes closed"
        />
        <LinePlot
          x={trace.t}
          height={140}
          xLabel="Time (s)"
          yLabel="µV"
          yDomain={[-trace.lim, trace.lim]}
          series={[{ y: trace.open, color: O }]}
          title="Eyes open"
        />
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">
            Occipital spectrum, average of 20
          </div>
          <LinePlot
            x={group.freqs}
            width={400}
            height={260}
            xLabel="Frequency (Hz)"
            yLabel="dB re 1 µV²/Hz"
            spans={[
              {
                x0: ALPHA[0],
                x1: ALPHA[1],
                label: "alpha",
                color: "var(--text-muted)",
              },
            ]}
            yDomain={(() => {
              const v = [
                ...db(group.grand.open),
                ...db(group.grand.closed),
              ].filter(Number.isFinite);
              return [
                Math.floor(Math.min(...v)) - 2,
                Math.ceil(Math.max(...v)) + 2,
              ] as [number, number];
            })()}
            series={[
              { y: db(group.grand.open), color: O },
              { y: db(group.grand.closed), color: C },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ["--sw" as string]: O }}>eyes open</span>
            <span style={{ ["--sw" as string]: C }}>eyes closed</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">
            Alpha power, eyes closed vs open, per participant
          </div>
          <LinePlot
            x={[0.5, 20.5]}
            width={400}
            height={260}
            xLabel="Participant"
            yLabel="dB (closed re open)"
            yDomain={[
              -5,
              Math.max(20, Math.ceil(Math.max(...ratioDb) / 5) * 5),
            ]}
            series={[{ y: [0, 0], color: "var(--text-muted)", dashed: true }]}
            dots={ratioDb.map((v, i) => ({
              x: i + 1,
              y: v,
              color: i === subject - 1 ? C : "var(--accent)",
            }))}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          participant {subject}: alpha power ×<b>{fmt(sel, 2)}</b> with eyes
          closed ({fmt(10 * Math.log10(sel), 2)} dB)
        </span>
        <span>
          median of 20: ×<b>{fmt(group.median, 2)}</b>; higher with eyes closed
          in <b>{group.nUp}</b> of 20
        </span>
      </div>
      {code}
    </div>
  );
}
