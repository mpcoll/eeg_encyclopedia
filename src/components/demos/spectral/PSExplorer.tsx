/**
 * Power spectrum explorer on real resting-state EEG (eyes open and closed, PhysioNet EEG Motor
 * Movement/Imagery dataset, 20 participants): periodogram, Welch or multitaper, with their settings.
 */
import { useMemo, useState } from "react";
import {
  multitaper,
  periodogram,
  welch,
  type PSD,
} from "../../../lib/dsp/spectrum";
import { type RestCondition } from "../../../lib/data/eegbciRest";
import { useEegbciRest } from "../../../lib/data/useEegbciRest";
import { bandMeanHalfOpen, bandSum } from "../../../lib/dsp/psExtras";
import { Checkbox, LinePlot, Segmented, Slider, fmt } from "../ui";
import CodeBlock from "../CodeBlock";
import {
  explorerCode,
  type PSMethod,
  type PSWindow,
} from "./code/powerSpectra";

const SEGMENTS = [0.25, 0.5, 1, 2, 4, 8];
const BANDWIDTHS: (number | null)[] = [null, 0.25, 0.5, 1, 2];
const ALPHA: [number, number] = [8, 13]; // COBIDAS MEEG alpha: 8 to <13 Hz
const TOTAL: [number, number] = [1, 40]; // 1 to 40 Hz inclusive, for relative power

type Who = "all" | "one";

export default function PSExplorer() {
  const [method, setMethod] = useState<PSMethod>("welch");
  const [who, setWho] = useState<Who>("all");
  const [subject, setSubject] = useState(1);
  const [channel, setChannel] = useState("O1");
  const [segIdx, setSegIdx] = useState(3);
  const [overlap, setOverlap] = useState(0.5);
  const [win, setWin] = useState<PSWindow>("hann");
  const [avg, setAvg] = useState<"mean" | "median">("mean");
  const [pgWin, setPgWin] = useState<PSWindow>("boxcar");
  const [bwIdx, setBwIdx] = useState(0);
  const [scale, setScale] = useState<"db" | "linear">("db");
  const [xLog, setXLog] = useState(false);
  const [fmax, setFmax] = useState(45);

  // Only the chosen electrode's file is fetched; while another loads, the last one stays (dimmed).
  const rest = useEegbciRest([channel]);
  const data = rest.data;
  const error = rest.error;
  const shownCh = rest.channels?.[0] ?? channel;

  const segSec = SEGMENTS[segIdx];
  const bandwidth = BANDWIDTHS[bwIdx];
  // Averaging 40 multitaper spectra with many tapers is too slow in a browser: one participant only.
  const effWho: Who = method === "multitaper" ? "one" : who;

  const res = useMemo(() => {
    if (!data) return null;
    const sfreq = data.meta.sfreq;
    const idx =
      effWho === "all" ? data.meta.subjects.map((_, i) => i) : [subject - 1];
    let info = { nAvg: 0, binHz: 0, resHz: 0, nTapers: 0 };
    const spec = (x: Float64Array): PSD => {
      if (method === "welch") {
        const n = Math.round(segSec * sfreq);
        const r = welch(x, sfreq, {
          nFft: n,
          nPerSeg: n,
          nOverlap: Math.round(n * overlap),
          window: win,
          average: avg,
          fmin: 0.5,
          fmax,
        });
        info = {
          nAvg: r.nSegments,
          binHz: sfreq / n,
          resHz: 1 / segSec,
          nTapers: 0,
        };
        return r;
      }
      if (method === "periodogram") {
        const r = periodogram(x, sfreq, { window: pgWin, fmin: 0.5, fmax });
        info = {
          nAvg: 1,
          binHz: sfreq / x.length,
          resHz: sfreq / x.length,
          nTapers: 0,
        };
        return r;
      }
      const r = multitaper(x, sfreq, {
        bandwidth: bandwidth ?? undefined,
        fmin: 0.5,
        fmax,
      });
      info = {
        nAvg: r.nTapers,
        binHz: sfreq / x.length,
        resHz: r.bandwidthHz,
        nTapers: r.nTapers,
      };
      return r;
    };
    const out = {} as Record<RestCondition, { freqs: number[]; psd: number[] }>;
    for (const cond of ["open", "closed"] as RestCondition[]) {
      let freqs: Float64Array | null = null;
      let acc: Float64Array | null = null;
      for (const s of idx) {
        const r = spec(data.data[cond][s][shownCh]);
        freqs = r.freqs;
        if (!acc) acc = new Float64Array(r.psd.length);
        for (let k = 0; k < acc.length; k++) acc[k] += r.psd[k] / idx.length;
      }
      out[cond] = { freqs: Array.from(freqs!), psd: Array.from(acc!) };
    }
    const a = (c: RestCondition) => bandMeanHalfOpen(out[c].freqs, out[c].psd, ALPHA);
    const rel = (c: RestCondition) => bandSum(out[c].freqs, out[c].psd, ALPHA) / bandSum(out[c].freqs, out[c].psd, TOTAL, true);
    return {
      freqs: out.open.freqs,
      open: out.open.psd,
      closed: out.closed.psd,
      alphaOpen: a("open"),
      alphaClosed: a("closed"),
      relOpen: rel("open"),
      relClosed: rel("closed"),
      nRec: idx.length,
      ...info,
    };
  }, [
    data,
    method,
    effWho,
    subject,
    shownCh,
    segSec,
    overlap,
    win,
    avg,
    pgWin,
    bandwidth,
    fmax,
  ]);

  const code = (
    <CodeBlock
      code={explorerCode({
        method,
        subject: effWho === "all" ? null : subject,
        channel,
        segSec,
        overlap,
        window: win,
        average: avg,
        pgWindow: pgWin,
        bandwidth,
        fmax,
      })}
    />
  );

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<PSMethod>
          label="Estimator"
          value={method}
          onChange={setMethod}
          options={[
            { value: "periodogram", label: "Periodogram" },
            { value: "welch", label: "Welch" },
            { value: "multitaper", label: "Multitaper" },
          ]}
        />
        <Segmented<string>
          label="Electrode"
          value={channel}
          onChange={setChannel}
          options={(
            data?.meta.channels ?? [
              "F7",
              "F3",
              "F4",
              "F8",
              "Cz",
              "Pz",
              "O1",
              "O2",
            ]
          ).map((c) => ({ value: c, label: c }))}
        />
      </div>
      <div className="demo-controls">
        {method !== "multitaper" && (
          <Segmented<Who>
            label="Participants"
            value={who}
            onChange={setWho}
            options={[
              { value: "all", label: "Average of 20" },
              { value: "one", label: "One" },
            ]}
          />
        )}
        {effWho === "one" && (
          <Slider
            label="Participant"
            value={subject}
            min={1}
            max={20}
            step={1}
            onChange={setSubject}
          />
        )}
      </div>
      {method === "welch" && (
        <div className="demo-controls">
          <>
            <Slider
              label="Segment length"
              value={segIdx}
              min={0}
              max={SEGMENTS.length - 1}
              step={1}
              format={(i) => `${SEGMENTS[i]} s`}
              onChange={setSegIdx}
            />
            <Segmented<string>
              label="Overlap"
              value={String(overlap)}
              onChange={(v) => setOverlap(Number(v))}
              options={[
                { value: "0", label: "0%" },
                { value: "0.5", label: "50%" },
              ]}
            />
          </>
        </div>
      )}
      <div className="demo-controls">
        {method === "welch" && (
          <>
            <Segmented<PSWindow>
              label="Window"
              value={win}
              onChange={setWin}
              options={[
                { value: "boxcar", label: "Rectangular" },
                { value: "hann", label: "Hann" },
                { value: "hamming", label: "Hamming" },
              ]}
            />
            <Segmented<"mean" | "median">
              label="Average"
              value={avg}
              onChange={setAvg}
              options={[
                { value: "mean", label: "Mean" },
                { value: "median", label: "Median" },
              ]}
            />
          </>
        )}
        {method === "periodogram" && (
          <Segmented<PSWindow>
            label="Window"
            value={pgWin}
            onChange={setPgWin}
            options={[
              { value: "boxcar", label: "Rectangular" },
              { value: "hann", label: "Hann" },
            ]}
          />
        )}
        {method === "multitaper" && (
          <Slider
            label="Bandwidth"
            value={bwIdx}
            min={0}
            max={BANDWIDTHS.length - 1}
            step={1}
            format={(i) =>
              BANDWIDTHS[i] === null ? "MNE default" : `${BANDWIDTHS[i]} Hz`
            }
            onChange={setBwIdx}
          />
        )}
      </div>
      <div className="demo-controls">
        <Segmented<"db" | "linear">
          label="Power axis"
          value={scale}
          onChange={setScale}
          options={[
            { value: "db", label: "dB" },
            { value: "linear", label: "Linear" },
          ]}
        />
        <Segmented<string>
          label="Up to"
          value={String(fmax)}
          onChange={(v) => setFmax(Number(v))}
          options={[
            { value: "45", label: "45 Hz" },
            { value: "80", label: "80 Hz" },
          ]}
        />
        <Checkbox
          label="Logarithmic frequency axis"
          checked={xLog}
          onChange={setXLog}
        />
      </div>
    </>
  );

  if (error)
    return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the data…</p>
        {code}
      </div>
    );

  const tr = (v: number[]) =>
    scale === "db" ? v.map((p) => 10 * Math.log10(p)) : v;
  const yOpen = tr(res.open);
  const yClosed = tr(res.closed);
  const yVals = [...yOpen, ...yClosed].filter(Number.isFinite);
  const yMin = Math.min(...yVals);
  const yMax = Math.max(...yVals);
  const yDomain: [number, number] =
    scale === "db"
      ? [Math.floor(yMin) - 2, Math.ceil(yMax) + 2]
      : [0, yMax * 1.08];
  const O = "var(--accent)";
  const C = "var(--c-pitfall)";
  return (
    <div>
      {controls}
      <div style={{ opacity: rest.busy ? 0.6 : 1, transition: "opacity 0.15s" }} aria-busy={rest.busy}>
        <div className="demo-panel-title">
          Power spectral density at {shownCh},{" "}
          {res.nRec === 1
            ? `participant ${subject}`
            : `average of ${res.nRec} participants`}
        </div>
        <LinePlot
          x={res.freqs}
          xLog={xLog}
          xDomain={[xLog ? 1 : 0, fmax]}
          height={300}
          xLabel="Frequency (Hz)"
          yLabel={scale === "db" ? "dB re 1 µV²/Hz" : "µV²/Hz"}
          spans={[
            {
              x0: ALPHA[0],
              x1: ALPHA[1],
              label: "alpha",
              color: "var(--text-muted)",
            },
          ]}
          yDomain={yDomain}
          series={[
            { y: yOpen, color: O },
            { y: yClosed, color: C },
          ]}
        />
        <div className="demo-legend">
          <span style={{ ["--sw" as string]: O }}>eyes open</span>
          <span style={{ ["--sw" as string]: C }}>eyes closed</span>
        </div>
        <div className="demo-readout">
          <span>
            bins every <b>{fmt(res.binHz, 2)}</b> Hz
          </span>
          <span>
            resolution about <b>{fmt(res.resHz, 2)}</b> Hz
          </span>
          <span>
            {method === "multitaper"
              ? "tapers averaged"
              : "segments averaged per recording"}{" "}
            <b>{res.nAvg}</b>
          </span>
        </div>
        <div className="demo-readout">
          <span>
            alpha (8 to &lt;13 Hz): open <b>{fmt(res.alphaOpen, 2)}</b>, closed{" "}
            <b>{fmt(res.alphaClosed, 2)}</b> µV²/Hz, ratio{" "}
            <b>{fmt(res.alphaClosed / res.alphaOpen, 2)}</b>
          </span>
          <span>
            relative alpha (share of 1–40 Hz): open{" "}
            <b>{Math.round(100 * res.relOpen)}%</b>, closed{" "}
            <b>{Math.round(100 * res.relClosed)}%</b>
          </span>
        </div>
        {method === "multitaper" && (
          <p className="demo-note">
            Multitaper is shown for one participant at a time: averaging many
            tapered spectra of 40 recordings is slow in a browser.
          </p>
        )}
      </div>
      {code}
    </div>
  );
}
