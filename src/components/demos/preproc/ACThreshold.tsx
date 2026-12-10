/**
 * Real data: trial rejection by threshold on the 'typical' ERP CORE excerpt (participant 13, P3
 * task). Every stimulus-locked epoch (-200 to 800 ms, baseline-corrected) gets one statistic per
 * channel (peak-to-peak, largest absolute value, or the ERPLAB-style step function); a trial is
 * rejected when any tested channel exceeds the threshold. Optionally, trials with a blink within
 * 200 ms of stimulus onset are rejected as well, whatever their amplitude.
 */
import { useEffect, useMemo, useState } from 'react';
import { maxAbs, peakToPeak, stepMax } from '../../../lib/dsp/artifactCorrection';
import CodeBlock from '../CodeBlock';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import { loadReal, lowpass, meanTrials, REAL_TMIN, realEpochs, sme, windowMeans, type RealData } from './acReal';
import { Legend } from './acTraces';
import { thresholdCode, type ThresholdTest } from './code/artifactCorrection';

const DEFAULTS: Record<ThresholdTest, number> = { ptp: 100, abs: 100, step: 50 };

interface Prep {
  data: RealData;
  ep: Float64Array[][];
  /** stat[test][trial][channel]; channels 0-29 scalp, 30 VEOG, 31 HEOG */
  stat: Record<ThresholdTest, number[][]>;
  blinkNear: boolean[];
  rare: boolean[];
}

export default function ACThreshold() {
  const [ready, setReady] = useState(false);
  const [prep, setPrep] = useState<Prep | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [test, setTest] = useState<ThresholdTest>('ptp');
  const [thr, setThr] = useState(100);
  const [withEog, setWithEog] = useState(true);
  const [blinkOnset, setBlinkOnset] = useState(false);
  useEffect(() => setReady(true), []);
  useEffect(() => {
    if (!ready) return;
    loadReal()
      .then((data) => {
        const sf = data.sfreq;
        const ep = realEpochs([...data.eeg, data.veog, data.heog], data.stim.map((s) => s.sample), sf);
        const win = Math.round(0.2 * sf);
        const st = Math.round(0.05 * sf);
        const stat = {
          ptp: ep.map((tr) => tr.map((x) => peakToPeak(x))),
          abs: ep.map((tr) => tr.map((x) => maxAbs(x))),
          step: ep.map((tr) => tr.map((x) => stepMax(x, win, st))),
        };
        const blinkNear = data.stim.map((s) => data.blinks.some((b) => Math.abs(b - s.sample) <= 0.2 * sf));
        setPrep({ data, ep, stat, blinkNear, rare: data.stim.map((s) => s.type === 'rare') });
      })
      .catch((e) => setErr(String(e)));
  }, [ready]);

  const res = useMemo(() => {
    if (!prep) return null;
    const nCh = withEog ? 32 : 30;
    const trialStat = prep.stat[test].map((row) => Math.max(...row.slice(0, nCh)));
    const keep = trialStat.map((v, i) => v <= thr && !(blinkOnset && prep.blinkNear[i]));
    const sf = prep.data.sfreq;
    const iPz = prep.data.channels.indexOf('Pz');
    const iFp = prep.data.channels.indexOf('FP1');
    const rareKeep = keep.map((k, i) => k && prep.rare[i]);
    const freqKeep = keep.map((k, i) => k && !prep.rare[i]);
    const score = (mask: boolean[]) => {
      const pz = windowMeans(prep.ep, iPz, sf);
      return sme(pz.filter((_, i) => mask[i]));
    };
    const allRare = prep.rare;
    const allFreq = prep.rare.map((r) => !r);
    const erp = (c: number, mask: boolean[]) => Array.from(lowpass(meanTrials(prep.ep, c, mask), sf));
    return {
      trialStat,
      keep,
      nRare: rareKeep.filter(Boolean).length,
      nFreq: freqKeep.filter(Boolean).length,
      p3: score(rareKeep).mean - score(freqKeep).mean,
      smeRare: score(rareKeep).sme,
      p3All: score(allRare).mean - score(allFreq).mean,
      smeAll: score(allRare).sme,
      pz: { rare: erp(iPz, rareKeep), freq: erp(iPz, freqKeep), rareAll: erp(iPz, allRare) },
      fp: { rare: erp(iFp, rareKeep), freq: erp(iFp, freqKeep), rareAll: erp(iFp, allRare) },
    };
  }, [prep, test, thr, withEog, blinkOnset]);

  const setTestAndDefault = (t: ThresholdTest) => {
    setTest(t);
    setThr(DEFAULTS[t]);
  };

  const times = prep ? Array.from(prep.ep[0][0], (_, j) => 1000 * (REAL_TMIN + j / prep.data.sfreq)) : [];
  const trials = res ? res.trialStat.map((_, i) => i + 1) : [];
  const yMax = 400;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Test"
          value={test}
          onChange={setTestAndDefault}
          options={[
            { value: 'ptp', label: 'Peak-to-peak' },
            { value: 'abs', label: 'Absolute value' },
            { value: 'step', label: 'Step function' },
          ]}
        />
        <Slider label="Threshold" value={thr} min={25} max={300} step={5} unit=" µV" onChange={setThr} />
        <Segmented
          label="Channels tested"
          value={withEog ? 'eog' : 'eeg'}
          onChange={(v) => setWithEog(v === 'eog')}
          options={[
            { value: 'eeg', label: '30 scalp' },
            { value: 'eog', label: 'Scalp + VEOG/HEOG' },
          ]}
        />
        <Checkbox label="Also reject blinks within 200 ms of the stimulus" checked={blinkOnset} onChange={setBlinkOnset} />
      </div>
      {err && <p className="demo-note">Could not load the data: {err}</p>}
      {!res || !prep ? (
        !err && <p className="demo-readout">Loading the recording (2.5 MB)…</p>
      ) : (
        <>
          <LinePlot
            x={trials}
            height={200}
            title="Largest statistic over the tested channels, per trial"
            xLabel="Trial (in recording order)"
            yLabel="µV"
            yDomain={[0, yMax]}
            series={[{ y: trials.map(() => thr), label: 'Threshold', color: 'var(--c-pitfall)', dashed: true }]}
            dots={res.trialStat.map((v, i) => ({
              x: i + 1,
              y: Math.min(v, yMax),
              color: !res.keep[i] ? 'var(--c-pitfall)' : prep.rare[i] ? 'var(--accent)' : 'var(--text-muted)',
            }))}
          />
          <Legend
            items={[
              { label: 'Kept, rare', color: 'var(--accent)' },
              { label: 'Kept, frequent', color: 'var(--text-muted)' },
              { label: 'Rejected', color: 'var(--c-pitfall)' },
            ]}
          />
          <p className="demo-readout">
            Kept: <b>{res.nRare}</b> of 17 rare and <b>{res.nFreq}</b> of 64 frequent trials · P3 at Pz (rare − frequent, 300–600 ms):{' '}
            <b>{fmt(res.p3, 2)} µV</b>, SME of the rare mean <b>{fmt(res.smeRare, 2)} µV</b> (all trials: {fmt(res.p3All, 2)} µV, SME{' '}
            {fmt(res.smeAll, 2)} µV)
          </p>
          <div className="demo-pair">
            <LinePlot
              x={times}
              height={260}
              width={420}
              title="FP1 (frontal pole)"
              xLabel="Time (ms)"
              yLabel="µV"
              series={[
                { y: res.fp.rareAll, label: 'Rare, all trials', color: 'var(--text-muted)', dashed: true },
                { y: res.fp.rare, label: 'Rare, kept', color: 'var(--accent)' },
                { y: res.fp.freq, label: 'Frequent, kept', color: 'var(--c-decide)' },
              ]}
            />
            <LinePlot
              x={times}
              height={260}
              width={420}
              title="Pz"
              xLabel="Time (ms)"
              yLabel="µV"
              series={[
                { y: res.pz.rareAll, label: 'Rare, all trials', color: 'var(--text-muted)', dashed: true },
                { y: res.pz.rare, label: 'Rare, kept', color: 'var(--accent)' },
                { y: res.pz.freq, label: 'Frequent, kept', color: 'var(--c-decide)' },
              ]}
            />
          </div>
          <Legend
            items={[
              { label: 'Rare, all 17 trials', color: 'var(--text-muted)', dashed: true },
              { label: 'Rare, kept', color: 'var(--accent)' },
              { label: 'Frequent, kept', color: 'var(--c-decide)' },
            ]}
          />
        </>
      )}
      <CodeBlock
        code={thresholdCode({ test, threshold: thr, withEog, blinkOnset })}
        note="Downloads participant 13's raw recording (about 67 MB) from OSF and prepares it as the demo does. MNE's reject= is a peak-to-peak test; the other two tests are written out. ERP plots are low-pass filtered at 30 Hz for display only."
      />
    </div>
  );
}
