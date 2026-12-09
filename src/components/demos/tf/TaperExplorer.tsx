/**
 * Slepian (DPSS) tapers: their shapes, their spectra, how concentrated each is inside ±W,
 * and the combined multitaper frequency response.
 */
import { useMemo, useState } from 'react';
import { dpss } from '../../../lib/dsp/dpss';
import { fft, padded } from '../../../lib/dsp/fft';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { taperExplorerCode } from './code/spectral';

const SFREQ = 250;
const NFFT = 4096;
const COLORS = ['var(--c-choose)', 'var(--accent)', 'var(--c-decide)', 'var(--c-pitfall)', 'var(--c-classic)', 'var(--c-math)', 'var(--text-muted)', 'var(--text)', 'var(--c-tldr)'];

export default function TaperExplorer() {
  const [win, setWin] = useState(0.5);
  const [tb, setTb] = useState(4);

  const res = useMemo(() => {
    const M = Math.round(win * SFREQ);
    const K = Math.max(1, Math.floor(tb - 1));
    const { tapers, ratios } = dpss(M, tb / 2, Math.min(K + 2, M - 1), false);
    const W = tb / (2 * win);
    const t = Array.from({ length: M }, (_, i) => i / SFREQ - win / 2);
    const fMax = Math.max(3 * W, 10);
    const fIdx: number[] = [];
    for (let i = 0; i < NFFT / 2; i++) if ((i * SFREQ) / NFFT <= fMax) fIdx.push(i);
    const spectra = tapers.map((w) => {
      const p = padded(NFFT, w);
      fft(p.re, p.im);
      return fIdx.map((i) => p.re[i] ** 2 + p.im[i] ** 2);
    });
    const peak = Math.max(...spectra[0]);
    const kept = tapers.map((_, k) => k < K && ratios[k] > 0.9);
    const combined = fIdx.map((_, j) => {
      let s = 0;
      let n = 0;
      spectra.forEach((sp, k) => {
        if (kept[k]) {
          s += sp[j];
          n++;
        }
      });
      return s / (n || 1);
    });
    const cPeak = Math.max(...combined);
    const toDb = (v: number, ref: number) => Math.max(-80, 10 * Math.log10(v / ref + 1e-15));
    return {
      t,
      tapers: tapers.map((w) => Array.from(w)),
      ratios,
      kept,
      f: fIdx.map((i) => (i * SFREQ) / NFFT),
      spectra: spectra.map((sp) => sp.map((v) => toDb(v, peak))),
      combined: combined.map((v) => v / cPeak),
      W,
      K,
    };
  }, [win, tb]);

  return (
    <div>
      <div className="demo-pair">
        <LinePlot
          width={400}
          height={210}
          title="Tapers (solid: kept, dashed: rejected)"
          x={res.t}
          series={res.tapers.map((y, k) => ({ y, color: COLORS[k % COLORS.length], dashed: !res.kept[k] }))}
          xLabel="Time (s)"
        />
        <LinePlot
          width={400}
          height={210}
          title="Taper spectra (dB)"
          x={res.f}
          series={res.spectra.map((y, k) => ({ y, color: COLORS[k % COLORS.length], dashed: !res.kept[k] }))}
          spans={[{ x0: 0, x1: res.W, color: 'var(--c-choose)' }]}
          yDomain={[-80, 3]}
          xLabel="Frequency offset (Hz)"
        />
      </div>
      <LinePlot
        title="Combined multitaper response (average of the kept tapers)"
        x={res.f}
        series={[{ y: res.combined, color: 'var(--c-choose)' }]}
        spans={[{ x0: 0, x1: res.W, color: 'var(--c-choose)' }]}
        yDomain={[0, 1.05]}
        xLabel="Frequency offset (Hz)"
        height={170}
      />
      <div className="demo-controls">
        <Slider label="Window length" min={0.2} max={2} step={0.1} value={win} format={(v) => `${fmt(v * 1000, 0)} ms`} onChange={setWin} />
        <Slider label="Time-bandwidth product (TW × 2)" min={2} max={10} step={1} value={tb} onChange={setTb} />
      </div>
      <div className="demo-readout">
        <span>half-bandwidth W <b>±{fmt(res.W, 1)} Hz</b></span>
        <span>tapers kept <b>{res.kept.filter(Boolean).length}</b></span>
        <span>concentration <b>{res.ratios.map((r) => fmt(r, 3)).join(', ')}</b></span>
      </div>
      <CodeBlock code={taperExplorerCode(win, tb)} />
    </div>
  );
}
