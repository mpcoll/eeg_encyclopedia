/**
 * The four time-frequency methods compared across the site, with their key parameters,
 * compact controls and a kernel-bank builder shared by the comparison demos.
 */
import { hilbertKernel, morletKernel, multitaperInfo, multitaperKernels, stftKernel, type KernelSet, type TFMethod } from '../../../lib/dsp/kernels';
import { nCyclesFor, type CyclesSpec } from '../../../lib/dsp/morlet';
import { Segmented, Slider, fmt } from '../ui';

export interface TFParams {
  stft: { win: number };
  morlet: { cycles: CyclesSpec };
  hilbert: { bw: number };
  multitaper: { win: number; tb: number };
}

export const DEFAULT_PARAMS: TFParams = {
  stft: { win: 0.4 },
  morlet: { cycles: { mode: 'fixed', n: 7 } },
  hilbert: { bw: 4 },
  multitaper: { win: 0.4, tb: 4 },
};

export const METHODS: TFMethod[] = ['stft', 'morlet', 'hilbert', 'multitaper'];

export const METHOD_INFO: Record<TFMethod, { label: string; color: string; page: string }> = {
  stft: { label: 'Short-time Fourier', color: 'var(--c-pitfall)', page: 'analysis/stft' },
  morlet: { label: 'Morlet wavelets', color: 'var(--accent)', page: 'analysis/morlet-wavelets' },
  hilbert: { label: 'Filter-Hilbert', color: 'var(--c-decide)', page: 'analysis/hilbert' },
  multitaper: { label: 'Multitaper', color: 'var(--c-choose)', page: 'analysis/multitaper-tf' },
};

/** Kernel bank for one method over a set of frequencies. */
export function bankFor(method: TFMethod, p: TFParams, sfreq: number, freqs: number[]): KernelSet[] {
  switch (method) {
    case 'stft':
      return freqs.map((f) => stftKernel(sfreq, f, p.stft.win));
    case 'morlet': {
      const n = nCyclesFor(p.morlet.cycles, freqs);
      return freqs.map((f, i) => morletKernel(sfreq, f, n[i]));
    }
    case 'hilbert':
      return freqs.map((f) => hilbertKernel(sfreq, f, p.hilbert.bw));
    case 'multitaper':
      return freqs.map((f) => multitaperKernels(sfreq, f, f * p.multitaper.win, p.multitaper.tb));
  }
}

/** Compact controls for one method's key parameter(s). */
export function MethodControls(props: { method: TFMethod; params: TFParams; onChange: (p: TFParams) => void; refFreq?: number }) {
  const { method, params: p, onChange, refFreq = 40 } = props;
  switch (method) {
    case 'stft':
      return (
        <Slider label="Window length" min={0.1} max={1} step={0.05} value={p.stft.win} format={(v) => `${fmt(v * 1000, 0)} ms`}
          onChange={(win) => onChange({ ...p, stft: { win } })} />
      );
    case 'morlet': {
      const c = p.morlet.cycles;
      const set = (cycles: CyclesSpec) => onChange({ ...p, morlet: { cycles } });
      return (
        <div>
          <Segmented<'fixed' | 'ramp'>
            value={c.mode === 'fixed' ? 'fixed' : 'ramp'}
            onChange={(m) => set(m === 'fixed' ? { mode: 'fixed', n: 7 } : { mode: 'ramp', nMin: 3, nMax: 10 })}
            options={[{ value: 'fixed', label: 'Fixed cycles' }, { value: 'ramp', label: 'Ramp' }]}
          />
          {c.mode === 'fixed' ? (
            <Slider label="Cycles" min={2} max={15} step={0.5} value={c.n} onChange={(n) => set({ mode: 'fixed', n })} />
          ) : c.mode === 'ramp' ? (
            <Slider label="Cycles at highest f (lowest: 3)" min={4} max={20} step={0.5} value={c.nMax} onChange={(nMax) => set({ mode: 'ramp', nMin: 3, nMax })} />
          ) : null}
        </div>
      );
    }
    case 'hilbert':
      return (
        <Slider label="Pass band width" min={1} max={16} step={0.5} value={p.hilbert.bw} format={(v) => `${fmt(v, 1)} Hz`}
          onChange={(bw) => onChange({ ...p, hilbert: { bw } })} />
      );
    case 'multitaper': {
      const info = multitaperInfo(refFreq, refFreq * p.multitaper.win, p.multitaper.tb);
      return (
        <div>
          <Slider label="Window length" min={0.1} max={1} step={0.05} value={p.multitaper.win} format={(v) => `${fmt(v * 1000, 0)} ms`}
            onChange={(win) => onChange({ ...p, multitaper: { ...p.multitaper, win } })} />
          <Slider label="Time-bandwidth" min={2} max={10} step={1} value={p.multitaper.tb}
            format={(v) => `${v} (${info.nTapers} taper${info.nTapers > 1 ? 's' : ''}, ±${fmt(info.halfBandwidth, 1)} Hz)`}
            onChange={(tb) => onChange({ ...p, multitaper: { ...p.multitaper, tb } })} />
        </div>
      );
    }
  }
}
