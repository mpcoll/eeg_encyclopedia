/** Shared control for choosing an n_cycles strategy (used across time-frequency demos). */
import type { CyclesSpec } from '../../../lib/dsp/morlet';
import { Segmented, Slider } from '../ui';

export const defaultCycles: Record<CyclesSpec['mode'], CyclesSpec> = {
  fixed: { mode: 'fixed', n: 7 },
  proportional: { mode: 'proportional', divisor: 2 },
  ramp: { mode: 'ramp', nMin: 3, nMax: 10 },
};

export default function CyclesControl(props: { value: CyclesSpec; onChange: (s: CyclesSpec) => void }) {
  const { value, onChange } = props;
  return (
    <div className="demo-controls" style={{ alignItems: 'end' }}>
      <Segmented
        label="Number of cycles"
        value={value.mode}
        onChange={(mode) => onChange(defaultCycles[mode])}
        options={[
          { value: 'fixed', label: 'Fixed' },
          { value: 'proportional', label: 'n = f / k' },
          { value: 'ramp', label: 'Log ramp' },
        ]}
      />
      {value.mode === 'fixed' && (
        <Slider label="Cycles (n)" min={2} max={15} step={0.5} value={value.n} onChange={(n) => onChange({ mode: 'fixed', n })} />
      )}
      {value.mode === 'proportional' && (
        <Slider label="Divisor (k)" min={1} max={6} step={0.5} value={value.divisor} format={(k) => `n = f / ${k}`} onChange={(divisor) => onChange({ mode: 'proportional', divisor })} />
      )}
      {value.mode === 'ramp' && (
        <>
          <Slider label="Cycles at lowest f" min={2} max={10} step={0.5} value={value.nMin} onChange={(nMin) => onChange({ ...value, nMin })} />
          <Slider label="Cycles at highest f" min={3} max={20} step={0.5} value={value.nMax} onChange={(nMax) => onChange({ ...value, nMax })} />
        </>
      )}
    </div>
  );
}
