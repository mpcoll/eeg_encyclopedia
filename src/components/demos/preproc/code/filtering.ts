/** MNE-Python code for the filtering and compare-filters demos. Every snippet runs as is (MNE 1.13). */
import { specLabel, type FilterSpec } from '../flShared';

const py = (v: number | null | undefined) => (v == null ? 'None' : String(v));

/** raw.filter(...) call(s) for a spec. IIR band-pass is written as two calls (high-pass, then low-pass). */
export function filterCall(s: FilterSpec, target = 'raw'): string {
  if (s.lFreq == null && s.hFreq == null) return `# no filter`;
  if (s.design === 'fir') {
    const extra = [
      s.lTrans != null && s.lTrans !== 'auto' ? `l_trans_bandwidth=${s.lTrans}` : null,
      s.hTrans != null && s.hTrans !== 'auto' ? `h_trans_bandwidth=${s.hTrans}` : null,
    ].filter(Boolean);
    return `${target}.filter(l_freq=${py(s.lFreq)}, h_freq=${py(s.hFreq)}, method="fir", fir_design="firwin",\n${' '.repeat(target.length + 8)}phase="${s.phase === 'zero' ? 'zero' : 'minimum'}"${extra.length ? ', ' + extra.join(', ') : ''})`;
  }
  const ph = s.phase === 'zero' ? 'zero' : 'forward';
  const iir = `iir_params=dict(order=${s.order ?? 4}, ftype="butter", output="sos")`;
  const calls: string[] = [];
  if (s.lFreq != null) calls.push(`${target}.filter(l_freq=${s.lFreq}, h_freq=None, method="iir", ${iir}, phase="${ph}")`);
  if (s.hFreq != null) calls.push(`${target}.filter(l_freq=None, h_freq=${s.hFreq}, method="iir", ${iir}, phase="${ph}")`);
  return calls.join('\n');
}

/** Prefix every line with '# ' (a call shown for reference, not run). */
const commented = (code: string) => code.split('\n').map((l) => `# ${l}`).join('\n');

export function designerCode(p: { kind: 'highpass' | 'lowpass' | 'notch'; spec: FilterSpec; notchFreq?: number }, sfreq: number): string {
  const { kind, spec } = p;
  if (kind === 'notch') {
    return `import numpy as np
import mne

sfreq = ${sfreq}
# MNE's notch filter is a band-stop FIR: 'auto' length = 3.3 / 0.5 Hz transition = 6.6 s
x = np.zeros(int(20 * sfreq))
x[len(x) // 2] = 1.0  # a unit impulse
y = mne.filter.notch_filter(x, sfreq, freqs=[${p.notchFreq}], method="fir", pad="constant", verbose=True)
n = int(np.ceil(3.3 / 0.5 * sfreq))
n += (n - 1) % 2
h = y[len(x) // 2 - n // 2 : len(x) // 2 + n // 2 + 1]  # its impulse response
print(f"filter length: {len(h)} samples ({len(h) / sfreq:.2f} s)")
mne.viz.plot_filter(h, sfreq, flim=(${Math.max(1, (p.notchFreq ?? 60) - 20)}, ${(p.notchFreq ?? 60) + 20}), compensate=True)

# on a recording: raw.notch_filter(freqs=[${p.notchFreq}])  # add harmonics, e.g. [${p.notchFreq}, ${2 * (p.notchFreq ?? 60)}]
`;
  }
  const l = kind === 'highpass' ? spec.lFreq : null;
  const h = kind === 'lowpass' ? spec.hFreq : null;
  if (spec.design === 'fir') {
    const tr = kind === 'highpass' ? spec.lTrans : spec.hTrans;
    const trArg = tr != null && tr !== 'auto' ? `, ${kind === 'highpass' ? 'l' : 'h'}_trans_bandwidth=${tr}` : '';
    return `import mne

sfreq = ${sfreq}
h = mne.filter.create_filter(None, sfreq, l_freq=${py(l)}, h_freq=${py(h)}, method="fir",
                             fir_design="firwin", phase="${spec.phase === 'zero' ? 'zero' : 'minimum'}"${trArg}, verbose=True)
print(f"filter length: {len(h)} samples ({len(h) / sfreq:.2f} s)")
mne.viz.plot_filter(h, sfreq, compensate=${spec.phase === 'zero' ? 'True' : 'False'})

# on a recording:
${commented(filterCall({ ...spec, lFreq: l, hFreq: h }))}
`;
  }
  return `import mne

sfreq = ${sfreq}
iir_params = mne.filter.create_filter(None, sfreq, l_freq=${py(l)}, h_freq=${py(h)}, method="iir",
                                      iir_params=dict(order=${spec.order ?? 4}, ftype="butter", output="sos"),
                                      phase="${spec.phase === 'zero' ? 'zero' : 'forward'}", verbose=True)
print(f"{2 * len(iir_params['sos'])}th-order filter; ringing estimate {iir_params['padlen'] / sfreq:.1f} s")
mne.viz.plot_filter(iir_params, sfreq, compensate=${spec.phase === 'zero' ? 'True' : 'False'})

# on a recording:
${commented(filterCall({ ...spec, lFreq: l, hFreq: h }))}
`;
}

const ERP_PY = `def simulated_erp(t_ms):
    """P1, N1, P2 and a broad P3 (Gaussian components, µV)."""
    comps = [(100, 2.5, 14), (165, -3.5, 18), (230, 2.0, 25), (450, P3_AMP, 110)]
    return sum(a * np.exp(-0.5 * ((t_ms - lat) / sd) ** 2) for lat, a, sd in comps)`;

/** Filter a simulated ERP embedded in a long flat recording (MNE applies the filter to continuous data). */
export function erpCode(specs: FilterSpec[], sfreq: number, p3Amp = 8): string {
  const blocks = specs.length
    ? specs
        .map(
          (s) => `raw_f = raw.copy()
${filterCall(s, 'raw_f')}
report(raw_f, "${specLabel(s)}")`,
        )
        .join('\n\n')
    : 'report(raw, "no filter")';
  return `import numpy as np
import mne

sfreq = ${sfreq}
P3_AMP = ${p3Amp}
${ERP_PY}

# the ERP sits in 400 s of flat 'recording' so that the filter's tails fit
t = np.arange(-100 * sfreq, 300 * sfreq) / sfreq
x = simulated_erp(t * 1000) * 1e-6  # volts
info = mne.create_info(["Pz"], sfreq, "eeg")
raw = mne.io.RawArray(x[np.newaxis], info, verbose=False)
show = (t >= -0.5) & (t <= 1.5)
tt = t[show]
y_true = x[show] * 1e6

def report(inst, label):
    y = inst.get_data()[0][show] * 1e6
    p3 = (tt >= 0.3) & (tt <= 0.7)
    i, j = np.argmax(np.where(p3, y_true, -np.inf)), np.argmax(np.where(p3, y, -np.inf))
    pre = y[tt < 0]
    late = y[(tt >= 0.8) & (tt <= 1.5)]
    print(f"{label}:\\n  P3 {y_true[i]:.2f} µV at {tt[i] * 1000:.0f} ms -> {y[j]:.2f} µV at {tt[j] * 1000:.0f} ms;"
          f" before 0 ms: {pre[np.argmax(abs(pre))]:.2f} µV; most negative 800-1500 ms: {late.min():.2f} µV")

${blocks}
`;
}

/** Line-noise removal on simulated data. */
export function lineNoiseCode(p: { line: number; method: string; harmonic: boolean; amp: number }, sfreq: number, dur: number): string {
  const freqs = p.harmonic ? `[${p.line}, ${2 * p.line}]` : `[${p.line}]`;
  const step =
    p.method === 'notch'
      ? `raw_c.notch_filter(freqs=${freqs})  # FIR band-stop, 6.6 s long`
      : p.method === 'lowpass'
          ? `raw_c.filter(l_freq=None, h_freq=40.0)  # FIR low-pass`
          : p.method === 'interp'
            ? `# spectrum interpolation (Leske & Dalal, 2019): replace the amplitude at the line frequencies
# by the mean of the neighbouring bins, keep the phase
X = np.fft.rfft(raw_c.get_data()[0])
f = np.fft.rfftfreq(len(t), 1 / sfreq)
for f0 in ${freqs}:
    stop = np.abs(f - f0) <= 1.0
    neigh = (np.abs(f - f0) > 1.0) & (np.abs(f - f0) <= 2.0)
    X[stop] = np.mean(np.abs(X[neigh])) * np.exp(1j * np.angle(X[stop]))
raw_c._data[0] = np.fft.irfft(X, n=len(t))`
            : `# no correction`;
  return `import numpy as np
import mne

rng = np.random.default_rng(0)
sfreq = ${sfreq}
t = np.arange(int(${dur} * sfreq)) / sfreq
# 1/f-like background with a 10 Hz rhythm (µV)
white = rng.standard_normal(len(t))
spec = np.fft.rfft(white) / np.maximum(np.fft.rfftfreq(len(t), 1 / sfreq), 1.0) ** 0.5
eeg = 6 * np.fft.irfft(spec, n=len(t)) / np.std(np.fft.irfft(spec, n=len(t)))
eeg += 4 * np.sin(2 * np.pi * 10 * t)
eeg[(t >= ${dur / 2}) & (t < ${dur / 2 + 0.02})] += 60  # a 20 ms transient (e.g. an electrode pop)
line = ${p.amp} * np.sin(2 * np.pi * ${p.line} * t)${p.harmonic ? ` + ${p.amp / 2} * np.sin(2 * np.pi * ${2 * p.line} * t)` : ''}
raw = mne.io.RawArray((eeg + line)[np.newaxis] * 1e-6, mne.create_info(["Cz"], sfreq, "eeg"), verbose=False)

raw_c = raw.copy()
${step}

y = raw_c.get_data()[0] * 1e6
psd, f = mne.time_frequency.psd_array_welch(y, sfreq, fmin=1, fmax=sfreq / 2, n_fft=int(2 * sfreq), verbose=False)
psd0, _ = mne.time_frequency.psd_array_welch(eeg, sfreq, fmin=1, fmax=sfreq / 2, n_fft=int(2 * sfreq), verbose=False)
at = np.argmin(np.abs(f - ${p.line}))
print(f"power at ${p.line} Hz: {10 * np.log10(psd[at] / psd0[at]):+.1f} dB re the clean EEG")
near = (np.abs(t - ${dur / 2}) > 0.05) & (np.abs(t - ${dur / 2}) < 1.0)
print(f"error around the transient (RMS, 50-1000 ms away): {np.sqrt(np.mean((y - eeg)[near] ** 2)):.2f} µV")
`;
}

/** Onset of a simulated effect after filtering (VanRullen 2011; Rousselet 2012). */
export function onsetCode(specs: FilterSpec[], sfreq: number): string {
  return `import numpy as np
import mne

sfreq = ${sfreq}
t = np.arange(-60 * sfreq, 120 * sfreq) / sfreq
# a 1 µV difference between conditions that starts between 150 and 180 ms on different trials
# and lasts 330 ms: the average ramps up from 150 to 180 ms (after VanRullen, 2011)
onsets = np.linspace(0.150, 0.180, 31)
x = np.mean([(t >= o) & (t < o + 0.330) for o in onsets], axis=0)
raw = mne.io.RawArray(x[np.newaxis] * 1e-6, mne.create_info(["Oz"], sfreq, "eeg"), verbose=False)

def report(y, label):
    """Onsets: first time after -200 ms at which the effect reaches 10% / 50% of its true size (1 µV)."""
    ms = 1000 * t
    after = ms >= -200
    on10 = ms[after][np.argmax(y[after] >= 0.1)]
    on50 = ms[after][np.argmax(y[after] >= 0.5)]
    pre = y[after & (ms < 150)]
    print(f"{label}: onset {on10:.0f} ms (10%), {on50:.0f} ms (50%); "
          f"largest value before 150 ms {pre[np.argmax(np.abs(pre))]:.2f} µV")

report(x, "unfiltered")
${specs
  .map(
    (s) => `raw_f = raw.copy()
${filterCall(s, 'raw_f')}
report(raw_f.get_data()[0] * 1e6, "${specLabel(s)}")`,
  )
  .join('\n')}
`;
}
