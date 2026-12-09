import { describe, expect, it } from 'vitest';
import mt from './fixtures/multitaper_mne.json';
import { dpss } from '../dpss';
import { hilbertKernel, kernelResolution, morletKernel, multitaperKernels, stftKernel, tfrKernels } from '../kernels';
import { fwhmFreq, fwhmTime } from '../morlet';

function maxRelErr(a: ArrayLike<number>, b: ArrayLike<number>) {
  let peak = 0;
  for (let i = 0; i < b.length; i++) peak = Math.max(peak, Math.abs(b[i]));
  let err = 0;
  for (let i = 0; i < b.length; i++) err = Math.max(err, Math.abs(a[i] - b[i]));
  return err / peak;
}

describe('DPSS tapers match scipy', () => {
  const ref = mt.dpss_101_nw3_k5;
  const res = dpss(101, 3, 5, false);
  it('tapers', () => {
    ref.tapers.forEach((taper, k) => expect(maxRelErr(res.tapers[k], taper)).toBeLessThan(1e-8));
  });
  it('concentration ratios', () => {
    ref.ratios.forEach((r, k) => expect(Math.abs(res.ratios[k] - r)).toBeLessThan(1e-10));
  });
});

describe('Multitaper TFR matches mne.time_frequency.tfr_array_multitaper', () => {
  it('average power', () => {
    const bank = mt.freqs.map((f, i) => multitaperKernels(mt.sfreq, f, mt.n_cycles[i], mt.time_bandwidth));
    const { power } = tfrKernels(mt.trials, bank);
    mt.power.forEach((row, fi) => expect(maxRelErr(power[fi], row)).toBeLessThan(1e-8));
  });
});

describe('All kernels measure the amplitude of a sinusoid', () => {
  const sfreq = 250;
  const n = 1500;
  const A = 2.5;
  const x = Float64Array.from({ length: n }, (_, i) => A * Math.cos(2 * Math.PI * 20 * (i / sfreq) + 0.3));
  const mid = (p: Float64Array) => p[n / 2];
  it.each([
    ['stft', stftKernel(sfreq, 20, 0.5)],
    ['morlet', morletKernel(sfreq, 20, 7)],
    ['hilbert', hilbertKernel(sfreq, 20, 4)],
  ])('%s', (_, set) => {
    const { power } = tfrKernels([x], [set]);
    expect(Math.sqrt(mid(power[0]))).toBeCloseTo(A, 2);
  });
});

describe('Measured resolution agrees with theory', () => {
  it('Morlet FWHM in time and frequency', () => {
    const r = kernelResolution(morletKernel(1000, 10, 7), 1000);
    expect(r.fwhmTime).toBeCloseTo(fwhmTime(10, 7), 2);
    expect(r.fwhmFreq).toBeCloseTo(fwhmFreq(10, 7), 1);
  });
  it('Hann window: time FWHM is half the window', () => {
    const r = kernelResolution(stftKernel(1000, 20, 0.4), 1000);
    expect(r.fwhmTime).toBeCloseTo(0.2, 2);
  });
  it('Hilbert pass band sets the frequency FWHM', () => {
    const r = kernelResolution(hilbertKernel(250, 20, 6), 250);
    // −6 dB (half amplitude) points sit mid-transition: band + one transition width.
    expect(r.fwhmFreq).toBeCloseTo(6 + 3, 0);
  });
});


describe('Morlet phase convention', () => {
  it('gives the amplitude and the cosine phase of a sinusoid', async () => {
    const { morletKernel, convolveComplex } = await import('../kernels');
    const sf = 250;
    const x = Array.from({ length: 875 }, (_, i) => 3 * Math.cos(2 * Math.PI * 10 * (i / sf - 1.5) + 0.7));
    const z = convolveComplex(x, morletKernel(sf, 10, 5, 'amplitude').kernels[0]);
    const i = 450; // t = 0.3 s
    const expected = ((2 * Math.PI * 10 * (i / sf - 1.5) + 0.7 + Math.PI) % (2 * Math.PI)) - Math.PI;
    expect(Math.hypot(z.re[i], z.im[i])).toBeCloseTo(3, 3);
    expect(Math.atan2(z.im[i], z.re[i])).toBeCloseTo(expected, 3);
  });
});
