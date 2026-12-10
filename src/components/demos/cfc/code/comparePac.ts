/** Python code panel for the compare-pac arena (same simulation, seeds and surrogates as the browser). */
import type { Scenario } from '../../../../lib/dsp/pacArena';
import { PAC_PIPE_PY, PAC_SIM_PY } from './pac';

function simArgs(sim: Scenario['conditions'][number]['sim']): string {
  const a: string[] = [`coupling=${(sim.coupling ?? 0).toFixed(2)}`];
  if (sim.couplingShape === 'bi') a.push('shape="bi"');
  if (sim.sharpness) a.push(`sharpness=${sim.sharpness.toFixed(1)}`);
  if (sim.n) a.push(`n=${sim.n}`);
  if (sim.fastAmp !== undefined) a.push(`fast_amp=${sim.fastAmp}`);
  if (sim.slowAmp !== undefined) a.push(`slow_amp=${sim.slowAmp}`);
  return a.join(', ');
}

export function arenaCode(sc: Scenario, nRep: number, nSurr: number): string {
  const conds = sc.conditions.map((c) => `    ${JSON.stringify(c.label)}: dict(${simArgs(c.sim)}),`).join('\n');
  return `${PAC_SIM_PY}${PAC_PIPE_PY}

sfreq = 512
conditions = {
${conds}
}
for label, kw in conditions.items():
    rows = []
    for rep in range(${nRep}):
        x = simulate_pac(seed=1000 + rep, **kw)
        edge = sfreq if len(x) >= 8192 else sfreq // 2
        phase, amp, amp_phase = pac_signals(x, sfreq, 6, 80, 14.0, edge)  # 80 +/- 7 Hz
        shifts = browser_shifts(len(amp), ${nSurr}, min(sfreq, len(amp) // 4), seed=500 + rep)
        rows.append(surrogate_test(phase, amp, amp_phase, shifts))
    print(label)
    for name in rows[0]:
        v = np.array([r[name][0] for r in rows])
        z = np.array([r[name][1] for r in rows])
        det = np.mean([r[name][2] < 0.05 for r in rows])
        print(f"  {name:9s} {v.mean():.3g} +/- {v.std(ddof=1):.2g}  mean z {z.mean():5.1f}  p<.05 in {det:.0%}")
`;
}
