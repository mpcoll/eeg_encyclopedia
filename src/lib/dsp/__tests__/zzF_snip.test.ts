import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { psfCtfCode, metricMapsCode, classicHaukCode } from '../../../components/demos/source/code/resolution';
import { arenaCode, realN170Code } from '../../../components/demos/source/code/compareInverse';
const D = '/tmp/claude-0/s/893837794733/scratchpad/src/F/py/';
const ext = [32,70,135,136,138,140,300,301,302,303,304,305,306,346,414,415,416,417,564,565,566,574,575,780,781,782,783,784,785,786,933,934,935,936,1248,1249,1250,1251,1252,1253,1254,1262,1266,1267,1268,1269,1270,1271,1272,1277,1279,1281,1687,1688,1692,1693,1694,1695,1696,1697,1698,1699,1700,1701,1702,1703,1704,1774,1926,1928,1929,1931,1932,1933,1934,1935,2325,2326,2333,2334,2335,2336,2337,2338,2339,2352,2353,2354,2356,2357,2358,2359,2360,2361,2362];
it('snips', () => {
  for (const m of ['dSPM', 'sLORETA', 'LCMV', 'MNE0'] as const) writeFileSync(D + `psf_${m}.py`, psfCtfCode(m, 994) + `\nv = 753\nfor name, f in (("PSF", R[:, v]), ("CTF", R[v, :])):\n    ple, sd = metrics(f, v)\n    print(name, v, f"{ple:.1f} {sd:.1f} {abs(f[v]) / np.abs(f).max():.3f}")\n`);
  writeFileSync(D + 'maps_64_dSPM_psf.py', metricMapsCode('dSPM', 'psf', '64'));
  writeFileSync(D + 'maps_19_MNE_ctf.py', metricMapsCode('MNE', 'ctf', '19'));
  writeFileSync(D + 'maps_64_LCMV_psf.py', metricMapsCode('LCMV', 'psf', '64'));
  writeFileSync(D + 'hauk_insula.py', classicHaukCode(753, 1277));
  writeFileSync(D + 'arena_corr_exact.py', arenaCode({ scenario: 'correlated', snr: 3, data: 'exact', vertices: [[2287], [3157]], rho: 0.98 }));
  writeFileSync(D + 'arena_corr_rec.py', arenaCode({ scenario: 'correlated', snr: 3, data: 'recording', vertices: [[2287], [3157]], rho: 0.98 }));
  writeFileSync(D + 'arena_ext_exact.py', arenaCode({ scenario: 'extended', snr: 3, data: 'exact', vertices: [ext], rho: 0 }));
  writeFileSync(D + 'arena_deep_exact.py', arenaCode({ scenario: 'deep', snr: 10, data: 'exact', vertices: [[753]], rho: 0 }));
  writeFileSync(D + 'n170.py', realN170Code());
});
