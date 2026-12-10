/**
 * Classic result (Akalin Acar & Makeig, 2013): dipoles simulated with one brain-to-skull
 * conductivity ratio and fitted with another are mislocated, systematically towards or away from
 * the scalp. Fits precomputed with mne.fit_dipole at the 1284 ico-3 sources (64 electrodes).
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { useSourceModel } from '../../source/useSourceModel';
import { Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { nearestIco3, vertexPlace, type HeadModels } from '../../../lib/data/sourceModel';
import { useHeadModels } from './useHeadModels';
import { wrongModelCode } from './code/headModels';

type True = 'bem25' | 'bem50';
const ASSUMED: Record<True, { value: string; label: string }[]> = {
  bem25: [
    { value: 'bem80', label: 'BEM 1:80' },
    { value: 'bem50', label: 'BEM 1:50' },
    { value: 'bem15', label: 'BEM 1:15' },
  ],
  bem50: [
    { value: 'bem80', label: 'BEM 1:80' },
    { value: 'bem25', label: 'BEM 1:25' },
    { value: 'bem15', label: 'BEM 1:15' },
    { value: 'sphere', label: 'Sphere (1:50)' },
  ],
};

/** Error statistics of one true/assumed pair. */
export function fitStats(hm: HeadModels, rr: Float32Array | Float64Array, ico3: ArrayLike<number>, key: string) {
  const { disp, gof } = hm.fits[key];
  const n = hm.nSrc;
  const c = hm.sphereCentre;
  const err = new Float32Array(n);
  let out = 0, radSum = 0;
  for (let k = 0; k < n; k++) {
    const d = [disp[3 * k], disp[3 * k + 1], disp[3 * k + 2]];
    err[k] = Math.hypot(d[0], d[1], d[2]) * 1000;
    const v = ico3[k];
    const u = [rr[3 * v] - c[0], rr[3 * v + 1] - c[1], rr[3 * v + 2] - c[2]];
    const l = Math.hypot(u[0], u[1], u[2]);
    const rad = ((d[0] * u[0] + d[1] * u[1] + d[2] * u[2]) / l) * 1000;
    radSum += rad;
    if (rad > 0) out++;
  }
  const sorted = Float32Array.from(err).sort();
  const g = Float32Array.from(gof).sort();
  return { err, mean: err.reduce((a, b) => a + b, 0) / n, median: sorted[Math.floor(n / 2)], max: sorted[n - 1], outward: out / n, radial: radSum / n, gof: g[Math.floor(n / 2)] };
}

export default function HMWrongModel() {
  const { mesh } = useSourceModel();
  const { hm } = useHeadModels();
  const [truth, setTruth] = useState<True>('bem25');
  const [assumed, setAssumed] = useState('bem80');
  const [k, setK] = useState<number | null>(null);
  const key = `${truth}_${ASSUMED[truth].some((o) => o.value === assumed) ? assumed : ASSUMED[truth][0].value}`;
  const st = useMemo(() => (hm && mesh ? fitStats(hm, mesh.pos, mesh.ico3, key) : null), [hm, mesh, key]);
  const sel = k ?? (mesh ? nearestIco3(mesh, 1253) : 0);
  const markers = useMemo(() => {
    if (!hm || !mesh) return [];
    const v = mesh.ico3[sel];
    const { disp } = hm.fits[key];
    const p: [number, number, number] = [mesh.pos[3 * v], mesh.pos[3 * v + 1], mesh.pos[3 * v + 2]];
    const d: [number, number, number] = [disp[3 * sel], disp[3 * sel + 1], disp[3 * sel + 2]];
    const l = Math.hypot(...d);
    return [
      { pos: p, color: 'var(--fig-ink)', size: 0.0025 },
      ...(l > 0.0005 ? [{ pos: p, kind: 'arrow' as const, dir: d, size: l, color: 'var(--fig-pos)' }] : []),
    ];
  }, [hm, mesh, key, sel]);
  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented
          label="The real head (brain:skull)"
          options={[
            { value: 'bem25', label: '1:25' },
            { value: 'bem50', label: '1:50' },
          ]}
          value={truth}
          onChange={(t) => {
            setTruth(t);
            setAssumed(ASSUMED[t][0].value);
          }}
        />
        <Segmented label="The model used for the fit" options={ASSUMED[truth]} value={key.split('_')[1]} onChange={setAssumed} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <BrainView
            mesh={mesh}
            surface="white"
            values={st?.err ?? null}
            colormap="sequential"
            limits={[0, 30]}
            views={['lateral-left', 'medial-left', 'dorsal']}
            columns={2}
            markers={markers}
            onPick={(u) => mesh && setK(nearestIco3(mesh, u))}
            colorbar={{ label: 'Localization error', unit: 'mm', format: (x) => x.toFixed(0) }}
            ariaLabel="Localization error of every source on the white-matter surface"
          />
        </div>
        <div>
          {st && mesh && hm ? (
            <ul className="demo-note" style={{ paddingLeft: '1.1rem', marginTop: 0 }}>
              <li>Mean error {fmt(st.mean, 2)} mm (median {fmt(st.median, 2)}, maximum {fmt(st.max, 2)} mm).</li>
              <li>
                {Math.round(100 * st.outward)}% of the fits move {st.radial > 0 ? 'outward, towards the scalp' : 'inward, towards the centre of the head'} (mean radial shift {st.radial > 0 ? '+' : '−'}
                {fmt(Math.abs(st.radial), 2)} mm).
              </li>
              <li>Median goodness of fit {fmt(st.gof, 3)}%: the wrong model still explains almost all of the data.</li>
              <li>
                Selected: {vertexPlace(mesh, mesh.ico3[sel])}, error {fmt(st.err[sel], 2)} mm (arrow: from the true source to the fit).
              </li>
            </ul>
          ) : (
            <p className="demo-note">Loading…</p>
          )}
        </div>
      </div>
      <CodeBlock code={wrongModelCode({ truth, assumed: key.split('_')[1] })} />
    </div>
  );
}
