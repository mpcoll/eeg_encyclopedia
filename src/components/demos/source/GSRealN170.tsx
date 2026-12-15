/**
 * Real data: the ERP CORE N170 face effect (faces − cars, 110–150 ms) of 37 participants,
 * estimated with dSPM on the fsaverage template, then a one-sample spatial cluster permutation
 * test over the 1284 ico-3 sources. Signed estimates (fixed orientation, one anatomy for everyone)
 * or magnitudes (|faces| − |cars|).
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { allLabels, clusterTest1samp, ico3Adjacency, tQuantile } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { Checkbox, Segmented } from '../ui';
import { groupRealCode } from './code/sourceGroupStats';
import { useN170, useReady, useTemplate } from './saHooks';
import { applyRows, cachedMinNorm, cachedMontage, type N170Source } from './saShared';
import type { LinearInverse } from '../../../lib/dsp/inverse';
import type { SourceMesh } from '../../../lib/data/sourceModel';

export type GsMeasure = 'signed' | 'magnitude';
export const GS_PS = ['0.05', '0.01', '0.001'] as const;
export type GsP = (typeof GS_PS)[number];

/** Each participant's effect at the ico-3 sources, in the authors' N170 window. */
export function participantMaps(mesh: SourceMesh, op: LinearInverse, n170: N170Source, measure: GsMeasure): Float64Array[] {
  const ico3 = Array.from(mesh.ico3);
  const ti = Array.from(n170.times)
    .map((t, i) => [t * 1000, i] as const)
    .filter(([t]) => t >= n170.window[0] && t <= n170.window[1])
    .map(([, i]) => i);
  const win = (x: Float64Array[]) => x.map((r) => Float64Array.from(ti, (i) => r[i]));
  return n170.data[0].map((faces, s) => {
    const cars = n170.data[1][s];
    if (measure === 'signed') {
      const d = faces.map((r, c) => [ti.reduce((a, i) => a + r[i] - cars[c][i], 0) / ti.length]);
      return Float64Array.from(applyRows(op, ico3, d), (r) => r[0]);
    }
    const ef = applyRows(op, ico3, win(faces));
    const ec = applyRows(op, ico3, win(cars));
    return Float64Array.from(ef, (r, k) => (r.reduce((a, v) => a + Math.abs(v), 0) - ec[k].reduce((a, v) => a + Math.abs(v), 0)) / ti.length);
  });
}

export default function GSRealN170() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const { n170 } = useN170();
  const [measure, setMeasure] = useState<GsMeasure>('signed');
  const [p, setP] = useState<GsP>('0.01');
  const [onlySig, setOnlySig] = useState(true);

  const maps = useMemo(() => {
    if (!ready || !mesh || !lf || !n170) return null;
    const lfm = cachedMontage(lf, n170.channels, 'erpcore28');
    const op = cachedMinNorm('erpcore28-n170cov', lfm, n170.noiseCov, 'dSPM');
    return participantMaps(mesh, op, n170, measure);
  }, [ready, mesh, lf, n170, measure]);
  const adj = useMemo(() => (mesh ? ico3Adjacency(mesh) : null), [mesh]);
  const test = useMemo(() => {
    if (!maps || !adj) return null;
    const thr = tQuantile(Number(p), maps.length - 1);
    return { thr, ...clusterTest1samp(maps, { threshold: thr, adjacency: adj, nPermutations: 1000, seed: 1 }) };
  }, [maps, adj, p]);
  const labels = useMemo(() => (mesh ? allLabels(mesh) : null), [mesh]);

  const view = useMemo(() => {
    if (!test || !mesh || !labels) return null;
    const sig = test.clusters.map((c, i) => ({ c, p: test.pvals[i] })).filter((x) => x.p < 0.05).sort((a, b) => Math.abs(b.c.stat) - Math.abs(a.c.stat));
    const values = new Float32Array(mesh.ico3.length);
    if (onlySig) for (const { c } of sig) for (const k of c.idx) values[k] = test.t[k];
    else values.set(test.t);
    const name = (v: number) => (mesh.label[v] >= 0 ? `${mesh.labelNames[mesh.label[v]]} (${mesh.hemi[v] ? 'R' : 'L'})` : `medial wall (${mesh.hemi[v] ? 'R' : 'L'})`);
    const rows = sig.map(({ c, p: pv }) => {
      const peak = c.idx.reduce((a, k) => (Math.abs(test.t[k]) > Math.abs(test.t[a]) ? k : a), c.idx[0]);
      const labs = new Set(c.idx.map((k) => mesh.label[mesh.ico3[k]] * 2 + mesh.hemi[mesh.ico3[k]]));
      return { sign: c.stat > 0 ? '+' : '−', n: c.idx.length, p: pv, peak: name(mesh.ico3[peak]), nLab: labs.size };
    });
    return { values, rows, tmax: Math.max(...Array.from(test.t, Math.abs)) };
  }, [test, mesh, labels, onlySig]);

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="What is tested"
          options={[
            { value: 'signed', label: 'signed dSPM' },
            { value: 'magnitude', label: '|faces| − |cars|' },
          ]}
          value={measure}
          onChange={setMeasure}
        />
        <Segmented label="Cluster-forming threshold (p, two-sided)" options={GS_PS.map((v) => ({ value: v, label: v }))} value={p} onChange={setP} />
        <Checkbox label="Show only significant clusters" checked={onlySig} onChange={setOnlySig} />
      </div>
      <BrainView
        mesh={mesh}
        values={view?.values ?? null}
        limits={view ? [-view.tmax, view.tmax] : undefined}
        threshold={onlySig ? 1e-6 : test?.thr}
        surface="inflated"
        views={['lateral-left', 'lateral-right', 'ventral', 'medial-right']}
        columns={2}
        colorbar={{ label: 't (37 participants)' }}
        ariaLabel="Group t map of the face effect with significant clusters"
      />
      {view && test ? (
        <>
          <div className="demo-readout">
            <span>
              cluster-forming |t| &gt; <b>{test.thr.toFixed(2)}</b>
            </span>
            <span>
              clusters formed: <b>{test.clusters.length}</b>, significant (p &lt; .05): <b>{view.rows.length}</b>
            </span>
            <span>
              largest |t|: <b>{view.tmax.toFixed(2)}</b>
            </span>
          </div>
          {view.rows.length > 0 && (
            <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
            <table className="demo-table" style={{ fontSize: '0.85rem', marginTop: '0.4rem' }}>
              <thead>
                <tr>
                  <th>sign</th>
                  <th>sources</th>
                  <th>p</th>
                  <th>peak in</th>
                  <th>labels spanned</th>
                </tr>
              </thead>
              <tbody>
                {view.rows.slice(0, 8).map((r, i) => (
                  <tr key={i}>
                    <td>{r.sign}</td>
                    <td>{r.n}</td>
                    <td>{r.p < 0.001 ? '< .001' : r.p.toFixed(3).replace(/^0/, '')}</td>
                    <td>{r.peak}</td>
                    <td>{r.nLab}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
          )}
          <p className="demo-note">
            Real data: ERP CORE N170, 37 participants, 28 electrodes on the fsaverage template, dSPM (noise covariance of the averages’ baselines), mean over 110–150 ms,
            1284 ico-3 sources. One-sample t-test against zero, clusters of neighbouring sources above threshold, 1000 random sign flips. Sources are about 1 cm apart; the
            table lists the {Math.min(8, view.rows.length)} largest significant clusters.
          </p>
        </>
      ) : (
        <p className="demo-note">Loading ERP CORE and the template…</p>
      )}
      <CodeBlock code={groupRealCode(measure, p)} title="MNE-Python: the same test" />
    </div>
  );
}
