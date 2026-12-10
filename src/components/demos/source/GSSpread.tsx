/**
 * Simulated: one true source (a single ico-3 source) in every participant, noise from the real
 * ERP CORE N170 noise covariance, dSPM on the 28 ERP CORE electrodes, and the same cluster test as
 * on the real data. Where does "significant" end up?
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { vertexDistance } from '../../../lib/data/sourceModel';
import { allLabels, clusterTest1samp, ico3Adjacency, tQuantile } from '../../../lib/dsp/sourceAnalysis';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider } from '../ui';
import { groupSpreadCode } from './code/sourceGroupStats';
import { simulateGroup } from './gsSim';
import { labelCentre } from './REModes';
import { useN170, useReady, useTemplate } from './saHooks';
import { cachedMinNorm, cachedMontage } from './saShared';

export const GSP_SOURCES: { name: string; hemi: 0 | 1; title: string }[] = [
  { name: 'superiorparietal', hemi: 1, title: 'superior parietal (R)' },
  { name: 'fusiform', hemi: 1, title: 'fusiform (R)' },
  { name: 'superiortemporal', hemi: 0, title: 'superior temporal (L)' },
];
export const GSP_N = ['12', '24', '48'] as const;
export const GSP_JITTER = ['0', '10', '15'] as const;
export const GSP_P = 0.01;
export const GSP_PERM = 500;

export default function GSSpread() {
  const ready = useReady();
  const { mesh, lf } = useTemplate();
  const { n170 } = useN170();
  const [src, setSrc] = useState(0);
  const [nS, setNS] = useState<(typeof GSP_N)[number]>('24');
  const [amp, setAmp] = useState(15);
  const [jitter, setJitter] = useState<(typeof GSP_JITTER)[number]>('0');

  const base = useMemo(() => {
    if (!ready || !mesh || !lf || !n170) return null;
    const lfm = cachedMontage(lf, n170.channels, 'erpcore28');
    const op = cachedMinNorm('erpcore28-n170cov', lfm, n170.noiseCov, 'dSPM');
    return { lfm, op, adj: ico3Adjacency(mesh), labels: allLabels(mesh) };
  }, [ready, mesh, lf, n170]);
  const source = useMemo(() => {
    if (!mesh || !base) return null;
    const S = GSP_SOURCES[src];
    const c4 = labelCentre(mesh, base.labels.find((l) => l.name === S.name && l.hemi === S.hemi)!.verts);
    const ico3 = Array.from(mesh.ico3);
    return ico3.reduce((b, v) => (vertexDistance(mesh, v, c4) < vertexDistance(mesh, b, c4) ? v : b), ico3[0]);
  }, [mesh, base, src]);

  const res = useMemo(() => {
    if (!mesh || !base || !n170 || source === null) return null;
    const X = simulateGroup(mesh, base.lfm, base.op, n170.noiseCov, { nSubjects: Number(nS), amp, jitter: Number(jitter) / 1000, source, seed: 5 });
    const thr = tQuantile(GSP_P, X.length - 1);
    const test = clusterTest1samp(X, { threshold: thr, adjacency: base.adj, nPermutations: GSP_PERM, seed: 1 });
    const sig = test.clusters.map((c, i) => ({ c, p: test.pvals[i] })).filter((x) => x.p < 0.05);
    const values = new Float32Array(mesh.ico3.length);
    for (const { c } of sig) for (const k of c.idx) values[k] = test.t[k];
    const verts = sig.flatMap((x) => x.c.idx.map((k) => mesh.ico3[k]));
    const maxD = verts.length ? Math.max(...verts.map((v) => vertexDistance(mesh, v, source))) : 0;
    const labs = new Set(verts.map((v) => (mesh.label[v] >= 0 ? mesh.label[v] * 2 + mesh.hemi[v] : -1 - mesh.hemi[v])));
    const hit = verts.includes(source);
    const tmax = Math.max(1e-6, ...Array.from(test.t, Math.abs));
    let pk = 0;
    for (let k = 0; k < test.t.length; k++) if (Math.abs(test.t[k]) > Math.abs(test.t[pk])) pk = k;
    return { values, nSig: sig.length, nPos: sig.filter((x) => x.c.stat > 0).length, nVert: verts.length, maxD, nLab: labs.size, hit, tmax, peakD: vertexDistance(mesh, mesh.ico3[pk], source), thr };
  }, [mesh, base, n170, source, nS, amp, jitter]);
  const markers = useMemo(() => (source !== null ? [{ vertex: source, color: 'var(--fig-accent)', label: 'true source', ghost: false }] : []), [source]);
  const views = useMemo(() => (GSP_SOURCES[src].hemi ? ['lateral-right', 'medial-right', 'ventral', 'lateral-left'] : ['lateral-left', 'medial-left', 'ventral', 'lateral-right']) as ('lateral-left' | 'lateral-right' | 'medial-left' | 'medial-right' | 'ventral')[], [src]);

  return (
    <div>
      <div className="demo-controls">
        <div>
          <div className="demo-sub">True source</div>
          <select value={src} onChange={(e) => setSrc(Number(e.target.value))} aria-label="True source">
            {GSP_SOURCES.map((s, k) => (
              <option key={k} value={k}>
                {s.title}
              </option>
            ))}
          </select>
        </div>
        <Segmented label="Participants" options={GSP_N.map((v) => ({ value: v, label: v }))} value={nS} onChange={setNS} />
        <Segmented label="Anatomical jitter (mm)" options={GSP_JITTER.map((v) => ({ value: v, label: v }))} value={jitter} onChange={setJitter} />
      </div>
      <div className="demo-controls">
        <Slider label="Mean source amplitude" value={amp} min={0} max={30} step={5} unit="nA·m" onChange={setAmp} />
      </div>
      <BrainView
        mesh={mesh}
        values={res?.values ?? null}
        limits={res ? [-res.tmax, res.tmax] : undefined}
        threshold={1e-6}
        surface="inflated"
        views={views}
        columns={2}
        markers={markers}
        colorbar={{ label: 't, significant clusters only' }}
        ariaLabel="Significant clusters of a simulated group analysis, with the true source marked"
      />
      {res ? (
        <>
          <div className="demo-readout">
            <span>
              significant clusters: <b>{res.nSig}</b> ({res.nPos} positive, {res.nSig - res.nPos} negative)
            </span>
            <span>
              sources in them: <b>{res.nVert}</b> of 1284, in <b>{res.nLab}</b> labels
            </span>
            <span>
              farthest from the true source: <b>{(res.maxD * 100).toFixed(1)} cm</b>
            </span>
            <span>
              true source inside: <b>{res.hit ? 'yes' : 'no'}</b>; peak |t| {(res.peakD * 100).toFixed(1)} cm away
            </span>
          </div>
          <p className="demo-note">
            Simulated: one source current along the cortical normal in every participant (amplitude {amp} nA·m ± 30%), {jitter === '0' ? 'at the same place' : `displaced by up to ${jitter} mm`}, plus noise drawn from the
            real ERP CORE noise covariance of an average; dSPM on the 28 ERP CORE electrodes; clusters at p &lt; {GSP_P} (|t| &gt; {res.thr.toFixed(2)}), {GSP_PERM} sign
            flips, significant at p &lt; .05.
          </p>
        </>
      ) : (
        <p className="demo-note">Loading…</p>
      )}
      <CodeBlock code={groupSpreadCode(GSP_SOURCES[src], Number(nS), amp, Number(jitter))} title="MNE-Python: the same simulation" />
    </div>
  );
}
