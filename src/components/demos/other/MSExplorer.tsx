/**
 * Microstate analysis of one recording, in the browser: GFP peaks, modified k-means for
 * k = 2..8 (20 random starts each), class maps, back-fitting with smoothing, and the
 * temporal parameters. Same algorithms as pycrostates (src/lib/dsp/microstates.ts).
 */
import { useEffect, useMemo, useState } from 'react';
import { loadMsEegbci, type MsCondition, type MsData } from '../../../lib/data/msEegbci';
import { loadSourceMesh, type SourceMesh } from '../../../lib/data/sourceModel';
import {
  backfit,
  gfp as gfpOf,
  gfpPeaks,
  goodMask,
  labelledGev,
  modKMeans,
  segmentationParams,
  transitionMatrix,
  type KMeansRun,
} from '../../../lib/dsp/microstates';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider } from '../ui';

const fmt = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '–');
import { GfpTrace, MSMap, MS_COLORS, matchToGroup } from './msShared';
import { msExplorerCode } from './code/microstates';

const KS = [2, 3, 4, 5, 6, 7, 8];
const N_INIT = 20;
const SEED = 42;

export default function MSExplorer() {
  const [d, setD] = useState<MsData | null>(null);
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [err, setErr] = useState('');
  const [cond, setCond] = useState<MsCondition>('closed');
  const [k, setK] = useState(4);
  const [factor, setFactor] = useState(10);
  const [half, setHalf] = useState(5);
  const [t0, setT0] = useState(8);
  const [fits, setFits] = useState<Record<string, KMeansRun[]>>({});

  useEffect(() => {
    Promise.all([loadMsEegbci(), loadSourceMesh()])
      .then(([a, b]) => {
        setD(a);
        setMesh(b);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  const prep = useMemo(() => {
    if (!d) return null;
    const data = d.data[cond];
    const mask = goodMask(d.meta.n_times, d.meta.bad_intervals[cond]);
    const pk = gfpPeaks(data, mask, 2);
    let nGood = 0;
    mask.forEach((v) => (nGood += v));
    return { data, mask, pk, g: gfpOf(data), nGood };
  }, [d, cond]);

  // fit k = 2..8 one at a time so the page stays responsive
  useEffect(() => {
    if (!prep || fits[cond]?.length === KS.length) return;
    let cancelled = false;
    const done: KMeansRun[] = fits[cond] ? [...fits[cond]] : [];
    const step = () => {
      if (cancelled) return;
      const kk = KS[done.length];
      done.push(modKMeans(prep.pk.X, prep.pk.nCh, kk, { nInit: N_INIT, seed: SEED }));
      setFits((f) => ({ ...f, [cond]: [...done] }));
      if (done.length < KS.length) setTimeout(step, 0);
    };
    const t = setTimeout(step, 30);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [prep, cond]); // eslint-disable-line react-hooks/exhaustive-deps

  const fit = fits[cond]?.[KS.indexOf(k)];

  const res = useMemo(() => {
    if (!d || !prep || !fit) return null;
    const nCh = d.meta.channels.length;
    const m = matchToGroup(fit.maps, d.meta.group.maps, nCh);
    // display maps with the polarity of the matching group map
    const shown = m.order.map((i) => {
      const s = m.signedR[i] < 0 ? -1 : 1;
      return Array.from(fit.maps.subarray(i * nCh, (i + 1) * nCh), (v) => s * v);
    });
    const name = (i: number) => (m.groupOf[i] >= 0 ? d.meta.group.class_names[m.groupOf[i]] : `other ${m.order.indexOf(i) - Math.min(4, k) + 1}`);
    const color = (i: number) => MS_COLORS[m.order.indexOf(i)];
    const labels = backfit(prep.data, fit.maps, { factor, halfWindow: half, rejectEdges: true, mask: prep.mask });
    const params = segmentationParams(labels, prep.data, fit.maps, d.meta.sfreq);
    const trans = transitionMatrix(labels, k);
    const gevAll = labelledGev(labels, prep.data, fit.maps);
    let nLab = 0;
    labels.forEach((v) => v >= 0 && nLab++);
    return { m, shown, name, color, labels, params, trans, gevAll, nLab };
  }, [d, prep, fit, factor, half, k]);

  if (err) return <p className="demo-note">Could not load the demo data: {err}</p>;
  if (!d || !mesh || !prep) return <p className="demo-note">Loading 25 s of 64-channel EEG and the head model…</p>;

  const sf = d.meta.sfreq;
  const gevs = (fits[cond] ?? []).map((f) => f.gev);
  const dur = d.meta.n_times / sf;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Condition"
          options={[
            { value: 'closed', label: 'Eyes closed' },
            { value: 'open', label: 'Eyes open' },
          ]}
          value={cond}
          onChange={setCond}
        />
        <Slider label="Number of classes k" min={2} max={8} step={1} value={k} onChange={setK} />
        <Slider label="Smoothing factor λ (0 = none)" min={0} max={10} step={1} value={factor} onChange={setFactor} />
        <Slider label="Smoothing half-window" min={1} max={10} step={1} value={half} format={(v) => `${v} samples (${Math.round((v / 128) * 1000)} ms)`} onChange={setHalf} />
      </div>

      {res && fit ? (
        <>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginTop: '0.6rem' }}>
            {res.m.order.map((i, j) => (
              <MSMap
                key={`${cond}-${k}-${j}`}
                mesh={mesh}
                channels={d.meta.channels}
                values={res.shown[j]}
                label={res.name(i)}
                color={res.color(i)}
                sub={res.m.groupOf[i] >= 0 ? `r = ${fmt(Math.abs(res.m.signedR[i]), 2)} with group` : 'no group match'}
              />
            ))}
          </div>
          <GfpTrace
            title={`GFP with the back-fitted class of each sample (${t0}–${t0 + 4} s of the 25 s shown; hatched: excluded)`}
            gfp={prep.g}
            labels={res.labels}
            colorOf={res.color}
            mask={prep.mask}
            peaks={prep.pk.idx}
            sfreq={sf}
            t0={t0}
            t1={t0 + 4}
          />
          <div className="demo-controls">
            <Slider label="Window start" min={0} max={dur - 4} step={0.5} unit="s" value={t0} onChange={setT0} />
          </div>
          <div className="demo-row">
            <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
              <table className="demo-table">
                <thead>
                  <tr>
                    <th style={{ textAlign: 'left' }}>Class</th>
                    <th>Mean duration (ms)</th>
                    <th>Occurrence (/s)</th>
                    <th>Coverage (%)</th>
                  </tr>
                </thead>
                <tbody>
                  {res.m.order.map((i) => (
                    <tr key={i}>
                      <td>
                        <span style={{ display: 'inline-block', width: 10, height: 10, background: res.color(i), marginRight: 6, borderRadius: 2 }} />
                        {res.name(i)}
                      </td>
                      <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)' }}>{fmt(res.params[i].meandurs * 1000, 0)}</td>
                      <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)' }}>{fmt(res.params[i].occurrences, 2)}</td>
                      <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)' }}>{fmt(res.params[i].timecov * 100, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
              <table className="demo-table">
                <thead>
                  <tr>
                    <th style={{ textAlign: 'left' }}>From \ to</th>
                    {res.m.order.map((i) => (
                      <th key={i}>{res.name(i).replace('other ', '#')}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {res.m.order.map((i) => (
                    <tr key={i}>
                      <td>{res.name(i)}</td>
                      {res.m.order.map((j) => (
                        <td key={j} style={{ textAlign: 'right', fontFamily: 'var(--font-mono)', color: i === j ? 'var(--text-muted)' : undefined }}>
                          {i === j ? '–' : fmt(res.trans[i][j], 2)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="demo-note">Transition probabilities between successive segments (rows sum to 1).</p>
            </div>
          </div>
          <div className="demo-readout">
            <span>
              GFP peaks clustered: <b>{prep.pk.idx.length}</b> of <b>{prep.nGood}</b> good samples
            </span>
            <span>
              GEV at the peaks: <b>{fmt(fit.gev * 100, 1)}%</b>
            </span>
            <span>
              GEV, all labelled samples: <b>{fmt(res.gevAll * 100, 1)}%</b>
            </span>
            <span>
              labelled: <b>{fmt((res.nLab / d.meta.n_times) * 100, 0)}%</b> of the 25 s
            </span>
          </div>
        </>
      ) : (
        <p className="demo-note">Clustering… ({(fits[cond] ?? []).length} of {KS.length} values of k done)</p>
      )}

      <div className="demo-row">
        <LinePlot
          title="Explained variance at the GFP peaks against k"
          x={KS.slice(0, gevs.length)}
          series={[{ y: gevs.map((v) => v * 100), color: 'var(--accent)' }]}
          dots={gevs.map((v, i) => ({ x: KS[i], y: v * 100, color: KS[i] === k ? 'var(--c-pitfall)' : 'var(--accent)' }))}
          xDomain={[2, 8]}
          yDomain={[40, 90]}
          xLabel="Number of classes k"
          yLabel="GEV (%)"
          height={220}
          width={420}
        />
        <LinePlot
          title="Gain in GEV from each extra class"
          x={KS.slice(1, gevs.length)}
          series={[{ y: gevs.slice(1).map((v, i) => (v - gevs[i]) * 100), color: 'var(--accent)' }]}
          dots={gevs.slice(1).map((v, i) => ({ x: KS[i + 1], y: (v - gevs[i]) * 100 }))}
          xDomain={[2, 8]}
          yDomain={[0, 15]}
          xLabel="Number of classes k"
          yLabel="Added GEV (points)"
          height={220}
          width={420}
        />
      </div>
      <CodeBlock
        code={msExplorerCode({ cond, k, factor, half })}
        title="Python (MNE + pycrostates): the same recording and analysis"
        note="pycrostates draws its 100 random starts with numpy; the browser draws 20 with its own generator. On this recording the GEV at the peaks agrees within 0.2 percentage points for every k, and the maps are the same (r ≥ 0.98) up to k = 5 in both conditions; at higher k, different sets of maps explain the peaks almost equally well and the two programs may settle on different ones. Back-fitted durations and coverages agree within about 10 ms and 1 point at k = 4 (checked by running this code; the repository’s tests check the algorithms on fixed starts)."
      />
    </div>
  );
}
