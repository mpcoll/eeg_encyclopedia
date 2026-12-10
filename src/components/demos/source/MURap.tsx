/**
 * Simulated: three sources, two of them 18 mm apart in the left central region. Plain MUSIC shows
 * one blob for the close pair, so picking peaks misses a source; RAP-MUSIC takes the best source,
 * projects its topography out of the leadfield and of the signal subspace, and scans again.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { pickMontage, simulateScalp } from '../../../lib/data/sourceModel';
import { dist, toMatrix } from '../../../lib/dsp/dipoleFit';
import { musicScan, prepareMusic, rapMusic } from '../../../lib/dsp/music';
import { labelVertex, mm, pct, useTemplate, vpos } from './dfShared';
import { pickPeaks, threeTimeCourses } from './muShared';
import { rapMusicCode } from './code/music';

const N_TIMES = 200;
type Method = 'music' | 'rap';

export default function MURap() {
  const { tpl, error } = useTemplate({ free: true });
  const [method, setMethod] = useState<Method>('rap');
  const [step, setStep] = useState(1);
  const [snr, setSnr] = useState(5);

  const sources = useMemo(() => {
    if (!tpl) return null;
    const m = tpl.mesh;
    return [labelVertex(m, 'precentral', 'lh', 'crown'), labelVertex(m, 'postcentral', 'lh', 'crown'), labelVertex(m, 'lateraloccipital', 'rh', 'crown')];
  }, [tpl]);

  const res = useMemo(() => {
    if (!tpl?.free || !sources) return null;
    const lf = pickMontage(tpl.fixed, '64', { mesh: tpl.mesh });
    const lfF = pickMontage(tpl.free, '64', { mesh: tpl.mesh });
    const tc = threeTimeCourses(N_TIMES);
    const { data } = simulateScalp(lf, sources.map((v, i) => ({ index: v, amplitude: tc[i] })), { snr, seed: 2 });
    const { Y } = toMatrix(data);
    const prep = prepareMusic({ G: lfF.G, nChan: lfF.nChan, nSrc: lfF.nSrc }, Y, N_TIMES);
    const plain = musicScan(prep, 3);
    const peaks = pickPeaks(tpl.mesh, plain.corr, 3);
    const rap = rapMusic(prep, 3);
    return { plain: plain.corr, peaks, rap };
  }, [tpl, sources, snr]);

  const shown = res ? (method === 'music' ? res.plain : res.rap.steps[step - 1].corr) : null;
  const found = res ? (method === 'music' ? res.peaks : res.rap.steps.slice(0, step).map((s) => s.source)) : [];
  const markers = useMemo(() => {
    if (!tpl || !sources) return [];
    return [
      ...sources.map((v) => ({ vertex: v, color: 'var(--fig-ink)', size: 0.004 })),
      ...found.map((j, i) => ({ vertex: tpl.mesh.ico3[j], color: method === 'rap' && i === found.length - 1 ? 'var(--fig-pos)' : 'var(--fig-neg)', size: 0.003 })),
    ];
  }, [tpl, sources, found.join(','), method]);
  const errs = useMemo(() => {
    if (!tpl || !sources || !found.length) return null;
    return sources.map((v) => Math.min(...found.map((j) => dist(vpos(tpl.mesh, tpl.mesh.ico3[j]), vpos(tpl.mesh, v)))));
  }, [tpl, sources, found.join(',')]);
  const lo = 0.5;

  if (error) return <p className="demo-note">Could not load the template: {error}</p>;

  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Method"
          options={[
            { value: 'music', label: 'MUSIC: three highest peaks' },
            { value: 'rap', label: 'RAP-MUSIC' },
          ]}
          value={method}
          onChange={setMethod}
        />
        {method === 'rap' && <Slider label="Step" value={step} min={1} max={3} step={1} onChange={setStep} />}
        <Slider label="SNR (amplitude)" value={snr} min={1} max={20} step={1} onChange={setSnr} />
      </div>
      <BrainView
        mesh={tpl?.mesh ?? null}
        values={shown}
        colormap="sequential"
        limits={[lo, 1]}
        threshold={lo}
        views={['lateral-left', 'dorsal', 'posterior']}
        columns={3}
        viewAspect={1.1}
        markers={markers}
        colorbar={{ label: method === 'rap' ? `Subspace correlation at step ${step}` : 'Subspace correlation (3-dimensional signal subspace)', format: (v) => v.toFixed(2) }}
        ariaLabel="Scan map on the cortex"
      />
      <p className="demo-note">
        Black: the three true sources. {method === 'rap' ? 'Blue: sources found at earlier steps; orange: the source found at this step.' : 'Blue: the three highest peaks at least 2.5 cm apart.'}
      </p>
      {res && errs && (
        <div className="demo-readout">
          {method === 'rap' ? (
            <span>
              Peak at each step <b>{res.rap.steps.slice(0, step).map((s) => s.peak.toFixed(3)).join(', ')}</b>
            </span>
          ) : (
            <span>
              Peaks <b>{res.peaks.map((j) => res.plain[j].toFixed(3)).join(', ')}</b>
            </span>
          )}
          <span>
            Distance from each true source to the nearest pick: <b>{errs.map((e) => mm(e) + ' mm').join(', ')}</b>
          </span>
          {method === 'rap' && step === 3 && (
            <span>
              GOF of the three dipoles <b>{pct(res.rap.gof)}</b>
            </span>
          )}
        </div>
      )}
      {tpl && sources && (
        <CodeBlock
          code={rapMusicCode({ vertices: sources, fsVertno: tpl.mesh.meta.fs_vertno, nLh: tpl.mesh.nLh, snr, montage: tpl.mesh.montages['64'] })}
          title="MNE-Python: rap_music on the same simulation"
          note="The browser's RAP-MUSIC is checked against mne.beamformer.rap_music and trap_music (same sources, orientations and GOF). Noise differs here (different random generators)."
        />
      )}
    </div>
  );
}
