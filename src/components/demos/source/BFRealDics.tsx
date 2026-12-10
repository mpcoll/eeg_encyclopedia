/**
 * Real data: DICS maps of the alpha/mu and beta desynchronization when participants of the
 * PhysioNet EEG Motor Movement/Imagery dataset open and close (or imagine opening and closing) the
 * left or right fist, against rest. Cross-spectral matrices are precomputed; filters are computed
 * here (common filter from the mean of the two CSDs, unit-noise-gain, 5% regularization).
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import BrainView from '../../source/BrainView';
import CodeBlock from '../CodeBlock';
import { Segmented, Slider, fmt } from '../ui';
import { labelVertices, vertexPlace } from '../../../lib/data/sourceModel';
import { loadEegbciCsd, type CsdBand, type CsdTask, type EegbciCsd } from '../../../lib/data/eegbciCsd';
import { dicsContrast } from '../../../lib/dsp/beamformer';
import { useDeferred, useModel } from './bfShared';
import { realDicsCode } from './code/beamformers';

type Hand = 'left' | 'right';

export default function BFRealDics() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [csd, setCsd] = useState<EegbciCsd | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (ready) loadEegbciCsd().then(setCsd).catch((e) => setErr(String(e?.message ?? e)));
  }, [ready]);
  const { model, error } = useModel(csd ? csd.meta.channels : '64');
  const [subject, setSubject] = useState(0); // 0 = all ten
  const [task, setTask] = useState<CsdTask>('execution');
  const [hand, setHand] = useState<Hand>('right');
  const [band, setBand] = useState<CsdBand>('alpha');
  const cache = useRef(new Map<string, Float64Array>());

  const okModel = model && csd && model.lf.channels.length === csd.meta.channels.length ? model : null;
  const { value: map, busy } = useDeferred(
    okModel && csd
      ? () => {
          const subjects = subject ? [subject] : csd.meta.subjects;
          const acc = new Float64Array(okModel.gain.nSrc);
          for (const s of subjects) {
            const key = `${s}/${task}/${hand}/${band}`;
            let lr = cache.current.get(key);
            if (!lr) {
              lr = dicsContrast(okModel.gain, csd.get(s, task, hand, band), csd.get(s, task, 'rest', band), { reg: 0.05 }).logRatio;
              cache.current.set(key, lr);
            }
            for (let j = 0; j < acc.length; j++) acc[j] += lr[j] / subjects.length;
          }
          const pct = new Float32Array(acc.length);
          let k = 0;
          for (let j = 0; j < acc.length; j++) {
            pct[j] = 100 * (Math.pow(10, acc[j]) - 1);
            if (pct[j] < pct[k]) k = j;
          }
          const mean = (vs: number[]) => vs.reduce((s, v) => s + pct[v], 0) / vs.length;
          const m = okModel.mesh;
          return {
            pct,
            k,
            preL: mean(labelVertices(m, 'precentral', 'lh')),
            preR: mean(labelVertices(m, 'precentral', 'rh')),
          };
        }
      : null,
    [okModel, csd, subject, task, hand, band],
  );

  const lim = useMemo(() => {
    if (!map) return 30;
    let a = 0;
    for (let j = 0; j < map.pct.length; j++) a = Math.max(a, Math.abs(map.pct[j]));
    return Math.max(5, Math.ceil(a / 5) * 5);
  }, [map]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<CsdTask>
          label="Task"
          value={task}
          onChange={setTask}
          options={[
            { value: 'execution', label: 'Open and close the fist' },
            { value: 'imagery', label: 'Imagine it' },
          ]}
        />
        <Segmented<Hand>
          label="Hand"
          value={hand}
          onChange={setHand}
          options={[
            { value: 'left', label: 'Left' },
            { value: 'right', label: 'Right' },
          ]}
        />
        <Segmented<CsdBand>
          label="Band"
          value={band}
          onChange={setBand}
          options={[
            { value: 'alpha', label: 'Alpha/mu 8–13 Hz' },
            { value: 'beta', label: 'Beta 13–30 Hz' },
          ]}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Participant" value={subject} min={0} max={10} step={1} format={(s) => (s ? `S${String(s).padStart(3, '0')}` : 'mean of all ten')} onChange={setSubject} />
      </div>
    </>
  );
  const code = <CodeBlock title="DICS contrast of fist movement against rest, with MNE-Python" code={realDicsCode(subject, task, hand, band)} />;
  if (err || error) return <p className="demo-readout">Could not load the demo data: {err ?? error}</p>;
  const contra = hand === 'right' ? 'left' : 'right';
  return (
    <div>
      {controls}
      <BrainView
        mesh={okModel?.mesh ?? null}
        values={map?.pct ?? null}
        colormap="diverging"
        limits={[-lim, lim]}
        threshold={map ? 0.4 * Math.abs(map.pct[map.k]) : undefined}
        views={['lateral-left', 'dorsal', 'lateral-right']}
        columns={3}
        colorbar={{ label: 'power change from rest', unit: '%', format: (v) => fmt(v, 0) }}
        ariaLabel="DICS map of the change in band power from rest"
      />
      {okModel && map && !busy ? (
        <div className="demo-readout">
          <span>
            largest decrease <b>{fmt(map.pct[map.k], 3)}%</b> in the <b>{vertexPlace(okModel.mesh, map.k)}</b>
          </span>
          <span>
            mean over the precentral gyrus: left <b>{fmt(map.preL, 3)}%</b>, right <b>{fmt(map.preR, 3)}%</b> (contralateral = {contra})
          </span>
        </div>
      ) : (
        <p className="demo-readout">Computing…</p>
      )}
      {code}
    </div>
  );
}
