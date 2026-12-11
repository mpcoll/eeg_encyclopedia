/**
 * Lehmann et al. (1987) in miniature: the maps at successive GFP peaks of eyes-closed EEG keep
 * the same configuration for a while, with a polarity that reverses with the alpha cycle, then
 * jump to another configuration.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadMsEegbci, type MsCondition, type MsData } from '../../../lib/data/msEegbci';
import { loadSourceMesh, type SourceMesh } from '../../../lib/data/sourceModel';
import { corr, gfp as gfpOf, gfpPeaks, goodMask } from '../../../lib/dsp/microstates';
import { Segmented, Slider } from '../ui';

const fmt = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '–');
import { GfpTrace, MSMap } from './msShared';

const WIN = 0.6;

export default function MSPeaks() {
  const [d, setD] = useState<MsData | null>(null);
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [err, setErr] = useState('');
  const [cond, setCond] = useState<MsCondition>('closed');
  const [t0, setT0] = useState(4.2);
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
    return { data, mask, g: gfpOf(data), pk: gfpPeaks(data, mask, 2) };
  }, [d, cond]);

  const shown = useMemo(() => {
    if (!d || !prep) return null;
    const sf = d.meta.sfreq;
    const nCh = d.meta.channels.length;
    const sel = prep.pk.idx.map((t, r) => ({ t, r })).filter((p) => p.t >= t0 * sf && p.t < (t0 + WIN) * sf);
    const maps = sel.map((p) => prep.pk.X.subarray(p.r * nCh, (p.r + 1) * nCh));
    const rPrev = maps.map((m, i) => (i === 0 ? NaN : corr(maps[i - 1], m)));
    return { sel, maps, rPrev, sf };
  }, [d, prep, t0]);

  if (err) return <p className="demo-note">Could not load the demo data: {err}</p>;
  if (!d || !mesh || !prep || !shown) return <p className="demo-note">Loading…</p>;
  const dur = d.meta.n_times / d.meta.sfreq;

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
        <Slider label="Window start" min={0} max={dur - WIN} step={0.1} unit="s" value={t0} format={(v) => fmt(v, 1)} onChange={setT0} />
      </div>
      <GfpTrace title={`GFP and its peaks, ${fmt(t0, 1)}–${fmt(t0 + WIN, 1)} s`} gfp={prep.g} mask={prep.mask} peaks={prep.pk.idx} sfreq={shown.sf} t0={t0} t1={t0 + WIN} height={170} />
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.3rem', marginTop: '0.4rem' }}>
        {shown.sel.map((p, i) => (
          <MSMap
            key={`${cond}-${p.t}`}
            mesh={mesh}
            channels={d.meta.channels}
            values={shown.maps[i]}
            label={`${fmt((p.t / shown.sf) * 1000 - t0 * 1000, 0)} ms`}
            sub={i === 0 ? 'first peak' : `r = ${fmt(shown.rPrev[i], 2)}`}
            size={96}
          />
        ))}
      </div>
      <p className="demo-note">
        Each map is the raw potential at one GFP peak (red positive, blue negative, each map scaled to its own maximum); r is its spatial correlation with the previous
        peak’s map. r near −1: the same configuration with reversed polarity.
      </p>
    </div>
  );
}
