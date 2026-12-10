/**
 * Scalp map of values at any subset of the template's 10-10 electrodes (e.g. a leadfield column or
 * an ERP), by spherical-spline interpolation (src/components/demos/erp/ecTopo.ts, as MNE) drawn with
 * the shared HeadMap (seen from above, front at the top).
 */
import { useMemo } from 'react';
import HeadMap, { gridPoints } from '../demos/foundations/HeadMap';
import { interpolate, splineMatrix } from '../demos/erp/ecTopo';
import { electrodeUnitVectors, type SourceMesh } from '../../lib/data/sourceModel';
import type { Vec3 } from '../../lib/dsp/sphereEEG';

const cache = new Map<string, (Float64Array | null)[]>();
let grid: (Vec3 | null)[] | null = null;

/** Interpolation matrix from the given electrodes to the HeadMap grid (cached per montage). */
export function scalpInterpolator(mesh: SourceMesh, channels: string[]): (Float64Array | null)[] {
  const key = channels.join(',');
  let W = cache.get(key);
  if (!W) {
    grid ??= gridPoints();
    W = splineMatrix(electrodeUnitVectors(mesh, channels) as Vec3[], grid);
    cache.set(key, W);
  }
  return W;
}

export default function ScalpMap(props: {
  mesh: SourceMesh;
  channels: string[];
  /** One value per channel (same order). */
  values: ArrayLike<number>;
  /** Symmetric colour limit; default max |value|. */
  vmax?: number;
  unit: string;
  title?: string;
  /** Electrode names to label / emphasize. */
  highlight?: string[];
  /** Label every electrode. */
  labels?: boolean;
}) {
  const { mesh, channels, values } = props;
  const W = useMemo(() => scalpInterpolator(mesh, channels), [mesh, channels]);
  const px = useMemo(() => interpolate(W, values), [W, values]);
  const vmax = useMemo(() => {
    if (props.vmax) return props.vmax;
    let m = 0;
    for (let i = 0; i < values.length; i++) m = Math.max(m, Math.abs(values[i]));
    return m || 1;
  }, [props.vmax, values]);
  const electrodes = useMemo(() => {
    const u = electrodeUnitVectors(mesh, channels);
    const hl = new Set((props.highlight ?? []).map((s) => s.toLowerCase()));
    return channels.map((name, i) => ({ u: u[i] as Vec3, name, label: props.labels, highlight: hl.has(name.toLowerCase()) }));
  }, [mesh, channels, props.highlight, props.labels]);
  return <HeadMap values={px} vmax={vmax} unit={props.unit} electrodes={electrodes} title={props.title} />;
}
