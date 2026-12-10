/**
 * Shared pieces of the dipole-fitting and scanning (MUSIC) demos: loading the template, source
 * presets on the fsaverage cortex, cortical patches, and small geometry helpers.
 */
import { useEffect, useState } from 'react';
import { labelVertices, loadLeadfieldFixed, loadLeadfieldFree, loadSourceMesh, vertexNeighbors, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import { loadVolumeLeadfield, type VolumeLeadfield } from '../../../lib/data/sourceVolume';

export type Vec3 = [number, number, number];

export interface Template {
  mesh: SourceMesh;
  fixed: Leadfield;
  vol?: VolumeLeadfield;
  free?: Leadfield;
}

/** Load the mesh and fixed leadfield, plus the volume grid and/or the free ico-3 leadfield. */
export function useTemplate(opts: { vol?: boolean; free?: boolean }): { tpl: Template | null; error: string | null } {
  const [tpl, setTpl] = useState<Template | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    Promise.all([
      loadSourceMesh(),
      loadLeadfieldFixed(),
      opts.vol ? loadVolumeLeadfield() : Promise.resolve(undefined),
      opts.free ? loadLeadfieldFree() : Promise.resolve(undefined),
    ])
      .then(([mesh, fixed, vol, free]) => live && setTpl({ mesh, fixed, vol, free }))
      .catch((e) => live && setError(String(e?.message ?? e)));
    return () => {
      live = false;
    };
  }, []);
  return { tpl, error };
}

export const vpos = (mesh: SourceMesh, v: number): Vec3 => [mesh.pos[3 * v], mesh.pos[3 * v + 1], mesh.pos[3 * v + 2]];
export const vnormal = (mesh: SourceMesh, v: number): Vec3 => [mesh.normals[3 * v], mesh.normals[3 * v + 1], mesh.normals[3 * v + 2]];

/**
 * A vertex of a Desikan–Killiany label near its centroid, preferring a gyral crown (most negative
 * sulcal depth) or a sulcal fundus (most positive) within `radius` of the centroid.
 */
export function labelVertex(mesh: SourceMesh, name: string, hemi: 'lh' | 'rh', prefer: 'centre' | 'crown' | 'sulcus' = 'centre', radius = 0.012): number {
  const verts = labelVertices(mesh, name, hemi);
  if (!verts.length) throw new Error(`No vertices in ${name}-${hemi}`);
  const c = [0, 0, 0];
  for (const v of verts) for (let k = 0; k < 3; k++) c[k] += mesh.pos[3 * v + k] / verts.length;
  const d = (v: number) => Math.hypot(mesh.pos[3 * v] - c[0], mesh.pos[3 * v + 1] - c[1], mesh.pos[3 * v + 2] - c[2]);
  const near = verts.filter((v) => d(v) < radius);
  if (prefer === 'centre' || !near.length) return verts.reduce((a, b) => (d(a) <= d(b) ? a : b));
  const s = (v: number) => (prefer === 'crown' ? -mesh.sulc[v] : mesh.sulc[v]);
  return near.reduce((a, b) => (s(a) >= s(b) ? a : b));
}

/** Vertices of a cortical patch: connected neighbours (through the mesh) within `radius` (m) of
 * the centre vertex, in straight-line distance. radius 0 = the vertex alone. */
export function patchVertices(mesh: SourceMesh, centre: number, radius: number): number[] {
  if (radius <= 0) return [centre];
  const nb = vertexNeighbors(mesh);
  const p0 = vpos(mesh, centre);
  const seen = new Set([centre]);
  const queue = [centre];
  while (queue.length) {
    const v = queue.shift()!;
    for (const w of nb[v]) {
      if (seen.has(w)) continue;
      const p = vpos(mesh, w);
      if (Math.hypot(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]) <= radius) {
        seen.add(w);
        queue.push(w);
      }
    }
  }
  return [...seen];
}

/** Scalp map (µV, one per leadfield row) of a patch whose vertices each carry `perVertex` nA·m
 * along their cortical normal (fixed leadfield). */
export function patchMap(lf: Leadfield, verts: number[], perVertex: number): Float64Array {
  const y = new Float64Array(lf.nChan);
  for (let c = 0; c < lf.nChan; c++) {
    let s = 0;
    for (const v of verts) s += lf.G[c * lf.nSrc + v];
    y[c] = s * perVertex;
  }
  return y;
}

/** Centroid and net moment (vector sum of normals × amplitude) of a patch. */
export function patchSummary(mesh: SourceMesh, verts: number[], perVertex: number): { centroid: Vec3; net: Vec3; netNorm: number; total: number } {
  const c: Vec3 = [0, 0, 0];
  const n: Vec3 = [0, 0, 0];
  for (const v of verts)
    for (let k = 0; k < 3; k++) {
      c[k] += mesh.pos[3 * v + k] / verts.length;
      n[k] += mesh.normals[3 * v + k] * perVertex;
    }
  return { centroid: c, net: n, netNorm: Math.hypot(...n), total: perVertex * verts.length };
}

/** Distance (m) from a point to the nearest vertex of the scalp surface. */
export function depthBelowScalp(mesh: SourceMesh, p: ArrayLike<number>): number {
  let best = Infinity;
  const S = mesh.scalpPos;
  for (let i = 0; i < S.length; i += 3) best = Math.min(best, (S[i] - p[0]) ** 2 + (S[i + 1] - p[1]) ** 2 + (S[i + 2] - p[2]) ** 2);
  return Math.sqrt(best);
}

/** Desikan–Killiany name of the cortical vertex nearest to a position (or 'deep / white matter'
 * when the nearest cortex is farther than 8 mm). Names are made readable. */
export function nearestLabel(mesh: SourceMesh, p: ArrayLike<number>): string {
  let best = 0;
  let bd = Infinity;
  for (let v = 0; v < mesh.nVertices; v++) {
    const d = (mesh.pos[3 * v] - p[0]) ** 2 + (mesh.pos[3 * v + 1] - p[1]) ** 2 + (mesh.pos[3 * v + 2] - p[2]) ** 2;
    if (d < bd) {
      bd = d;
      best = v;
    }
  }
  if (Math.sqrt(bd) > 0.008) return 'deep (no cortex within 8 mm)';
  const li = mesh.label[best];
  const hemi = mesh.hemi[best] ? 'right' : 'left';
  return li < 0 ? `${hemi} medial wall` : `${hemi} ${READABLE[mesh.labelNames[li]] ?? mesh.labelNames[li]}`;
}

export const READABLE: Record<string, string> = {
  bankssts: 'banks of the superior temporal sulcus',
  caudalanteriorcingulate: 'caudal anterior cingulate',
  caudalmiddlefrontal: 'caudal middle frontal gyrus',
  cuneus: 'cuneus',
  entorhinal: 'entorhinal cortex',
  frontalpole: 'frontal pole',
  fusiform: 'fusiform gyrus',
  inferiorparietal: 'inferior parietal lobule',
  inferiortemporal: 'inferior temporal gyrus',
  insula: 'insula',
  isthmuscingulate: 'isthmus of the cingulate',
  lateraloccipital: 'lateral occipital cortex',
  lateralorbitofrontal: 'lateral orbitofrontal cortex',
  lingual: 'lingual gyrus',
  medialorbitofrontal: 'medial orbitofrontal cortex',
  middletemporal: 'middle temporal gyrus',
  paracentral: 'paracentral lobule',
  parahippocampal: 'parahippocampal gyrus',
  parsopercularis: 'pars opercularis',
  parsorbitalis: 'pars orbitalis',
  parstriangularis: 'pars triangularis',
  pericalcarine: 'pericalcarine cortex',
  postcentral: 'postcentral gyrus',
  posteriorcingulate: 'posterior cingulate',
  precentral: 'precentral gyrus',
  precuneus: 'precuneus',
  rostralanteriorcingulate: 'rostral anterior cingulate',
  rostralmiddlefrontal: 'rostral middle frontal gyrus',
  superiorfrontal: 'superior frontal gyrus',
  superiorparietal: 'superior parietal lobule',
  superiortemporal: 'superior temporal gyrus',
  supramarginal: 'supramarginal gyrus',
  temporalpole: 'temporal pole',
  transversetemporal: 'transverse temporal (Heschl’s) gyrus',
};

export const mm = (m: number, digits = 0) => (m * 1000).toFixed(digits);
export const pct = (x: number, digits = 1) => (100 * x).toFixed(digits) + '%';
