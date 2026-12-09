/** Prefix an internal path with the site base (e.g. /eeg_encyclopedia/). */
export function url(path = ''): string {
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  const clean = path.replace(/^\//, '');
  if (!clean) return `${base}/`;
  // Keep anchors and files as-is; add trailing slash to page paths.
  const needsSlash = !/[#?.]/.test(clean.split('/').pop() ?? '') && !clean.endsWith('/');
  return `${base}/${clean}${needsSlash ? '/' : ''}`;
}

export function topicUrl(id: string): string {
  return url(id);
}
