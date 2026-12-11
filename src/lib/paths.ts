/** Prefix an internal path with the site base (e.g. /eeg_encyclopedia/). */
export function url(path = ''): string {
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  const clean = path.replace(/^\//, '');
  if (!clean) return `${base}/`;
  // Split off any query or anchor, then add the trailing slash to page paths (not to files, which
  // have an extension): 'reference/glossary#itc' → '/base/reference/glossary/#itc'.
  const cut = clean.search(/[?#]/);
  const page = cut < 0 ? clean : clean.slice(0, cut);
  const rest = cut < 0 ? '' : clean.slice(cut);
  const needsSlash = page !== '' && !page.endsWith('/') && !/\./.test(page.split('/').pop() ?? '');
  return `${base}/${page}${needsSlash ? '/' : ''}${rest}`;
}

export function topicUrl(id: string): string {
  return url(id);
}
