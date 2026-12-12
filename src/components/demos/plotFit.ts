import { useEffect, useRef, useState } from 'react';

/**
 * Width of a container in CSS pixels, clamped to [min, max], for plots whose text should keep its size
 * on phones (the plot's viewBox is then drawn at the width it is shown at). `init` is used until the
 * container has been measured (server render, first paint).
 */
export function useWidth<T extends Element = HTMLDivElement>(min: number, max: number, init: number) {
  const ref = useRef<T>(null);
  const [w, setW] = useState(init);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(Math.max(min, Math.min(max, Math.floor(el.clientWidth)))));
    ro.observe(el);
    return () => ro.disconnect();
  }, [min, max]);
  return [ref, w] as const;
}

/** Words of `s` in lines of at most `n` characters (a longer word gets a line of its own): chart titles on a phone. */
export function wrapWords(s: string, n: number): string[] {
  const lines: string[] = [];
  for (const w of s.split(' ')) {
    const last = lines.length - 1;
    if (last >= 0 && lines[last].length + 1 + w.length <= n) lines[last] += ' ' + w;
    else lines.push(w);
  }
  return lines;
}
