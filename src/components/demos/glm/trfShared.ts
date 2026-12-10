/** Small helpers shared by the TRF demos. */
import { useEffect, useState } from 'react';

/** The value, updated only after it has stopped changing for `ms` (keeps sliders responsive). */
export function useDebounced<T>(value: T, ms = 250): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setV(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return v;
}

/** λ grid of the demos: 10^-2 … 10^6 in half-decade steps. */
export const TRF_LAMBDAS = Array.from({ length: 17 }, (_, i) => 10 ** (-2 + i / 2));

export function fmtLambda(l: number): string {
  return Number(l.toPrecision(2)).toLocaleString('en-US', { maximumSignificantDigits: 2 });
}

/** Fraction of the total |value| on the given indices. */
export function share(v: ArrayLike<number>, idx: number[]): number {
  let a = 0;
  let s = 0;
  for (let i = 0; i < v.length; i++) s += Math.abs(v[i]);
  for (const i of idx) a += Math.abs(v[i]);
  return s > 0 ? a / s : 0;
}
