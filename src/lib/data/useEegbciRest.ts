/** React hook over loadEegbciRest (kept apart so that Web Workers can import the loader without React). */
import { useEffect, useState } from 'react';
import { loadEegbciRest, type EegbciRestData } from './eegbciRest';

/**
 * React hook: the recordings of `channels` (all by default). While a new set of channels loads after
 * the first, it keeps returning the previous data, with `channels` the set that data holds and
 * `busy` true, so that a demo can keep showing the previous electrode (dimmed) instead of a
 * "Loading…" message in place of its controls.
 */
export function useEegbciRest(channels?: readonly string[]): {
  data: EegbciRestData | null;
  channels: string[] | null;
  busy: boolean;
  error: string | null;
} {
  const key = channels ? channels.join(',') : '*';
  const [state, setState] = useState<{ data: EegbciRestData; key: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    loadEegbciRest(channels).then(
      (data) => live && setState({ data, key }),
      (e: Error) => live && setError(e.message),
    );
    return () => {
      live = false;
    };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  const loaded = state ? (state.key === '*' ? state.data.meta.channels : state.key.split(',')) : null;
  return { data: state?.data ?? null, channels: loaded, busy: !!state && state.key !== key, error };
}
