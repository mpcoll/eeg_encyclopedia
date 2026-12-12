/**
 * Heavy demo computations in a Web Worker, so that the page stays responsive on a phone while they
 * run. The worker module calls `serve(fn)` (./serve.ts); the demo calls `useWorkerResult(make, request)`, where
 * `make` must contain the literal `new Worker(new URL('./x.worker.ts', import.meta.url), { type: 'module' })`
 * for Vite to bundle the worker. The worker lives as long as the demo, so it can keep data it loaded
 * between requests; it answers requests in order, and only the answer to the latest one is kept.
 */
import { useEffect, useRef, useState } from 'react';

/**
 * In the demo: the worker's result for `request` (null until the first one arrives; no request is
 * sent while `request` is null). Requests are compared by their JSON text. While a newer request is
 * being computed, the previous result stays and `busy` is true.
 */
export function useWorkerResult<Q, R>(make: () => Worker, request: Q | null): { result: R | null; busy: boolean; error: string | null } {
  const key = request === null ? null : JSON.stringify(request);
  const worker = useRef<Worker | null>(null);
  const latest = useRef(0);
  const keys = useRef(new Map<number, string>()).current; // request id -> request key
  const [state, setState] = useState<{ result: R | null; key: string | null; error: string | null }>({ result: null, key: null, error: null });

  useEffect(
    () => () => {
      worker.current?.terminate();
      worker.current = null;
    },
    [],
  );

  useEffect(() => {
    if (key === null || request === null) return;
    if (!worker.current) {
      worker.current = make();
      worker.current.onmessage = (e: MessageEvent<{ id: number; result?: R; error?: string }>) => {
        const k = keys.get(e.data.id) ?? null;
        keys.delete(e.data.id);
        if (e.data.id !== latest.current) return; // a newer request is on its way
        setState((s) => (e.data.error !== undefined ? { ...s, error: e.data.error } : { result: e.data.result as R, key: k, error: null }));
      };
    }
    const id = ++latest.current;
    keys.set(id, key);
    worker.current.postMessage({ id, request });
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  return { result: state.result, busy: key !== null && state.key !== key && !state.error, error: state.error };
}
