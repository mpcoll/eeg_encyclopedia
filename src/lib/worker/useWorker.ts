/**
 * Heavy demo computations in a Web Worker, so that the page stays responsive on a phone while they
 * run. The worker module calls `serve(fn)` (./serve.ts); the demo calls `useWorkerResult(make, request)`, where
 * `make` must contain the literal `new Worker(new URL('./x.worker.ts', import.meta.url), { type: 'module' })`
 * for Vite to bundle the worker. The worker lives as long as the demo, so it can keep data it loaded
 * between requests; it answers requests in order, and only the answer to the latest one is kept.
 * Demos that pass the same `share` name use one worker (made by the first, terminated with the
 * last), so that the data it loads and its cached intermediate results are shared between them.
 */
import { useEffect, useRef, useState } from 'react';

type Reply<R> = MessageEvent<{ id: number; result?: R; error?: string }>;

/** Request ids are unique on the page, so demos sharing a worker can tell their answers apart. */
let nextId = 0;
const pool = new Map<string, { worker: Worker; users: number }>();

function acquire(make: () => Worker, share?: string): Worker {
  if (!share) return make();
  let e = pool.get(share);
  if (!e) pool.set(share, (e = { worker: make(), users: 0 }));
  e.users++;
  return e.worker;
}

function release(worker: Worker, share?: string): void {
  const e = share ? pool.get(share) : undefined;
  if (!e) return worker.terminate();
  if (--e.users === 0) {
    e.worker.terminate();
    pool.delete(share!);
  }
}

/**
 * In the demo: the worker's result for `request` (null until the first one arrives; no request is
 * sent while `request` is null). Requests are compared by their JSON text. While a newer request is
 * being computed, the previous result stays and `busy` is true.
 */
export function useWorkerResult<Q, R>(make: () => Worker, request: Q | null, share?: string): { result: R | null; busy: boolean; error: string | null } {
  const key = request === null ? null : JSON.stringify(request);
  const worker = useRef<Worker | null>(null);
  const latest = useRef(0);
  const keys = useRef(new Map<number, string>()).current; // request id -> request key
  const [state, setState] = useState<{ result: R | null; key: string | null; error: string | null }>({ result: null, key: null, error: null });

  const onMessage = useRef((e: Reply<R>) => {
    if (!keys.has(e.data.id)) return; // another demo's answer (shared worker)
    const k = keys.get(e.data.id)!;
    keys.delete(e.data.id);
    if (e.data.id !== latest.current) return; // a newer request is on its way
    setState((s) => (e.data.error !== undefined ? { ...s, error: e.data.error } : { result: e.data.result as R, key: k, error: null }));
  });

  useEffect(
    () => () => {
      const w = worker.current;
      worker.current = null;
      if (w) {
        w.removeEventListener('message', onMessage.current);
        release(w, share);
      }
    },
    [],
  );
  useEffect(() => {
    if (key === null || request === null) return;
    if (!worker.current) {
      worker.current = acquire(make, share);
      worker.current.addEventListener('message', onMessage.current);
    }
    const id = (latest.current = ++nextId);
    keys.set(id, key);
    worker.current.postMessage({ id, request });
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  return { result: state.result, busy: key !== null && state.key !== key && !state.error, error: state.error };
}

/**
 * In the demo: a function that sends a request to the demo's worker and resolves with its answer,
 * for demos that make several kinds of request (null during the server render). The worker is made
 * on first use and lives as long as the demo; requests are answered in order.
 */
export function useWorkerCall<Q, R>(make: () => Worker, share?: string): (request: Q) => Promise<R> {
  const ref = useRef<{ worker: Worker; pending: Map<number, [(r: R) => void, (e: Error) => void]>; onMessage: (e: Reply<R>) => void } | null>(null);
  useEffect(
    () => () => {
      const c = ref.current;
      ref.current = null;
      if (c) {
        c.worker.removeEventListener('message', c.onMessage);
        release(c.worker, share); // pending requests are dropped (never settle)
      }
    },
    [],
  );
  return useRef((request: Q) => {
    if (!ref.current) {
      const worker = acquire(make, share);
      const pending = new Map<number, [(r: R) => void, (e: Error) => void]>();
      const onMessage = (e: Reply<R>) => {
        const p = pending.get(e.data.id);
        if (!p) return; // another demo's answer (shared worker)
        pending.delete(e.data.id);
        if (e.data.error !== undefined) p[1](new Error(e.data.error));
        else p[0](e.data.result as R);
      };
      worker.addEventListener('message', onMessage);
      ref.current = { worker, pending, onMessage };
    }
    const c = ref.current;
    const id = ++nextId;
    return new Promise<R>((resolve, reject) => {
      c.pending.set(id, [resolve, reject]);
      c.worker.postMessage({ id, request });
    });
  }).current;
}
