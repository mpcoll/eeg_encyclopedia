/**
 * loadRestConn (connRest.ts) run in a Web Worker: loading 40 recordings and their multitaper
 * connectivity take seconds on a phone, which would otherwise block the page. Same result.
 */
import type { RestConn } from './connRest';

let cache: Promise<RestConn> | null = null;

export function loadRestConnInWorker(): Promise<RestConn> {
  if (cache) return cache;
  cache = new Promise<RestConn>((resolve, reject) => {
    const worker = new Worker(new URL('./connRest.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent<{ result?: RestConn; error?: string }>) => {
      worker.terminate();
      if (e.data.error !== undefined) reject(new Error(e.data.error));
      else resolve(e.data.result!);
    };
    worker.onerror = (e) => {
      worker.terminate();
      reject(new Error(e.message));
    };
    worker.postMessage({ id: 1, request: null });
  });
  cache.catch(() => (cache = null));
  return cache;
}
