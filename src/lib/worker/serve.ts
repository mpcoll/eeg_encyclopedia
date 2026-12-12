/** In a Web Worker used with useWorkerResult (./useWorker.ts): answer each { id, request } with { id, result } (or { id, error }). */
export function serve<Q, R>(fn: (request: Q) => R | Promise<R>): void {
  self.onmessage = async (e: MessageEvent<{ id: number; request: Q }>) => {
    const { id, request } = e.data;
    try {
      self.postMessage({ id, result: await fn(request) });
    } catch (err) {
      self.postMessage({ id, error: err instanceof Error ? err.message : String(err) });
    }
  };
}
