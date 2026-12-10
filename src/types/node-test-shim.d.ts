/**
 * Minimal Node declarations for vitest files that read the generated data in public/data
 * (the project does not depend on @types/node). Remove if @types/node is ever added.
 */
declare module 'node:fs' {
  export function readFileSync(path: string): Uint8Array & { buffer: ArrayBuffer; byteOffset: number; byteLength: number };
  export function readFileSync(path: string, encoding: 'utf8'): string;
}
declare module 'node:path' {
  export function resolve(...parts: string[]): string;
}
declare const __dirname: string;
