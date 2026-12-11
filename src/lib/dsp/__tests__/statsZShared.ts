/** Shared loaders for the statistics (small studies, reliability, multiverse) tests. */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { decodeAverages, decodeTrials } from '../../data/erpcore';

const root = resolve(__dirname, '../../../..');
export const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/stats_z.json'), 'utf8'));

function pair(name: string): [any, Int16Array] {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const buf = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2)];
}

export const loadN170Averages = () => decodeAverages(...pair('erpcore_n170'));
export const loadN170Trials = () => decodeTrials(...pair('erpcore_n170_trials'));
