import { test } from 'vitest';
import { sourceGrid } from '../rfSim';
test('g', () => { const g = sourceGrid(); console.log('TS grid', g.length); });
