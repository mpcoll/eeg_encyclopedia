import { test } from 'vitest';
import { writeFileSync } from 'node:fs';
import { erpcoreRawLoader } from '../code/erpcoreRaw';
test('loader', () => { writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/rfpy/loader31.py', erpcoreRawLoader([31])); });
