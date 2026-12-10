import { test } from 'vitest';
import { writeFileSync } from 'node:fs';
import { erpcoreLoader } from '../../erp/code/erpcore';
test('loader', () => { writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/rfpy/loaderP3.py', erpcoreLoader('P3', [1, 2, 3])); });
