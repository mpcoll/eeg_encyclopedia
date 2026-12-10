import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { erpcoreLoader } from '../../../components/demos/erp/code/erpcore';
it('w', () => { writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/src/D/loader.py', erpcoreLoader('N170', [20])); });
