import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { modelMapsCode, wrongModelCode } from '../../../components/demos/source/code/headModels';
it('dump', () => {
  const d = '/tmp/claude-0/s/893837794733/scratchpad/src/A/';
  writeFileSync(d + 'hm_maps.py', modelMapsCode({ k: 268 }));
  writeFileSync(d + 'hm_fit15.py', wrongModelCode({ truth: 'bem25', assumed: 'bem15' }));
  writeFileSync(d + 'hm_fitsph.py', wrongModelCode({ truth: 'bem50', assumed: 'sphere' }));
});
