import { it } from 'vitest';
import { writeFileSync } from 'fs';
import { multiverseCode } from '../code/pipelineOrder';
it('dump', () => {
  const P: [any, any][] = [['ERN','ern'],['N2pc','n2pc'],['P3','p3'],['LRP','lrp']];
  for (const [a,b] of P) writeFileSync(`/tmp/claude-0/s/893837794733/scratchpad/po/mv_${b}.py`, multiverseCode(a,b));
});
