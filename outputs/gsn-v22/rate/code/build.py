"""Use the exact same corrective current; the sole intervention is normalization of its budget."""
from pathlib import Path
d=Path(__file__).resolve().parent;prev=d.parents[1]/'confirm/code'
s=(prev/'local.cjs').read_text()
s=s.replace('// Reject the least reliable candidates first. Never spend more expected errors','// Same priority as the count constraint, budget on mean predicted error.')
s=s.replace('// than the U20 incumbents that survived U22. Equal costs prefer incumbents.',"""const n0=N-1-orig.events.relayed22;
  const risk=n0>0?budget/n0:0;""")
s=s.replace('if(lost>=proposed)break;', 'if(budget+proposed-lost<=risk*(N-1-dropOld-dropNew)+1e-11)break;')
s=s.replace('fpAllowance:budget,','n0,risk,fpAllowance:risk*(j-1),')
s=s.replace('assert(lost+1.e-10>=proposed);','assert(budget+proposed-lost<=risk*(j-1)+1.e-8);')
(d/'rate.cjs').write_text(s)
source=(prev/'fieldC.cjs').read_text()
source=source.replace("if(option==='scale-correct')require('./local.cjs').feedback","if(option==='scale-correct'||option==='scale-rate')(option==='scale-rate'?require('./rate.cjs'):require('../../confirm/code/local.cjs')).feedback")
(d/'fieldR.cjs').write_text(source)
