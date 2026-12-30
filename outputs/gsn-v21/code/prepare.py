"""Use the exact previous alias expansion. Expose the discharge bit for accounting."""
from pathlib import Path
d=Path(__file__).parent
s=(d/'../../gsn-v20/code/field20.cjs').read_text()
s=s.replace("require('./gate20.cjs')","require('../../gsn-v20/code/gate20.cjs')")
assert s.count("readFileSync(lib,'utf8');")==1
s=s.replace("readFileSync(lib,'utf8');","readFileSync(lib,'utf8').replace('local,dictionary:f,kernel14},predict,finish(){','local,dictionary:f,kernel14},closed21(j){return done[j]===epoch},predict,finish(){');")
(d/'base21.cjs').write_text(s.split('if(require.main===module)')[0])
dst=d/'field21.cjs'
dst.write_text((d/'relay.cjs').read_text()+'\nif(require.main===module)'+s.split('if(require.main===module)')[1])

