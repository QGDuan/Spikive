"""Assemble the runtime catalog on a staged release using existing field packets."""
from settings import *
import re
def main():
    assert S.is_dir() and S.resolve()!=LIVE.resolve()
    bank=read(C/'bank.json')
    for s,d in bank.items():
        for r,vs in d['rounds'].items():
            for v,p in vs.items():
                p['bindings']={n:sha((s+'|'+r+'|'+v+'|'+n+'|'+g['sha']+'|'+p['sha']).encode()) for n,g in d['graphs'].items()}
                # Match signed links from the preceding comparison to the same parameter and graph bytes.
                former={'v0.1':'v0.0-wb','v0.2':'v0.1','v0.3':'v0.2'}.get(v)
                if former:
                    p['previous']={n:sha(('|'.join((s,r,former,n,g['sha'],p['sha']))).encode()) for n,g in d['graphs'].items()}
    save(C/'catalog.json',bank)
    blob=json.dumps(bank,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    (S/'budget14.js').write_text((C/'code/budget14.js').read_text()+'\nconst BudgetModels='+blob+';\n')
    (S/'plans30.js').write_text((C/'code/plans.js').read_text())
    # Recompute browser cache keys after inserting the local packet catalog.
    def versioned(m):
        f=S/m[1]
        return m[1]+'?v='+h(f)[:16]
    for name in ('worker29.js','dataset29.js','play29.js','index.html'):
        f=S/name
        f.write_text(re.sub(r'([\w.-]+\.(?:js|css))\?v=[0-9a-f]+',versioned,f.read_text()))
if __name__=='__main__':main()
