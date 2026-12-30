"""Exercise only finished models in a private localhost copy while training continues."""
import w10install as P
from w10base import *
app=T/'check';app.mkdir(exist_ok=True)
src=V/'ray'
for file in src.iterdir():
 if file.name in ('data10','boot10.js','decode9.js'):continue
 alias=app/file.name
 if not alias.exists():alias.symlink_to(file)
worker=Path(os.getenv('W10_WORKER',str(src/'decode9.js')))
(app/'decode9.js').write_bytes(worker.read_bytes())
P.site=app;P.dest=app/'data10'
P.T_SRC,P.MODEL,P.POLICY,P.FIELD='safe',os.getenv('W10_MODEL','locrep'),'S','local'
P.SCENES=[sc for sc in SCENES if all((T/'delta'/(sc+'-'+t+'.proof.json')).exists()for t in TEACHERS)]
print(P.SCENES)
# Avoid touching records for the production site.
P.write=lambda *args:None
P.install()
p=json.loads((src/'boot10.js').read_text().split('window.BOOT=')[1].strip().removesuffix(';'))
p['packs']=json.loads((P.dest/'manifest.json').read_text())
(app/'boot10.js').write_text('window.BOOT='+json.dumps(p,separators=(',',':'),ensure_ascii=False)+';')
