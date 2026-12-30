from pathlib import Path
import json,csv
z=Path(__file__).resolve().parents[1]
src=z.parent/'gsn-v10/code/import10_all.cjs'
s=src.read_text().replace('URL10','URL11').replace('8791','8792').replace('web10_','web11_')
ref={}
for r in csv.DictReader((z/'metrics/p11_U0release_views.csv').open(encoding='utf-8-sig')):
    if r['direction']=='A' and r['source']=='True' and r['click']=='0':
        ref[f"{r['scene']}-{r['teacher']}-{r['idx']}"]=int(r['n'])
assert len(ref)==240
s=s.replace('assert.equal(ref.pid,sha);','assert.equal(ref.pid,sha); const sizes='+json.dumps(ref)+';ref.count=sizes[sc+"-"+t+"-"+ref.idx];')
s=s[:s.index("   if(t==='radio')")]+"""   await p.waitForFunction(()=>document.getElementById('className').textContent.includes('预测'));
   const hist=await p.evaluate(()=>{
    const k='gsn.3d.clicks.11g',n=+localStorage.getItem(k+'.total');
    const row=JSON.parse(localStorage.getItem(k+'.'+((n-1)%100)));
    return {kind:row.cloudKind,hash:row.plySha,h:row.headSha,f:row.sourceFeatureSha,expected:BOOT.packs[row.scene+'-'+row.teacher].mlpSha,k:row.count}
   });
   assert.equal(hist.kind,'native');assert.equal(hist.hash,sha);assert.equal(hist.h,hist.expected);assert.equal(hist.f,feat);assert.equal(hist.k,ref.count);
   const row={sc,t,name,sha,feat,geo,ready,count:hist.k,predicted:await p.textContent('#className'),head:hist.h,kind:hist.kind};
"""+s[s.index('   rows.push(row)'):]
(z/'code/import11.cjs').write_text(s)
