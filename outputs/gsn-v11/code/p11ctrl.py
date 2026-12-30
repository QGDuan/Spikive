"""Source-equivalent ablations. Kept outside the public worker. No lookup or labels."""
from pathlib import Path
import hashlib,os
def gen():
 p=Path(__file__).resolve().with_name('p11pure.js')
 s=p.read_text()
 def subst(a,b):
    nonlocal s
    assert s.count(a)==1,a
    s=s.replace(a,b)
 subst(" if(!['fixed',",""" const control=mode;
 if(['twiceSame','twiceFlat','twiceShuffle','twiceLocal','twiceNarrow'].includes(mode))mode='twice';
 if(!['fixed',""")
 subst('const j=adj[12*i+k],x=xx[k],y=yy[k],z=zz[k];','''const perm=control==='twiceShuffle'?(k+1+((Math.imul(i,2654435761)>>>0)%11))%12:k;
   const j=adj[12*i+k],x=xx[perm],y=yy[perm],z=zz[perm];''')
 subst('   if(integrate){\n    if(sim[k]', '''   if(k>=4&&control==='twiceFlat')w=Math.floor(4095*q0/12);
   if(k>=4&&control==='twiceLocal')w=Math.floor(4095*sim[k]);
   if(integrate){
    if(sim[k]''')
 subst("prev[j]=mode!=='sameBeat'", "prev[j]=control!=='twiceSame'&&mode!=='sameBeat'")
 subst('if(!valid[j]||s<L)','if(!valid[j]||s<(control==="twiceNarrow"?T:L))')
 subst('stats:{mode,threshold,low,median,pos,neg}', 'stats:{mode:control,threshold,low,median,pos,neg}')
 out=Path(os.environ['P11_TMP'])/'controls.js'
 out.write_text(s)
 print(hashlib.sha256(p.read_bytes()).hexdigest(),hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':gen()
