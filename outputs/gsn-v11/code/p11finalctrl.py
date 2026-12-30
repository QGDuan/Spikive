"""Change one variable at a time in the offline paired ablations."""
from pathlib import Path
import hashlib,os
def gen():
 p=Path(__file__).resolve().with_name('p11bidirect.js')
 s=p.read_text()
 def subst(a,b,count=1):
    nonlocal s
    assert s.count(a)==count,a
    s=s.replace(a,b)
 subst(" if(mode!=='twice'||", """ const control=mode;
 mode='twice';
 if(mode!=='twice'||""")
 subst("Math.floor(4095*q);", "Math.floor(4095*(control==='symmetricFlat'?q0/12:control==='symmetricShuffle'?rotated:q));",2)
 subst('  for(let k=0;k<12;k++){\n   const j=adj[12*i+k],x=', '''  const shift=1+((Math.imul(i,2654435761)>>>0)%11);
  const rotate=(k)=>{
   const p=(k+shift)%12;
   return Math.max(0,Math.min(1,(q0+xx[p]*qx+yy[p]*qy+zz[p]*qz)/(12+xx[p]*dx+yy[p]*dy+zz[p]*dz)))
  };
  for(let k=0;k<12;k++){
   const rotated=rotate(k);
   const j=adj[12*i+k],x=''')
 subst("   const encoded=local[k]", "   const rotated=rotate(k-row[i]);\n   const encoded=local[k]")
 subst("prev[j]=stamp[j]===epoch", "prev[j]=control!=='symmetricSame'&&stamp[j]===epoch")
 subst("if(!valid[j]||s<low)", "if(!valid[j]||s<(control==='symmetricNarrow'?threshold:low))")
 subst('stats:{mode,threshold,low,median,pos,neg,','stats:{mode:control,threshold,low,median,pos,neg,')
 out=Path(os.environ['P11_TMP'])/'finalcontrols.js'
 out.write_text(s)
 print(hashlib.sha256(p.read_bytes()).hexdigest(),hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':gen()
