"""Generate verification-only bidirectional graph variations without touching the frozen public decoder."""
from pathlib import Path
import os
def generate():
    s=Path(__file__).with_name('p11release.js').read_text()
    s=s.replace("mode='twice'","mode='symmetric'").replace("mode!=='twice'||","")
    s=s.replace("const local=new Uint32Array(n*12),row=", "const row=")
    block=''' // Each absent reverse link appears exactly once, after the 12 original targets.
 const reverse=new Uint8Array(n*12);
 for(let i=0;i<n;i++)for(let k=12*i;k<12*i+12;k++){
  const j=adj[k];let seen=false;
  for(let p=12*j;p<12*j+12;p++)if(adj[p]===i){seen=true;break}
  if(!seen){row[j+1]++;reverse[k]=1}
 }
 for(let i=0;i<n;i++)row[i+1]+=row[i]+12;
 const local=new Uint32Array(row[n]),next=row.slice(0,n);
 for(let i=0;i<n;i++)for(let k=12*i;k<12*i+12;k++)if(reverse[k]){
  const j=adj[k];local[next[j]+++12]=2*i+(k<12*i+4?1:0)
 }
 '''
    s=s.replace(" const N=256",block+"const N=256")
    s=s.replace('row[i]=12*i','').replace(' row[n]=12*n;','')
    s=s.replace('local[12*i+k]=(j<<12)|w','local[row[i]+k]=(j<<12)|w')
    pos=s.index('  }\n }\n const done')
    s=s[:pos]+'''  }
  for(let k=row[i]+12;k<row[i+1];k++){
   const encoded=local[k],j=encoded>>>1;
   const a=xyz[3*j]-xyz[3*i],b=xyz[3*j+1]-xyz[3*i+1],c=xyz[3*j+2]-xyz[3*i+2];
   const r=1/Math.sqrt(a*a+b*b+c*c||1),x=a*r,y=b*r,z=c*r;
   const q=Math.min(1,Math.max(0,(q0+x*qx+y*qy+z*qz)/(12+x*dx+y*dy+z*dz||1)));
   const s=dot(i,j);
   const w=s<threshold?0:mode==='symmetric'&&(encoded&1)?4095:Math.floor(4095*q);
   local[k]=(j<<12)|w;
''' +s[pos:]
    s=s.replace('for(let k=12*id;k<12*id+12;k++)','for(let k=row[id];k<row[id+1];k++)')
    s=s.replace('local[next[j]+++12]', 'local[(next[j]++)+12]')
    (Path(os.environ['P11_TMP'])/'symmetric.js').write_text(s)
if __name__=='__main__':generate()
