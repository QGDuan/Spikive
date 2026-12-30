from pathlib import Path
z=Path(__file__).resolve().parents[1]
p=z/'code/pulse12.js'
s=p.read_text()
s=s.replace("function makePure11({n,xyz,adj,codes,W,weights}", "function makePure11({n,xyz,adj,codes,W,weights,topology}")
a=s.index(' // Each absent');b=s.index(' // One distal')
s=s[:a]+"""
 const {reverse,counts}=topology||topology12(adj,n);
 for(let i=0;i<n;i++)row[i+1]=row[i]+counts[i]+12+(far&&codes[i]?1:0);
 const local=new Uint32Array(row[n]);let next=row.slice(0,n);
 for(let i=0;i<n;i++){
  let flags=reverse[i];
  while(flags){
   const k=31-Math.clz32(flags&-flags);flags&=flags-1;
   local[(next[adj[12*i+k]]++)+12]=2*i+(k<4?1:0)
  }
 }
 next=null;
"""+s[b:]
s="""
function topology12(adj,n){
 const reverse=new Uint16Array(n),counts=new Uint32Array(n);
 for(let i=0;i<n;i++)for(let k=0;k<12;k++){
   const j=adj[12*i+k];let seen=false;
   for(let p=12*j;p<12*j+12;p++)if(adj[p]===i){seen=true;break}
   if(!seen){counts[j]++;reverse[i]|=1<<k}
 }
 return {reverse,counts}
}
"""+s
s=s.replace('let a=0,b=1,t=0,blocked=0;','let a=0,b=1,t=0,blocked=0,invalid=0;')
s=s.replace('if(!valid[j]){blocked++;done[j]=epoch;continue}', 'if(!valid[j]){invalid++;blocked++;done[j]=epoch;continue}\n     let cs=0;')
s=s.replace('const base=post[codes[j]],v=dot(seed,j);','const base=post[codes[j]],v=cs=dot(seed,j);')
s=s.replace('}else state=gate.push(j,t,cached[j],gate.usesCos&&gate.first(j)?dot(seed,j):0,dot(id,j),w/4095);','}else state=gate.push(j,t,cached[j],cs,gate.first(j)&&gate.required(cached[j],cs)<0?0:dot(id,j),w/4095);')
s=s.replace('const events=gate.stats();','const events=gate.stats();events.invalid=invalid;')
p.write_text(s)
