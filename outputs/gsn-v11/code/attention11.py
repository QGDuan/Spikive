from pathlib import Path
Z=Path(__file__).resolve().parents[1]
j=(Z/'code/hebb11.js').read_text().replace('adj,codes,W,kind','adj,codes,W,A,V,kind')
j=j.replace(' const syn=', ''' const attn=kind.startsWith("att"),prior=kind==='bayes'||kind==='cond',post=new Float32Array(K);
 const sq=(i,j)=>{let x=xyz[3*i]-xyz[3*j],y=xyz[3*i+1]-xyz[3*j+1],z=xyz[3*i+2]-xyz[3*j+2];return x*x+y*y+z*z};
 const syn=''')
j=j.replace('const edge=(a,b)=>codes[a]&&codes[b]?syn(a,b):(dot(a,b)>=threshold?Math.max(0,dot(a,b)):0);','''const edge=(a,b)=>Math.max(codes[a]&&codes[b]?syn(a,b):0,Math.max(0,(1+dot(a,b))/2));''')
j=j.replace(' const xx=new',''' function query(seed){
  post.fill(0);
  const num=kind==='att1'?1:kind==='att3'?3:kind==='att16'?16:8;
  const best=new Float64Array(num).fill(Infinity),idx=new Int32Array(num);
  let scale=0;
  for(let i=0;i<12;i++)scale+=sq(seed,adj[seed*12+i]);
  scale=scale/12*n/A.length+1e-14;
  for(let i=0;i<A.length;i++){
   const j=A[i];
   if(!valid[j]||!codes[j])continue;
   const m=sq(seed,j)/scale;
   let d=kind==='attNoXYZ'?0:Math.log1p(m);
   if(d>best[num-1])continue;
   if(kind!=='attXYZ')d+=(1-dot(seed,j))/(1-threshold);
   if(kind!=='attF')d+=2*(1-syn(seed,j));
   if(d>=best[num-1])continue;
   let k=num-1;
   while(k>0&&d<best[k-1]){best[k]=best[k-1];idx[k]=idx[k-1];k--}
   best[k]=d;idx[k]=i;
  }
  let tt=0;
  for(let k=0;k<num;k++){
   const w=1/(best[k]+1e-6);tt+=w;
   for(let h=1,p=idx[k]*K;h<K;h++)post[h]+=w*V[p+h];
  }
  for(let h=1;h<K;h++)post[h]/=(255*tt);
 }
 const xx=new''')
j=j.replace('  if(epoch===','''  if(attn)query(seed);
  const after=performance.now();
  if(epoch===''' )
j=j.replace('const paired=codes[seed]&&codes[j],v=paired?syn(seed,j):0;', '''const paired=codes[seed]&&codes[j],v=paired?(attn?post[codes[j]]:syn(seed,j)):0;''')
j=j.replace('if(strict&&codes[seed])','if(codes[seed])').replace('anchorMs:0,propagateMs:performance.now()-start','anchorMs:after-start,propagateMs:performance.now()-after')
(Z/'code/q11.js').write_text(j)
j=(Z/'code/hbench11.cjs').read_text().replace('hebb11.js','q11.js')
j=j.replace("||'/dev/shm/gsn11/root/hb')+'/'+key","||'/dev/shm/gsn11/root/history')+'/'+sc+'_'+(process.env.Q11_OWN?teacher:'sam1')")
j=j.replace("(kind==='inv'?'inv':kind==='cond'?'cond':'co')","(['cond','bayes','dir'].includes(kind)?kind:'inv')")
j=j.replace('  const begin=performance.now(),net=makePure11({n,xyz,adj,codes,W,kind}',"""  const A=load(h+'.seeds',Int32Array),V=load(h+'.rates',Uint8Array);
  const begin=performance.now(),net=makePure11({n,xyz,adj,codes,W,A,V,kind}""")
(Z/'code/qbench11.cjs').write_text(j)
