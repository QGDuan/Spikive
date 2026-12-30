from pathlib import Path
z=Path(__file__).resolve().parents[1]
js=(z/'code/p11bidirect.js').read_text()
js=js.replace('Mask-free','Offline co-firing, no mask gate at inference.').replace('makePure11({n,xyz,adj}', 'makePure11({n,xyz,adj,codes,W,kind="co"}')
js=js.replace(' const row=new', ''' const K=Math.sqrt(W.length),far=kind!=='local',soft=kind==='soft',strict=kind==='strict';
 if(!Number.isInteger(K)||codes.length!==n)throw Error('Synapse dimensions');
 const row=new''')
js=js.replace('row[i]+12;', 'row[i]+12+(far&&codes[i]?1:0);',1)
js=js.replace(' reverse=null;next=null;', ''' reverse=null;next=null;
 // One distal recurrent synapse per observed neuron, independent of query.
 if(far){
  const first=new Int32Array(K).fill(-1),last=first.slice();
  for(let i=0;i<n;i++){
   const c=codes[i];if(!c)continue;
   if(first[c]<0)first[c]=i;
   else local[row[last[c]+1]-1]=(i<<12)|4095;
   last[c]=i
  }
  for(let c=1;c<K;c++)if(last[c]>=0)local[row[last[c]+1]-1]=(first[c]<<12)|4095
 }
''')
js=js.replace(' const xx=new',''' const syn=(a,b)=>W[codes[a]*K+codes[b]]/255;
 const edge=(a,b)=>codes[a]&&codes[b]?syn(a,b):(dot(a,b)>=threshold?Math.max(0,dot(a,b)):0);
 const xx=new''')
js=js.replace('const s=sim[k]=Math.max(0,dot(i,j));','const s=sim[k]=edge(i,j);').replace('const w=sim[k]<threshold','const w=sim[k]<.5').replace('k<row[i+1];k++){','k<row[i+1]-(far&&codes[i]?1:0);k++){')
js=js.replace('const s=dot(i,j);\n   const w=s<threshold','const s=edge(i,j);\n   const w=s<.5')
js=js.replace('const s=dot(seed,j);','''const paired=codes[seed]&&codes[j],v=paired?syn(seed,j):0;
      const u=dot(seed,j);
      const s=paired?(soft?.5*(v+u-threshold)+.5:v):u;
      if(paired){
       if(!valid[j]||s<(strict?.67:.5)){done[j]=epoch;blocked++;continue}
       needed[j]=s>=.67?4095:Math.ceil(4095*(1+(.67-s)/.17))
      }else{
       if(strict&&codes[seed]){done[j]=epoch;blocked++;continue}''')
js=js.replace('threshold-low)))','threshold-low)))\n      }')
js=js.replace("direction:'bidirectional'","direction:'bidirectional',kind,K")
(z/'code/hebb11.js').write_text(js)
js=(z/'code/p11bench.cjs').read_text().replace("||'./p11pure.js'","||'./hebb11.js'")
js=js.replace('  const begin=performance.now(),net=makePure11({n,xyz,adj}',"""  const h=(process.env.HEBB11||'/dev/shm/gsn11/root/hb')+'/'+key;
  const kind=mode.replace(/^H[0-9]*/,'')||'co';
  const codes=load(h+'.idx',Uint16Array),W=load(h+'.'+(kind==='inv'?'inv':kind==='cond'?'cond':'co'),Uint8Array);
  const begin=performance.now(),net=makePure11({n,xyz,adj,codes,W,kind}""")
(z/'code/hbench11.cjs').write_text(js)
