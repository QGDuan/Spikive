"""Generate the release graph without developer-only branches. Exact ID conformance is checked on all 1,608 clicks."""
from pathlib import Path
z=Path(__file__).resolve().parents[1]
js=(z/'code/fusion11.js').read_text()
js=js.replace('codes,W,A,V,kind="co"','codes,W,A,V').replace("K=Math.sqrt(W.length),far=kind!=='local',soft=kind==='soft',strict=kind==='strict'","K=Math.sqrt(W.length),far=true")
js=js.replace("if(!Number.isInteger(K)||codes.length!==n)","if(K!==2048||codes.length!==n||A.length!==8192||V.length!==A.length*K)")
js=js[:js.index(' const attn=')]+''' // A has the presynaptic neuron addresses, V holds the quantized response weights.
 const post=new Float32Array(K);
'''+js[js.index(' const syn='):]
start=js.index('  const num=');end=js.index('   if(d>=best',start)
js=js[:start]+'''  const num=3,best=new Float64Array(num).fill(Infinity),idx=new Int32Array(num);
  for(let i=0;i<A.length;i++){
   const j=A[i];
   if(!valid[j]||!codes[j])continue;
   const r=V[i*K+codes[seed]]/255;
   if(!r)continue;
   let d=-Math.log(r);
   if(d>best[num-1])continue;
   d+=(1-dot(seed,j))/(1-threshold);
'''+js[end:]
js=js[:js.index(' const links=')]+js[js.index(' const done='):]
js=js.replace('if(attn)query(seed);','query(seed);\n  const learned=!!(codes[seed]&&post[codes[seed]]>0);')
js=js.replace('row[id]-(links&&links[id]>=0?1:0)','row[id]').replace('k<row[id]?((links[id]<<12)|4095):local[k]','local[k]')
start=js.index('      const paired=')
end=js.index('     if(stamp[j]!==epoch||now',start)
js=js[:start]+'''      // One caller-independent policy. Unobserved prompts use a local feature graph.
      const evidence=learned?post[codes[j]]:dot(seed,j);
      const lower=learned?1/3:low,upper=learned?2/3:threshold;
      if(!valid[j]||evidence<lower){done[j]=epoch;blocked++;continue}
      needed[j]=evidence>=upper?4095:Math.ceil(4095*(1+(upper-evidence)/(upper-lower)))
     }
'''+js[end:]
js=js.replace('seedThreshold:threshold,twoThreshold:low','learned,seedThreshold:learned?2/3:threshold,twoThreshold:learned?1/3:low').replace("kind,K,edges","kind:'attention3',K,edges")
js=js.replace(' // Association layers relay a single impulse to the next representative within and across response channels.','')
assert 'kind.' not in js
(z/'code/spike11.js').write_text(js)
js=(z/'code/bridge11.js').read_text().replace('return {n,order,adj,cameras,picks}', '''const K=2048,W=new Uint8Array(K*K);
 check(shared.hebb.length===K*(K+1)/2);
 let k=0;
 for(let i=0;i<K;i++)for(let j=0;j<=i;j++)W[i*K+j]=W[j*K+i]=shared.hebb[k++];
 const history={codes:shared.basis,W,A:shared.probes,V:shared.spikes};
 return {n,order,adj,cameras,picks,history}''')
(z/'code/bridge11final.js').write_text(js)
s=(z/'code/assemble11.py').read_text().replace('bridge11.js','bridge11final.js').replace('p11bidirect.js','spike11.js').replace('xyz:common.xyz,adj:common.adj','xyz:common.xyz,adj:common.adj,...common.history').replace('244228','264836')
(z/'code/assemble11final.py').write_text(s)
js=(z/'code/spikebench11.cjs').read_text()
js=js.replace("const {makePure11}=require(process.env.P11_DECODER||'./q3.js');","const {makePure11}=require('../ray/decode11.js');")
start=js.index('  const h=(process.env.HEBB11')
end=js.index('  const ids=[]',start)
js=js[:start]+'''  const common=modem.prepare(get(sc+'-geo'),get(sc+'-gs').order,require('../ray/cameras9.json')[sc]);
  const {W,A,V,codes}=common.history;
  for(const [name,field]of [['inv',W],['seeds',A],['rates',V],['idx',codes]]){
   const q='/dev/shm/gsn11/root/history/'+sc+'_sam1.'+name;
   if(fs.existsSync(q)&&!bytes(field).equals(fs.readFileSync(q)))throw Error('synapse '+name)
  }
  const begin=performance.now(),net=makePure11({n,xyz,adj,...common.history},f,'twice'),buildMs=performance.now()-begin;
'''+js[end:]
(z/'code/releasebench11.cjs').write_text(js)
