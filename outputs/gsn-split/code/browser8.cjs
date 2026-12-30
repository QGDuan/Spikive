const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),crypto=require('node:crypto');
const assert=require('node:assert/strict');
const base=path.resolve(__dirname,'../../../sites/gsn-ray-studio/dist'),datapath=base+'/data6/',target=path.resolve(__dirname,'../metrics/browser8.csv');
const Pulses=require(base+'/decode8.js');
const cameras=JSON.parse(fs.readFileSync(base+'/cameras6.json','utf8'));
const rows=fs.readFileSync(path.resolve(__dirname,'../metrics/timing8.csv'),'utf8').trim().split(/\r?\n/);
const columns=rows.shift().split(','),events=rows.map(r=>Object.fromEntries(r.split(',').map((s,i)=>[columns[i],s])));
let info=['scene,method,idx,direction,click,seed,count,expected,exact,ms,waves,sha256'];
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
function checkScene(sc){
 const meta=JSON.parse(fs.readFileSync(datapath+sc+'.json'));
 const zip=Buffer.concat(meta.parts.map(k=>fs.readFileSync(datapath+k)));
 assert.equal(hash(zip),meta.sha);
 const params={};for(let m of ['joint','base','boundary','surface','selector','stop','cascade']){
  let a=fs.readFileSync(base+'/'+m+'.bin');
  params[m]=new Float32Array(a.buffer,a.byteOffset,a.byteLength/4);
 }
 const z=new Pulses(meta,zlib.inflateSync(zip),cameras[sc],params);
 const counts={};
 for(const r of events.filter(r=>r.scene===sc&&['live_base','live_cascade','live_sel','live_stop','live_split'].includes(r.method)).sort((a,b)=>(a.method!=='observed')-(b.method!=='observed'))){
  const c=cameras[sc].find(o=>o.view===+r.src);
  let pick=z.d['pick'+r.src][+r.y*c.size[0]+ +r.x];assert.equal(pick,+r.seed);
  let begin=performance.now();const {ids,waves}=z.predict(pick,r.method.replace('live_','').replace('base','observed'));
  const elapsed=performance.now()-begin,sha=hash(ids),exact=r.sha256===sha;
  if(!counts[r.method])counts[r.method]=[0,0];counts[r.method][+exact]++;
  info.push([sc,r.method,r.idx,r.direction,r.click,pick,ids.length,r.count,+exact,elapsed,waves.length,sha].join(','));
  if(r.method==='live_cascade'&&r.direction==='A'&&+r.click===0){
   const q=z.click({view:+r.src,x:+r.x,y:+r.y,method:'cascade'});
   assert.equal(hash(q.ids),sha);assert.equal(q.xyz.length,3*q.n);
   assert.equal(q.maps[r.src][+r.y*c.size[0]+ +r.x],1);
  }
 }
 console.log(sc,JSON.stringify(counts));
}
for(const sc of Object.keys(cameras))checkScene(sc);
fs.writeFileSync(target,info.join('\n')+'\n');
assert.equal(info.length,2011);
