'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Pure production worker. Methods specify an intervention on one component only.
const fs=require('fs'),P=require('path'),z=require('zlib'),A=require('node:assert/strict'),crypto=require('crypto');
const home=P.resolve(__dirname,'..'),O=P.dirname(home),Q=O+'/gsn-v35',D=(_spData+'/gsn-v35'),W14=require(Q+'/ray/worker29.js');
const sha=x=>crypto.createHash('sha256').update(x).digest('hex'),read=fn=>fs.readFileSync(fn),json=fn=>JSON.parse(read(fn));
const scene=process.argv[2],req=JSON.parse(fs.readFileSync(0,'utf8')),seeds=req.seeds,base=scene+'_sam2',cache={};
let n;
function cloud(k){
 if(cache[k])return cache[k];
 const root=k==='dense'?P.join(D,'../spikive-v30/masked'):D+'/'+k,meta=json(root+'/ready/'+scene+'.json'),path=root+'/ply/'+scene+'/sam2.ply';
 if(n)A.equal(n,meta.n);
 n=meta.n;
 const data=read(path),xyz=new Float32Array(n*3),f=new Float32Array(n*32),u=new Uint8Array(xyz.buffer),v=new Uint8Array(f.buffer);
 for(let i=0,o=meta.header;i<n;i++,o+=440){u.set(data.subarray(o,o+12),12*i);v.set(data.subarray(o+244,o+372),128*i)}
 A.equal(sha(f),meta.feature_sha);A.equal(sha(xyz),meta.xyz_sha);
 const b=(p,k,T)=>{const a=read(root+'/'+p);A.equal(sha(a),meta[k]);return new T(a.buffer,a.byteOffset,a.length/T.BYTES_PER_ELEMENT)};
 const adj=b('eval/'+scene+'.adj','adj_sha',Uint32Array),codes=b('eval/learn/srisk8/'+base+'.idx','idx',Uint16Array),W=b('eval/learn/srisk8/'+base+'.aff','W',Uint8Array);
 const weights=json(root+'/models/time12/'+base+'.json').w,read14=json(root+'/models/end14/'+base+'.json').sphere;
 return cache[k]={n,xyz,f,adj,codes,W,weights,read14,meta}
}
function original(){
 const ray=O+'/gsn-v14/ray',lib=require(ray+'/decode12.js'),b=JSON.parse(read(ray+'/boot12.js').toString().trim().split('=').slice(1).join('=').replace(/;$/,''));
 function get(key){let m=b.packs[key],x=Buffer.concat(m.parts.map(f=>read(ray+'/data10/'+f)));A.equal(sha(x),m.sha);return lib.decodeArrays(m,new Uint8Array(z.inflateSync(x)))}
 const k=scene+'-sam2',g=get(scene+'-gs'),shared=lib.prepare(get(scene+'-geo'),g.order,b.catalog[scene]);
 const xyz=lib.poseModel(g,get(k+'-pose')).xyz,meta=b.packs[k+'-syn'];n=meta.n;
 const l=lib.unpackSynapse12(get(k+'-syn'),n,g.order,meta);
 const f=lib.vector12(get(k),n,g.order).f;
 return {n,xyz,adj:shared.adj,topology:shared.topology,...l,f}
}
function run(tag,config){
 const d=scene.startsWith('d_')?{...cloud(config.base||'fit')}:original();
 if(config.F)d.f=cloud(config.F).f;
 if(config.adj)d.adj=cloud(config.adj).adj;
 if(config.file){
  const x=read(config.file); d.adj=new Uint32Array(x.buffer,x.byteOffset,n*12)
 }
 if(config.matrix){
  const x=read(config.matrix);A.equal(x.length,2048**2);d.W=new Uint8Array(x.buffer,x.byteOffset,x.length)
 }
 if(config.map){
  const x=read(config.map);A.equal(x.length,2*n);d.codes=new Uint16Array(x.buffer,x.byteOffset,n)
 }
 if(config.weights)d.weights=config.weights;
 if(config.read14)d.read14=config.read14;
 if(config.pin){
   const base=cloud(config.pin),t=W14.makePure11(base,base.f,'learned-odds').stats;
   d.histogram14=[t.threshold,t.low,t.median,t.pos,t.neg]
 }
 d.disableFar=!!config.noRing;d.disableSH=!!config.flat;
 const net=W14.makePure11(d,d.f,'learned-odds'),out=[];
 const results=seeds.map(seed=>{
  if(seed<0){out.push(Buffer.alloc((n+7)>>3));return {seed,selected:0,ms:0}}
  const r=net.predict(seed),bits=Buffer.alloc((n+7)>>3);
  A.equal(r.ids[0],seed);
  for(let i of r.ids)bits[i>>3]|=128>>(i&7);
  out.push(bits);
  return {seed,selected:r.ids.length,sha:sha(r.ids),ms:r.anchorMs+r.propagateMs,waves:r.waves.length,...r.events};
 });
 const buf=Buffer.concat(out);
 fs.writeFileSync(req.dest+'/'+tag+'.bin',buf);
 return {n,tag,weights:d.weights,read14:d.read14,feature:sha(d.f),xyz:sha(d.xyz),adj:sha(d.adj),W:sha(d.W),codes:sha(d.codes),threshold:net.stats.threshold,results,sha:sha(buf)}
}
let output={};
for(let [k,c]of Object.entries(req.methods)){output[k]=run(k,c);if(global.gc)global.gc()}
process.stdout.write(JSON.stringify(output));

