'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// Frozen historical W14 operator study. Reads only pre-existing W, SAM2 fields and source ray identities.
const fs=require('node:fs'),P=require('node:path'),z=require('node:zlib'),A=require('node:assert/strict'),sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const H=P.resolve(__dirname,'..'),T=(_spData+'/gsn-v34'),lib=require(H+'/../gsn-v14/ray/decode12.js');
const read=p=>JSON.parse(fs.readFileSync(p)),s=process.argv[2],src=T+'/fit/'+s+'/',lift=process.argv[3]==='lift',out=H+(lift?'/w14/lift_trial/':'/w14/trial/')+s;
if(fs.existsSync(out+'/done.json'))process.exit(0);
const [orig,recent,dense]=read(H+'/w14/check/'+s+'.json');
const [relift,rebuilt]=lift?read(H+'/w14/lift_fit/'+s+'.json'):[];
function array(k,type){const u=fs.readFileSync(src+k);A.equal(u.byteLength%type.BYTES_PER_ELEMENT,0);return new type(u.buffer,u.byteOffset,u.byteLength/type.BYTES_PER_ELEMENT)}
const old={n:orig.n,xyz:array('xyz',Float32Array),adj:array('adj',Uint32Array),codes:array('codes',Uint16Array),W:array('W',Uint8Array)};
const f0=array('f',Float32Array),f1=array('new.f',Float32Array),map=array('dense.parent',Int32Array);
A.equal(sha(f1),recent.feature);
const check=read(H+'/qa/surface/clicks/'+s+'/done.json'),pair=H+'/paired/pred/v34/'+s.substring(2)+'/lock.json';
const items=[];
for(const [k,c]of Object.entries(check.clocks)){
 const [panel,m,q]=k.split('_');if(m==='W14')items.push({panel,q:Number(q),seed:c.seed,hit:c.hit})
}
if(fs.existsSync(pair))for(const {method,q,seed,hit}of read(pair).events)if(method==='W14')items.push({panel:'legacy',q,seed,hit});
A.equal(sha(map),check.surface);A.equal(map.length,dense.n);fs.mkdirSync(out,{recursive:true});
const marks={};
function test(name,config,F,param,where){
 const net=lib.makePure11({...config,weights:param.gate,read14:param.sphere},F,'learned-odds');
 net.finish();
 const stats=[];
 const data=Buffer.alloc(items.length*Math.ceil(map.length/8));
 for(const [i,r]of items.entries()){
  const id=r.hit<0?-1:where==='direct'?r.hit:where==='linked'?map[r.hit]:r.seed;
  const members=new Uint8Array(config.n);
  let meta={id,count:0};
  if(id>=0){
   const a=net.predict(id);A.equal(a.ids[0],id);
   for(const x of a.ids)members[x]=1;
   meta={id,seedChanged:id!==r.seed,order:sha(a.ids),ms:a.anchorMs+a.propagateMs,count:a.ids.length,...a.events};
  }
  const b=data.subarray(i*Math.ceil(map.length/8),(i+1)*Math.ceil(map.length/8));
  for(let j=0;j<map.length;j++)if(members[where==='direct'?j:map[j]])b[j>>3]|=128>>(j&7);
  const h=r.hit;meta.force=h>=0&&!(b[h>>3]&(128>>(h&7)));if(h>=0)b[h>>3]|=128>>(h&7);
  stats.push(meta)
 }
 const raw=z.deflateSync(data,{level:3});fs.writeFileSync(out+'/'+name+'.z',raw);
 marks[name]={hash:sha(raw),n:config.n,F:sha(F),adj:sha(config.adj),W:sha(config.W),graph:sha(net.d.local),param:param.tag,where,stats}
}
test('base',old,f0,orig,'historical');
if(!lift){
test('linked',old,f0,orig,'linked');
test('gate',old,f0,recent,'historical');
test('feature',old,f1,orig,'historical');
test('together',old,f1,recent,'historical');
}
const fresh={n:dense.n,xyz:array('dense.xyz',Float32Array),adj:array(s+'.dense.adj',Uint32Array),codes:Uint16Array.from(map,j=>old.codes[j]),W:old.W};
A.equal(sha(fresh.xyz),dense.xyz);A.equal(sha(fresh.adj),dense.adj);
if(lift){
 const light=array('lift.base',Float32Array),full=array('lift.f',Float32Array);
 A.equal(sha(light),relift.feature);A.equal(sha(full),rebuilt.feature);
 test('relift',old,light,orig,'historical');
 test('relift_fit',old,light,relift,'historical');
 test('relift_dense',fresh,full,rebuilt,'direct')
}else test('regraph',fresh,array('dense.f',Float32Array),dense,'direct');
fs.writeFileSync(out+'/tmp',JSON.stringify({scene:s,items,n:map.length,marks,decoder:sha(fs.readFileSync(H+'/../gsn-v14/ray/decode12.js'))}));fs.renameSync(out+'/tmp',out+'/done.json');
console.log(s,items.length,'ok')
