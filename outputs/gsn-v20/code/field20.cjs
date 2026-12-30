'use strict';
/*
 * One membrane per physical family, one causal traversal per click.
 * A factor carries a trained directed address matrix, not a cached response.
 */
const fs=require('node:fs'), assert=require('node:assert/strict'), path=require('node:path'), crypto=require('node:crypto');
const lib=path.resolve(__dirname,'../../gsn-v14/ray/decode12.js');
const src=fs.readFileSync(lib,'utf8');
function sha(a){return crypto.createHash('sha256').update(a).digest('hex')}
function get(f,T){
 const b=fs.readFileSync(f);
 return new T(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
}
const K=2048;
const native=require(lib),decoder=require('./gate20.cjs');
function field(dir){
 const m=JSON.parse(fs.readFileSync(dir+'/meta.json')),n=m.n;
 const xyz=get(dir+'/xyz',Float32Array),f=get(dir+'/features',Float32Array);
 const adj=get(dir+'/'+(m.adjfile||'adj'),Uint32Array);
 const parent=get(dir+'/parent',Int32Array),next=new Int32Array(parent.length).fill(-1);
 assert.equal(sha(f),m.feature);assert.equal(sha(adj),m.adj);assert.equal(sha(parent),m.parent);
 assert.equal(parent.length,m.total);assert.equal(sha(xyz),m.xyz);
 for(let i=n;i<parent.length;i++){const j=parent[i];assert(j>=0&&j<n);next[i]=next[j];next[j]=i}
 for(let i=0;i<n;i++){
   assert.equal(parent[i],i);let q=0;
   for(let k=0;k<32;k++)q+=f[i*32+k]**2;
   if(q>0){let r=1/Math.sqrt(q);for(let k=0;k<32;k++)f[i*32+k]*=r}
 }
 const unit=sha(f);
 const cs=get(dir+'/codes',Uint16Array),raw=get(dir+'/raw',Uint8Array);
 assert([n,4*n].includes(cs.length));assert([K*K,3*K*K].includes(raw.length));assert.equal(sha(raw),m.factors.raw);
 assert.equal(sha(cs),m.factors.codes);
 function make(method){
   const [root,...parts]=method.split('+');
   let codes=cs,W=raw,release17=null,bias17=null;
   if(root!=='base'){
      codes=get(dir+'/'+root+'.codes',Uint16Array);W=get(dir+'/'+root+'.W',Uint8Array);
      assert.equal(sha(codes),m.packs[root].codes);assert.equal(sha(W),m.packs[root].gain);
   }
   const evidence=W;let jfeature=null,stopmask=null,soma=null;
   const anchorGain=(parts.includes('shrink')||parts.includes('spreadTrust'))?get(dir+'/confirm',Int8Array):null;
   if(anchorGain)assert.equal(sha(anchorGain),m.extra.confirm);
   const anchorBias=parts.includes('offset')?get(dir+'/bias',Int8Array):null;
   if(anchorBias)assert.equal(sha(anchorBias),m.extra.bias);
   for(const key of parts){
      if(!(key in m.extra))continue;
      if(key==='soma'){soma=get(dir+'/'+key,Float32Array);assert.equal(sha(soma),m.extra[key]);assert.equal(soma.length,n);continue}
      if(key==='jfeature'){jfeature=get(dir+'/'+key,Float32Array);assert.equal(sha(jfeature),m.extra[key]);assert.equal(jfeature.length,K);continue}
      if(key==='stopmask'){stopmask=get(dir+'/'+key,Uint8Array);assert.equal(sha(stopmask),m.extra[key]);assert.equal(stopmask.length,K*K);continue}
      const replaceW=key!=='confirm'&&!key.endsWith('bias')&&!key.endsWith('gain');
      const a=get(dir+'/'+key,replaceW?Uint8Array:Int8Array);
      assert.equal(sha(a),m.extra[key]);
      if(replaceW)W=a;
      else if(key.endsWith('bias')){assert(!bias17);bias17=a}
      else {assert(!release17);release17=a}
   }
   let overlap=null;
   for(const key of parts)if(key in (m.radii||{})){
      assert(!overlap);overlap=get(dir+'/'+key,Uint16Array);assert.equal(sha(overlap),m.radii[key]);assert.equal(overlap.length,n*12)
   }
   const runtime=(m.diagnose||parts.length)?decoder.patch(require('../../gsn-v19/code/schedule.cjs').patch(src,parts,m.contacts),m.diagnose,parts,overlap,m.pulse20):native;
   const net=runtime.makePure11({n,xyz,adj,codes,jfeature,stopmask,soma,anchorGain,evidence,anchorBias,W,weights:m.weights,read14:m.read14,release17,bias17},f);
   function predict(seed){
      const result=net.predict(seed<0?-1:parent[seed]);
      if(seed<0)return result;
      assert.equal(parent[seed],result.ids[0]);
      let extra=0;
      for(const i of result.ids)for(let j=next[i];j!==-1;j=next[j])extra++;
      result.events.aliases=extra;
      if(!extra)return result;
      const ids=new Int32Array(result.ids.length+extra),waves=[];
      let k=0,head=0;
      for(const end of result.waves){
         for(;head<end;head++)for(let j=result.ids[head];j!==-1;j=next[j])ids[k++]=j;
         waves.push(k)
      }
      assert.equal(k,ids.length);
      const a=ids.indexOf(seed);assert(a>=0);ids[a]=ids[0];ids[0]=seed;
      return {...result,ids,waves}
   }
   return {net,predict,parent,contact(s){return net.contact(s<0?-1:parent[s])},unit,validate(){assert.equal(sha(f),unit)}}
 }
 return {make,m}
}
module.exports={field,sha};
if(require.main===module){
 const dir=process.argv[2],{make,m}=field(dir);
 for(const [tag,method]of Object.entries(m.methods)){
    const {net,predict,contact,unit,validate}=make(method);const hits=m.contacts?.includes(tag)?fs.openSync(dir+'/'+tag+'.touch','w'):null;
    const rec=[],fd=fs.openSync(dir+'/'+tag+'.bin','w');
    for(const row of m.warm||[])predict(row.seed);
    for(const {seed}of m.rows){
       const cpu=process.cpuUsage(),start=performance.now();
       const out=predict(seed);
       const ms=performance.now()-start,delta=process.cpuUsage(cpu),e=out.events||{};
       if(seed>=0){
          assert.equal(out.ids[0],seed);assert.equal(out.waves.at(-1),out.ids.length);
          assert.equal(1+e.same+e.cross+e.terminal+e.aliases,out.ids.length);
          assert.equal(e.touched,e.same+e.cross+e.terminal+e.stop+e.wait)
       }else assert.equal(out.ids.length,0);
       if(hits!==null)fs.writeFileSync(hits,contact(seed));
       const bytes=Buffer.from(out.ids.buffer,out.ids.byteOffset,out.ids.byteLength);
       fs.writeFileSync(fd,bytes);
       rec.push({seed,ends:m.interactive?out.waves:undefined,N:out.ids.length,ms,cpu_ms:(delta.user+delta.system)/1000,waves:out.waves.length,blocked:out.blocked,anchor_ms:out.anchorMs,pulse_ms:out.propagateMs,...e,sha:sha(bytes)})
    }
    fs.closeSync(fd);if(hits!==null)fs.closeSync(hits);validate();
    fs.writeFileSync(dir+'/'+tag+'.json',JSON.stringify({rec,unit,stats:net.stats,method}))
 }
}
