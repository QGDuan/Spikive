'use strict';
const _spRoot = process.env.SPIKIVE_ROOT || require('node:path').resolve(__dirname,'../../..');
const _spData = process.env.SPIKIVE_DATA || _spRoot + '/data';
// CPU worker timing. All physical arrays and release packets are in memory before the timer.
const fs=require('node:fs'),P=require('node:path'),assert=require('node:assert/strict'),vm=require('node:vm'),zlib=require('node:zlib');
const C=P.resolve(__dirname,'..'),N=P.resolve(C,'../spikive-0'),S=P.resolve(C,'../gsn-v01-direct-release/ray'),E=P.join(process.env.SPIKIVE_DATA||(_spData),'spikive-0');
const read=x=>fs.readFileSync(x),sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex'),json=x=>JSON.parse(read(x));
const lib=require(S+'/worker29.js'),ctx={};ctx.window=ctx;
for(const name of ['boot12','boot33','graph18','joint01'])vm.runInNewContext(read(S+'/'+name+'.js').toString(),ctx);
const edges=vm.runInNewContext('Graph18',ctx),packs=vm.runInNewContext('Joint01',ctx);
const scenes=Object.keys(packs['v0.1']).sort(),arms=['V0.0','V0.1','V0.0-WB','V0.1-M'],timing=[];
function file(p,T,h){const b=read(p);assert.equal(sha(b),h,p);return new T(b.buffer,b.byteOffset,b.length/T.BYTES_PER_ELEMENT)}
global.W10read=async (d,folder)=>{
 const compressed=Buffer.concat(d.parts.map(k=>read(P.join(S,folder,k))));
 assert.equal(sha(compressed),d.sha);assert.equal(compressed.length,d.packed);
 return zlib.inflateSync(compressed)
};
async function run(s,index){
 const info=json(C+'/runtime/'+s+'.json'),legacy=json(N+'/runtime/'+s+'.json'),{base,n}=legacy;
 assert.equal(info.worker,sha(read(S+'/worker29.js')));
 const r=E+'/training/'+s+'/',f=file(r+'f.f32',Float32Array,base.f),adj=file(r+'adj.u32',Uint32Array,base.adj),xyz=file(r+'xyz.f32',Float32Array,base.xyz);
 for(let j=0;j<4;j++){
    global.gc?.();
    const arm=arms[(index+j)%4],old=arm===arms[0],a=legacy.arms[arm],pre=E+'/with-mask/'+s+'/';
    const source=old?{codes:file(pre+'codes.u16',Uint16Array,a.codes),W:file(pre+'W.u8',Uint8Array,a.W),weights:base.weights,read14:base.read14}:await lib.loadJoint01(packs[arm.toLowerCase()][s],()=>{});
    const net=source.direct01?lib.makeDirect01({xyz,adj,n,...source},f):lib.makePure11({xyz,adj,n,...source},f);
    if(old){
       const ext=s.startsWith('d_'),d=ext?ctx.GSN29.w14[s].edges:edges[s+'-sam2'];
       assert(net.hydrate18(new Uint8Array(await W10read(d,ext?'w14d/':''))))
    }
    const items=info.rows.filter(x=>x.arm===arm);
    for(let round=0;round<3;round++){
       const checks=[];
       for(const row of items){
           const u=process.cpuUsage(),t=performance.now(),y=net.predict(row.seed),ms=performance.now()-t,du=process.cpuUsage(u);
           checks.push([y.ids,row.sha]);
           timing.push([s,arm,row.batch,row.i,row.seed,row.selected,round,ms,y.anchorMs,y.propagateMs,(du.user+du.system)/1000])
       }
       for(const [y,h] of checks)assert.equal(sha(y),h)
    }
 }
 console.log(s)
}
(async()=>{
 for(const [i,s]of scenes.entries()){await run(s,i);global.gc?.()}
 assert.equal(timing.length,465*4*3);
 fs.writeFileSync(C+'/results/speed.csv','scene,arm,batch,i,seed,selected,round,ms,query_ms,propagate_ms,cpu_ms\n'+timing.map(row=>row.join(',')).join('\n')+'\n')
})().catch(e=>{console.error(e);process.exitCode=1});
