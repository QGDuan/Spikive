'use strict';
const {w,lib,A,fs,read,sha,json,tensors,optics}=require('./io.cjs');
const mb=require(w+'/budget14.js'),many=require(w+'/multi29.js').predictMany29;
const C=__dirname,O=C+'/..',bank=require('./catalog.json'),rays=require('./input/rays.json');
const out=C+'/play',bits=out+'/bits';fs.mkdirSync(bits,{recursive:true});
const sig=['worker29.js','multi29.js','budget14.js'].map(n=>sha(read(w+'/'+n)));
async function scene(s,b,r){
 const {n,xyz,adj,f,base}=tensors(s),truth=json(C+'/input/baseline/'+s+'.json');
 const rs=rays.filter(z=>z.scene===s),data=bank[s],result=[],checks=[];
 const seen={};
 const file=out+'/'+s+'.'+b+'.'+r+'.json';
 if(fs.existsSync(file)){
    const prev=json(file);
    if(JSON.stringify(prev.sig)===JSON.stringify(sig)&&prev.result.every(x=>x.model===mb.resolve(data,x.version,r,b).sha&&fs.existsSync(bits+'/'+x.bitsha+'.bin')))return;
 }
 for(const v of mb.versions){
   const p=mb.resolve(data,v,r,b),load=await lib.loadJoint01(p,()=>{});
   if(load.xyz)for(const key of ['xyz','f','adj'])A.equal(sha(load[key]),base[key]);
   A.equal(sha(load.W),p.graph.fields.W);A.equal(sha(load.codes),p.graph.fields.codes);
   A.equal(sha(load.budget),p.param.fields.receiver);
   const net=lib.makePure11({n,xyz,adj,...load},f,'learned-odds');
   const rows=[];
   for(const ray of rs){
     const {batch,i,seed}=ray;
     const before=performance.now(),o=many(net,[{id:seed,label:1}]),ms=performance.now()-before;
     const {ids,waves,events:e}=o;
     A.equal(ids[0],seed);A.equal(ids.length,waves.at(-1));
     A.equal(ids.length,1+e.same+e.cross+e.terminal);
     const pack=Buffer.alloc(Math.ceil(n/8));
     for(const j of ids)pack[j>>3]|=128>>(j&7);
     const bitsha=sha(pack),idsha=sha(ids);
     if(v==='v0.0'&&r==='matched'&&b==='w14'){
         const a=truth.find(z=>z.batch===batch&&z.i===i);
         A.equal(a.seed,seed);A.equal(a.sha,idsha,[s,batch,i,idsha,a.sha].join(' '));A.equal(waves.length,a.waves);
     }
     const path=bits+'/'+bitsha+'.bin';
     if(!fs.existsSync(path))fs.writeFileSync(path,pack);
     rows.push({scene:s,basis:b,round:r,version:v,batch,i,seed,n,sha:idsha,bitsha,model:p.sha,count:ids.length,steps:p.fit,
        waves:waves.length,core:ids.length-e.terminal,same:e.same,cross:e.cross,terminal:e.terminal,stop:e.stop,wait:e.wait,
        ms,anchor:o.anchorMs,propagate:o.propagateMs});
   }
   const q=rs.filter((v,i)=>rs.findIndex(x=>x.seed===v.seed)===i).slice(0,3).map((r,i)=>({id:r.seed,label:+(i!==1)}));
   const a=many(net,q),z=many(net,q.slice().reverse());
   for(const t of q)A.equal(a.ids.includes(t.id),!!t.label);
   A.equal(sha(a.ids.slice().sort()),sha(z.ids.slice().sort()));
   checks.push({mode:v,signed:sha(a.ids),n:a.ids.length});
   result.push(...rows)
 }
 A.equal(sha(f),base.f);
 fs.writeFileSync(file+'.tmp',JSON.stringify({sig,result,checks})+'\n');fs.renameSync(file+'.tmp',file);
 console.log(s,b,r,result.length)
}
async function main(){
 const id=Number(process.argv[2]||0),count=Number(process.argv[3]||1);
 const names=Object.keys(bank).sort();
 let j=0;
 for(const b of ['w14','clean'])for(const r of mb.rounds)for(const s of names)if((j++)%count===id){
    await scene(s,b,r);global.gc?.()
 }
}
main().catch(e=>{console.error(e);process.exitCode=1});
