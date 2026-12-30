'use strict';
// Read-only forensic instrumentation. Only the historical V13 ray set is read.
// Recompute four combinations of the V12/V13 seed-to-destination and local-to-local terms.
const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const Z=process.env.B13,B=process.env.V,T=process.env.T,sc=process.argv[2],t=process.argv[3];
const h=x=>crypto.createHash('sha256').update(x).digest('hex');
const adj=new Uint32Array(new Uint8Array(fs.readFileSync(T+'/'+sc+'.adj')).buffer);
const rows=JSON.parse(fs.readFileSync(T+'/oldprompts.json'))[sc+'_'+t];
const field=JSON.parse(fs.readFileSync(Z+'/ply/'+sc+'/'+t+'.json'));
const {xyz,dc,synapse,f}=require(Z+'/code/web12.cjs').load(sc,t,{...field,seeds:rows.map(x=>+x.picked),coords:rows.map(x=>[+x.src,+x.x,+x.y]),adj:h(adj)});
const old=require(B+'/code/web12.cjs').loadSynapse(sc,t);
assert.deepEqual(old.weights,synapse.weights);assert.deepEqual(old.codes,synapse.codes);
const src=fs.readFileSync(Z+'/ray/decode12.js','utf8');
const compiled=src.slice(src.indexOf('function makeTime12('),src.indexOf('function unpackSynapse12('))
 .replace('function makePure11({','function makePure11({Q,')
 .replace('function query(seed){','function query(seed){const W=Q;')
 .replace('return {begin,first,push,score,required,stats,decay:rho','return {begin,first,push,score,required,stats,check(j){return stamp[j]!==epoch?0:need[j]<0?1:2},decay:rho')
 .replace('},predict,finish(){','},predict,check(j){return gate.check(j)},finish(){');
const build=new Function(compiled+'; return makePure11;')();
const nets=[[old,old],[synapse,synapse],[old,synapse],[synapse,old]].map(([query,local])=>build({n:field.n,xyz,dc,adj,sc,teacher:t,...local,Q:query.W},f));
const data=[];
let z=0;
for(const row of rows){
 const seed=+row.picked;
 const [a,b,c,d]=nets.map(net=>net.predict(seed));
 assert.equal(h(a.ids),row.id12);assert.equal(h(b.ids),row.id13);
 const own=new Set(a.ids),v=new Set(b.ids),u=new Set(c.ids),w=new Set(d.ids);
 const drop=[0,0,0],gain=[0,0,0];
 let restored=0,local=0;
 for (const id of a.ids) if (!v.has(id)) {
    drop[nets[1].check(id)]++;restored+=+u.has(id);local+=+w.has(id)
 }
 for (const id of b.ids) if (!own.has(id)) gain[nets[0].check(id)]++;
 const {id12,id13,...r}=row;
 data.push({...r,old:a.ids.length,updated:b.ids.length,oldQuery:c.ids.length,oldLocal:d.ids.length,unreached:drop[0],stop:drop[1],wait:drop[2],regained_with_old_query:restored,regained_with_old_local:local,gained_unreached:gain[0],gained_stop:gain[1],gained_wait:gain[2],exact12local:+(h(c.ids)===row.id12),exact13local:+(h(d.ids)===row.id13),
    base_blocked:a.events.stop,new_blocked:b.events.stop,base_cross:a.events.cross,new_cross:b.events.cross})
}
fs.writeFileSync(T+'/trace_'+sc+'_'+t+'.json',JSON.stringify(data));
console.log(sc,t,rows.length)
