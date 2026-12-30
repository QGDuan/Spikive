'use strict';
// This optional post-selection worker receives only final IDs, a SAM2 field
// and its permutation. Bind the archived reader in pure module mode. No
// browser graph configuration, graph bytes, previous predictions or masks.
var module={exports:{}};
importScripts('cache12.js','worker18.js');
const lib29=module.exports;
let owner29,features29;
async function part29(m){
 if(!m?.sha||!m.parts.every(p=>/^[a-z0-9-]+\.bin$/.test(p))||m.raw>256e6)throw Error('选后命名文件不一致');
 const data=await W10read(m,'data10/','auto');
 return lib29.decodeArrays(m,new Uint8Array(data))
}
self.onmessage=async({data:q})=>{
 try{
  const {field:m,order:g,ids,ticket}=q,owner=m.sha+'@'+g.sha;
  if(!crypto.subtle||!m.n||g.n!==m.n||m.teacher!=='sam2'||!ids.length||ids.length>m.n||
    !ids.every(i=>Number.isSafeInteger(i)&&i>=0&&i<m.n))throw Error('选后命名点号不匹配');
  const start=performance.now();
  if(owner29!==owner){
   const [base,x]=await Promise.all([part29(g),part29(m)]);
   const rows=lib29.vector12(x,m.n,base.order);
   features29=rows.f;owner29=owner
  }
  const load=performance.now()-start;
  const pooled=lib29.pooled11(features29,ids);
  self.postMessage({ticket,owner,load,pooled},[pooled.mean.buffer])
 }catch(e){self.postMessage({ticket:q.ticket,error:e.message})}
};
