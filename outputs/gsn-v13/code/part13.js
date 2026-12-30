// Experimental sender/receiver assembly conditioning. No user prompts are loaded.
'use strict';
const fs=require('node:fs'),a=require('node:assert/strict'),crypto=require('node:crypto');
const source=fs.readFileSync(__dirname+'/../ray/decode12.js','utf8');
const base=source.slice(0,source.indexOf('function unpackSynapse12'));
const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
const {loadSynapse}=require('./web12.cjs'),M=require('../ray/data10/manifest.json');
const inject=base.replace('function makePure11({','function makePure11({blend,')
    .replace('cached[j]=.75*score+.25*u;', 'cached[j]=blend(seed,j,base,u,score,v);');
a(inject.includes('blend(seed,j,base,'));
const net=new Function(inject+'; return makePure11;')();
function arr(p){
 const v=fs.readFileSync(p+'.id');return [new Int32Array(v.buffer,v.byteOffset,v.length/4),new Uint8Array(fs.readFileSync(p+'.q'))];
}
function makePure11(d,f,tag){
 const [scale,mode,bank]=tag.slice(3).split('_'),K=d.sc+'_'+d.teacher;
 const link=d.codes?d:loadSynapse(d.sc,d.teacher);
 const R=process.env.R12;
 const [x,q]=arr(R+'/partA'+scale+'/'+K),[y,r]=arr(R+'/partB'+scale+'/'+K);
 a.equal(x.length,d.n);a.equal(y.length,d.n);
 const plus={};
 if(bank){
   const p=process.env.BANK13+'/'+bank+'/'+K,h=JSON.parse(fs.readFileSync(p+'.json'));
   a.equal(h.teacher,d.teacher);a.equal(h.scene,d.sc);a.equal(h.idx,hash(link.codes));
   plus.W=new Uint8Array(fs.readFileSync(p+'.aff'));a.equal(hash(plus.W),h.W)
 }
 const blend=(s,j,w,u,score,v)=>{
    const xa=+(x[s]===x[j]),xb=+(y[s]===y[j]);
    const p=.75*score+.25*u, vote=(xa+xb)/2,confidence=(q[s]+r[s])/510;
    if(mode==='fusion')return p+(vote-p)/3;
    if(mode==='inc')return p+(1-p)*vote*confidence*.5;
    if(mode==='lift')return p+(1-p)*vote/3;
    if(mode==='adapt')return p+(vote-p)*confidence*.5;
    if(mode==='agree')return p+(vote-p)*confidence*.5*Math.abs(xa+xb-1);
    if(mode==='refine')return p+(vote-p)*(p*(1-p));
    if(mode==='grow')return p+(1-p)*xa*xb*.5;
    throw Error(tag)
 };
 return net({...d,...link,...plus,blend},f,'learned-odds')
}
module.exports={makePure11}
