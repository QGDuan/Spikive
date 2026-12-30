'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const root=path.resolve(__dirname,'../outputs/gsn-v01-direct-release/ray');
const {makeDirect01,loadJoint01}=require(root+'/worker29.js');
const read=p=>fs.readFileSync(p,'utf8');
const make=(memory=.5,connected=true)=>{
 const n=13,xyz=new Float32Array(3*n),f=new Float32Array(n*32);
 const adj=new Uint32Array(12*n),query=new Int16Array(n*16),key=new Int16Array(n*16);
 const bias=new Float32Array(n*3),w12=new Uint16Array(n*12);
 for(let i=0;i<n;i++){
   xyz[3*i]=i;f[i*32]=1;
   for(let j=0;j<12;j++)adj[i*12+j]=(i+1+j)%n
 }
 if(connected){
   bias[3*1+1]=1;bias[3*2+1]=-.55;bias[3*3+1]=-.3;
   for(const [i,j]of [[0,2],[0,3],[3,2]])w12[12*i+(j-i-1+n)%n]=4095
 }
 return makeDirect01({n,xyz,adj,direct01:{query,key,w12,bias,params:[1,1,memory,1,3,16]}},f)
};
test('worker contains the reviewed direct implementation',()=>{
 assert(read(root+'/worker29.js').includes(read(path.resolve(root,'../../spikive-01-direct/code/direct01.js'))))
});
test('zero current keeps exactly the 3D prompt',()=>{
 const net=make(.5,false),out=net.predict(4);
 assert.deepEqual([...out.ids],[4]);assert.equal(out.events.first,0);
 assert.throws(()=>net.predict(-1));assert.throws(()=>net.predict(13))
});
test('coincident and history-dependent spikes are counted separately',()=>{
 const net=make(),a=net.predict(0);
 assert.deepEqual([...a.ids],[0,1,3,2]);assert.deepEqual(a.waves,[1,2,3,4]);
 assert.equal(a.events.cross,1);assert.equal(a.events.same,2);assert.equal(a.events.first,1);
 assert.equal(a.events.terminal,0);assert.equal(a.events.stop+a.events.wait+a.ids.length,net.n);
 net.predict(2);assert.deepEqual([...net.predict(0).ids],[...a.ids]);
 assert.deepEqual([...make(0).predict(0).ids],[0,1,3])
});
test('the retired mask bundle cannot impersonate the direct network',async()=>{
 await assert.rejects(loadJoint01({mode:'joint01',version:'v0.1-m',sha:'a',graphSha:'a',n:10}));
 await assert.rejects(loadJoint01({mode:'direct01',version:'v0.0-wb',sha:'a',graphSha:'a',n:10}))
});
test('one runtime exposes exactly the four version names',()=>{
 const context=vm.createContext({});
 const plan=read(root+'/plans30.js');
 const modes=vm.runInContext(plan.slice(plan.indexOf('const modes='),plan.indexOf('});',plan.indexOf('const modes='))+3)+'\nmodes',context);
 assert.deepEqual(Object.values(modes).map(x=>x.id),['V0.0','V0.1','V0.0-WB','V0.1M']);
 assert(modes['v0.0-wb'].archived&&modes['v0.1-m'].direct&&!modes['v0.1'].supervised)
})
