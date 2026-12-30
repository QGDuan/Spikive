'use strict';
// Replay only the historical V17 ledger. The instrumentation reads events after
// the original decision and never changes any posterior, input or gate state.
const fs=require('fs'), path=require('path'), assert=require('assert/strict');
const dir=process.argv[2],origin=path.resolve(__dirname,'../../../gsn-v17/code');
const gate=require(origin+'/gate17.cjs'),fn=gate.patch;
const {field,sha}=require(origin+'/field17.cjs');
const seen=fs.readFileSync(dir+'/seen');
const state=global.__seenV18={seen,row:[],current:null};
gate.patch=function(src,...args){
  function edit(old,insert){
    assert.equal(src.split(old).length,2,old);src=src.replace(old,insert);
  }
  edit('const coreEpoch14=', 'const histogram18=globalThis.__seenV18, first18row=new Uint8Array(n);const coreEpoch14=');
  edit('const base=post[codes[j]],v=cs=dot(seed,j);',`
       const base=post[codes[j]],v=cs=dot(seed,j);
       const typed18=codes[seed]*K+codes[j];
       const key18=(W[typed18]===0)|((codes[seed]!==codes[j]&&!histogram18.seen[typed18])<<1)|((bias17[typed18]!==0)<<2)|((base===0)<<3)|((W[codes[id]*K+codes[j]]===0)<<4);
       first18row[j]=key18;
       histogram18.current[key18][0]++;
  `);
  edit('if(state<0){done[j]=epoch;',`
       if(state>0){
           histogram18.current[first18row[j]][state]++;
           if(!W[codes[id]*K+codes[j]])histogram18.current[first18row[j]][5]++;
       }
       if(state<0){histogram18.current[first18row[j]][4]++;done[j]=epoch;`);
  edit('if(done[j]===epoch)stopped14++;else wait14++;',`
       histogram18.current[first18row[j]][3]++;
       if(done[j]===epoch)stopped14++;else wait14++;`);
  return fn(src,...args);
};
const f=field(dir),results=[];
for (const [tag,method] of Object.entries(f.m.methods)){
 const {net,predict,validate}=f.make(method);
 let q=0;
 for(const old of f.m.ledger[tag]){
    let scores=state.current=Array.from({length:32},()=>new Uint32Array(6));
    const obj=predict(old.seed);
    assert.equal(sha(obj.ids),old.sha);
    const totals=scores.reduce((v,s)=>v.map((x,k)=>x+s[k]),Array(6).fill(0));
    assert.equal(totals[0],old.touched);
    assert.equal(totals[1],old.same);
    assert.equal(totals[2],old.cross);
    assert.equal(totals[3],old.terminal);
    assert.equal(totals[4],old.stop+old.terminalStop);
    for(let code=0;code<scores.length;code++){
      if(!scores[code][0])continue;
      const [first,same,cross,terminal,hard,spikeViaZero]=scores[code];
      results.push({tag,q,zeroW:code&1,zeroA:(code>>1)&1,nonzeroB:(code>>2)&1,zeroPost:(code>>3)&1,zeroLocal:(code>>4)&1,first,same,cross,terminal,hard,spikeViaZero});
    }
    q++;
 }
 validate()
}
fs.writeFileSync(dir+'/trace.json',JSON.stringify(results));
