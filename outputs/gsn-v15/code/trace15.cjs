'use strict';
// Add observation only after the decoder has finished. Training and gate code are unmodified.
const fs0=require('node:fs'),path0=require('node:path'),assert0=require('node:assert/strict');
const dir0=path0.resolve(__dirname,'../pulse');
let script=fs0.readFileSync(dir0+'/decode.cjs','utf8');
function patch(a,b){assert0.equal(script.split(a).length,2);script=script.replace(a,b)}
patch('const full=require(v14+\'/ray/decode12.js\');',`
 const marker='  return {ids:queue.slice(0,b),waves,blocked,events,learned:true,';
 assert.equal(raw.split(marker).length,2);
 const full=variant(raw.replace(marker,\`
  const logStop=new Int32Array(events.stop),logWait=new Int32Array(events.wait);
  let scount=0,wcount=0;
  for(let at=core;at<b;at++)coreEpoch14[queue[at]]=epoch;
  for(let k=0;k<num14;k++){
    const j=readout14[k];
    if(coreEpoch14[j]===epoch)continue;
    if(done[j]===epoch)logStop[scount++]=j;
    else logWait[wcount++]=j;
  }
  if(logStop.length!==scount||logWait.length!==wcount)throw Error("invalid observation counts");
  return {logStop,logWait,ids:queue.slice(0,b),waves,blocked,events,learned:true,\`));`);
patch("const branches=['','b','c','m','r'];","const branches=[''];");
patch('fs.writeFileSync(dir+\'/\'+tag+\'.json\',', "fs.writeFileSync(dir+'/'+tag+'.json',");
patch('rec.push({seed,N,ms,',`
   for(const z of [out.logStop,out.logWait])if(z)fs.writeFileSync(dir+'/'+tag+rec.length+(z===out.logStop?'s':'w'),Buffer.from(z.buffer));
   rec.push({ends:out.waves,seed,N,ms,`);
new Function('require','__dirname',script)(require,dir0);
