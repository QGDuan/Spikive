#!/usr/bin/env node
'use strict';
// One process, one pinned scene/teacher, one response per JSON line.
const readline=require('node:readline');
const [scene,teacher,mode='source',...options]=process.argv.slice(2);
if(!scene||!teacher)throw Error('usage: node serve.cjs SCENE TEACHER [source|web|reference] [--arrays] [--static]');
const {open}=options.includes('--static')?require('./static.cjs'):require('./index.cjs');
if(options.some(f=>!['--arrays','--static'].includes(f)))throw Error('unknown option');
const runtime=open(scene,teacher,{mode});
process.stderr.write(JSON.stringify({ready:runtime.state})+'\n');
const input=readline.createInterface({input:process.stdin,crlfDelay:Infinity,terminal:false});
(async()=>{
 for await(const line of input){
    let result,tag;
    try{
       const q=JSON.parse(line);tag=q.request;
       const r=runtime.query(q);
       const arrays=options.includes('--arrays')?{ids:Array.from(r.ids),scores:r.prediction?Array.from(r.prediction.scores):null}:{};
       result={request:tag,ok:!r.reason,reason:r.reason,hit:r.pick,n:r.ids.length,seen:r.pooled.seen,
           waves:r.waves.length,category:r.category,top5:r.prediction?.top,gap:r.prediction?.gap,timings:r.timings,...arrays};
    }catch(err){
       result={request:tag,ok:false,reason:err.message}
    }
    if(!process.stdout.write(JSON.stringify(result)+'\n'))await new Promise(resolve=>process.stdout.once('drain',resolve))
 }
})().catch(err=>{console.error(err);process.exitCode=1});
