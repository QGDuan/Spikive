'use strict';
// The local deployment provides the protected tensor packets and signed replay rows.
const path=require('node:path'), fs=require('node:fs'), assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {load,spec}=require('../model.cjs');
const sha=a=>createHash('sha256').update(a).digest('hex');
const root=path.resolve(process.env.SPIKIVE_ROOT||path.resolve(__dirname,'..'),'outputs','spikive-w14-budget');
const read=p=>JSON.parse(fs.readFileSync(path.join(root,p)));
(async()=>{
  const requested=process.argv.slice(2);
  const scenes=requested.length?requested:Object.keys(read('catalog.json'));
  let count=0;
  for(const s of scenes){
    assert.match(s,/^[\w-]+$/);
    for(const basis of ['w14','clean']){
      const {predict,packet}=await load(s,basis);
      const replay=read('play/'+s+'.'+basis+'.matched.json');
      const jobs=replay.result.filter(x=>x.version===spec.decoder);
      assert(jobs.length);
      for(const j of jobs){
        assert.equal(packet,j.model);
        const out=predict([{id:j.seed,label:1}]);
        assert.equal(sha(out.ids),j.sha);
        assert.equal(out.ids.length,j.count);
        assert.equal(out.waves.length,j.waves);
        count++;
      }
      const q=[...new Set(jobs.map(x=>x.seed))].slice(0,3).map((id,i)=>({id,label:Number(i!==1)}));
      assert.equal(sha(predict(q).ids),replay.checks.find(x=>x.mode===spec.decoder).signed);
      global.gc?.();
    }
    console.log(spec.name,s,count);
  }
  if(!requested.length)assert.equal(count,465*2);
})().catch(e=>{console.error(e);process.exitCode=1});
