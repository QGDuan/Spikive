'use strict';
const {A,fs,path,sha,done,run,record,status,shot}=require('../studio/checks/base.cjs');
const R=path.resolve(__dirname,'../../gsn-v34/origin14'),M=R+'/../../gsn-v14/fresh/metrics';
const read=f=>JSON.parse(fs.readFileSync(f)),ref=read(M+'/fresh14_plan.json');
run('w14-original8',async(p,d,go)=>{
 d.samples=[];
 const plan=fs.readFileSync(M+'/fresh14_rays.csv','utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split(','));
 for(const scene of ['scan97','horse','garden','truck','room','lounge','scan24','bonsai']){
  const point=plan.find(r=>r[0]===scene&&Number(r[1])===ref.preregistered_examples[scene]&&Number(r[3])===ref.example_draw);
  const view=+point[2],x=+point[4],y=+point[5],query='?'+new URLSearchParams({scene,teacher:'sam2',decoder:'w14',view,x,y});
  await go(query);await done(p,1);
  A.equal(await p.inputValue('#teacher'),'sam2');A.equal(await p.inputValue('#decoder28'),'w14');
  const rec=await record(p),r=rec.result,old=read(R+'/exact/proof/'+scene+'.json').items.find(i=>i.x===x&&i.y===y&&i.view===view);
  const hash=sha(Uint32Array.from(r.ids));A.equal(hash,r.sha);A.equal(hash,old.sha);
  d.samples.push({scene,url:d.url+query,seed:old.seed,n:r.ids.length,hash,status:await status(p)});
  if(scene==='scan97'||scene==='horse')await shot(p,'w14-original-'+scene);
  console.log(scene,old.seed,r.ids.length);
 }
}).catch(e=>{console.error(e);process.exitCode=1})
